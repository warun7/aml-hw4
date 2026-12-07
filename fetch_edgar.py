"""fetch_edgar.py: download the public EDGAR documents behind external.parquet (needs internet).

Stage 1 of the external-data pipeline (stage 2 is build_external.py). For every company in
data/companies.csv it fetches the EDGAR submissions record (SIC code, used for established
companies; build_external.py takes a listing's code from its own prospectus cover) and one dated text:
  * established stocks: the latest annual report (10-K / 20-F / 40-F) filed before 2025-08-15,
    the earliest decision date used in my backtests, so the same text is valid for every test;
  * 2025H2 and 2026 listings: the latest registration statement (S-1 / F-1 / amendments) or
    prospectus filed strictly before the listing date.
Everything is cached in cache/edgar so the fetch runs once. SEC asks for a User-Agent with
name and e-mail and fewer than 10 requests per second.
"""
import json
import os
import re
import time

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "edgar")
# SEC asks automated clients to identify themselves: export SEC_USER_AGENT="Your Name you@example.com"
UA = {"User-Agent": os.environ.get("SEC_USER_AGENT", "")}
ANNUAL = ["10-K", "20-F", "40-F"]  # amendments (often Part III only) excluded
PROSP = ["424B4", "424B1", "424B3", "S-1/A", "S-1", "F-1/A", "F-1", "10-12B/A", "10-12B",
         "20FR12B", "1-A/A", "1-A", "253G2", "S-11", "S-11/A"]
ANNUAL_CUTOFF = pd.Timestamp("2025-08-15")
_last = [0.0]


def get(url, path, binary=False):
    if os.path.exists(path):
        return open(path, "rb").read() if binary else open(path, encoding="utf-8", errors="replace").read()
    if not UA["User-Agent"]:
        raise SystemExit('set SEC_USER_AGENT="Your Name you@example.com" before fetching from EDGAR')
    wait = 0.13 - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    for attempt in range(5):
        r = requests.get(url, headers=UA, timeout=60)
        _last[0] = time.time()
        if r.status_code == 200:
            break
        time.sleep(2 + 3 * attempt)
    r.raise_for_status()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(r.content)
    return r.content if binary else r.content.decode("utf-8", errors="replace")


def filings(cik):
    sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"{CACHE}/sub/{cik}.json"))
    frames = [pd.DataFrame(sub["filings"]["recent"])]
    for extra in sub["filings"].get("files", []):
        nm = extra["name"]
        frames.append(pd.DataFrame(json.loads(get(f"https://data.sec.gov/submissions/{nm}", f"{CACHE}/sub/{nm}")) ))
    fl = pd.concat(frames, ignore_index=True)
    fl["filingDate"] = pd.to_datetime(fl["filingDate"])
    return sub, fl


def candidates(fl, status, listing):
    """Eligible filings, newest first (on the same date, final prospectus forms first)."""
    if status == "established":
        c = fl[fl.form.isin(ANNUAL) & (fl.filingDate < ANNUAL_CUTOFF)]
        order = ANNUAL
    else:
        c = fl[fl.form.isin(PROSP) & (fl.filingDate < listing)]
        order = PROSP
    c = c.assign(rank=c.form.map({f: k for k, f in enumerate(order)}))
    return c.sort_values(["filingDate", "rank"], ascending=[False, True])


def text_len(raw):
    t = re.sub(rb"<[^>]+>", b" ", raw)
    return len(re.sub(rb"\s+", b" ", t))


def fetch_doc(cik, sid, c, min_chars=100_000, tries=8):
    """Newest eligible filing whose main document is a full text (exhibit-only amendments skipped)."""
    best = None
    for _, p in c.head(tries).iterrows():
        acc = p.accessionNumber.replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{p.primaryDocument}"
        ext = os.path.splitext(p.primaryDocument)[1] or ".txt"
        path = f"{CACHE}/doc/{sid}_{acc}{ext}"
        raw = get(url, path, binary=True)
        n = text_len(raw)
        rec = dict(form=p.form, doc_date=p.filingDate.date().isoformat(), doc_url=url, doc_path=path, doc_chars=n)
        if n >= min_chars:
            return rec
        if best is None or n > best["doc_chars"]:
            best = rec
    return best


def main():
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), parse_dates=["listing_date"])
    rows = []
    for _, r in comp.iterrows():
        cik = int(r.sec_cik)
        try:
            sub, fl = filings(cik)
        except Exception as e:  # no EDGAR record
            print("no submissions", r.stock_id, cik, e)
            rows.append(dict(stock_id=r.stock_id)); continue
        c = candidates(fl, r.status, r.listing_date)
        row = dict(stock_id=r.stock_id, sic=sub.get("sic", ""), sic_desc=sub.get("sicDescription", ""),
                   country=(sub.get("addresses", {}).get("business", {}) or {}).get("stateOrCountry", ""))
        if len(c):
            row.update(fetch_doc(cik, r.stock_id, c))
        else:
            print("no document", r.stock_id, r.ticker, r.status)
        rows.append(row)
        print(r.stock_id, r.ticker, row.get("sic"), row.get("form"), row.get("doc_date"), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(CACHE, "index.csv"), index=False)


if __name__ == "__main__":
    main()
