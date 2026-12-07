"""fetch_13f.py: download each investor's full 13F information table from EDGAR (needs internet).

The supplied holdings cover only the 197 stocks; the full 13F shows what else an investor owns
(about 40k positions in all). For each of the 200 managers and each 2025 quarter-end it takes the
original 13F-HR for that period and keeps its long equity positions (puts and calls dropped).
A manager whose own EDGAR record lists no 13F-HR is found by EDGAR full-text search on its name.
Output: cache/13f/positions.csv (manager_id, quarter_end, filing_date, issuer, class, cusip,
value). build_external.py turns this into per-investor features with each report's filing date,
so every use can be restricted to reports public by its decision date.
"""
import json
import os
import urllib.parse
import xml.etree.ElementTree as ET

import pandas as pd

from fetch_edgar import get

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "13f")
PERIODS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]


def infotable(cik, acc):
    idx = json.loads(get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/index.json", f"{CACHE}/idx/{acc}.json"))
    names = [it["name"] for it in idx["directory"]["item"]]
    xmls = [n for n in names if n.lower().endswith(".xml") and n.lower() != "primary_doc.xml"]
    if not xmls:
        return []
    raw = get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{xmls[0]}", f"{CACHE}/xml/{acc}.xml", binary=True)
    root = ET.fromstring(raw)
    rows = []
    for it in root.iter():
        if not it.tag.endswith("infoTable"):
            continue
        d = {c.tag.split("}")[1]: c for c in it}
        if "putCall" in d and (d["putCall"].text or "").strip():
            continue
        rows.append(dict(issuer=(d["nameOfIssuer"].text or "").strip(), cls=(d["titleOfClass"].text or "").strip(),
                         cusip=(d["cusip"].text or "").strip().upper(), value=float(d["value"].text or 0)))
    return rows


def filings_13f(cik, name):
    """A manager's 13F-HR filings (accession, filing date, period, filer CIK). Its own EDGAR record
    first; if that lists none, EDGAR full-text search for its exact name. M195 (Capitolis Liquid
    Global Markets LLC, CIK 1960050) needs this: its reports are filed under a second CIK, 2094379."""
    sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"{CACHE}/sub/{cik}.json"))
    fl = pd.DataFrame(sub["filings"]["recent"])
    if "form" in fl and (fl.form == "13F-HR").any():
        fl = fl[fl.form == "13F-HR"]
        return pd.DataFrame(dict(acc=fl.accessionNumber, filingDate=fl.filingDate, reportDate=fl.reportDate, cik=cik))
    q = urllib.parse.quote(f'"{name}"')
    r = get(f"https://efts.sec.gov/LATEST/search-index?q={q}&forms=13F-HR&dateRange=custom"
            f"&startdt=2025-04-01&enddt=2026-12-31", f"{CACHE}/efts/{cik}.json")
    hits = [h for h in json.loads(r)["hits"]["hits"] if h["_source"]["form"] == "13F-HR"
            and any(name.upper() in n.upper() for n in h["_source"]["display_names"])]
    print("own CIK lists no 13F-HR; full-text search found", len(hits), "for", name, flush=True)
    return pd.DataFrame(dict(acc=[h["_id"].split(":")[0] for h in hits],
                             filingDate=[h["_source"]["file_date"] for h in hits],
                             reportDate=[h["_source"]["period_ending"] for h in hits],
                             cik=[int(h["_source"]["ciks"][0]) for h in hits])).drop_duplicates("acc")


def main():
    man = pd.read_csv(os.path.join(HERE, "data", "manager_info.csv"))
    out = []
    for _, m in man.iterrows():
        fl = filings_13f(int(m.sec_cik), m["name"])
        for q in PERIODS:
            c = fl[fl.reportDate == q].sort_values("filingDate")
            if len(c) == 0:
                continue
            f = c.iloc[0]
            try:
                rows = infotable(int(f.cik), f.acc.replace("-", ""))
            except Exception as e:
                print("failed", m.manager_id, q, e); continue
            for r in rows:
                r.update(manager_id=m.manager_id, quarter_end=q, filing_date=f.filingDate)
            out += rows
        print(m.manager_id, len(out), flush=True)
    pd.DataFrame(out)[["manager_id", "quarter_end", "filing_date", "issuer", "cls", "cusip", "value"]].to_csv(
        os.path.join(CACHE, "positions.csv"), index=False)


if __name__ == "__main__":
    main()
