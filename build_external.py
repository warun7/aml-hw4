"""build_external.py: turn what fetch_edgar.py and fetch_13f.py downloaded into external.parquet.

external.parquet has two kinds of row (column `kind`).

kind == "stock", one row per company (stock_id):
  * sic, sic_source: a listing's SIC code is the "Primary Standard Industrial Classification Code
    Number" printed on the cover of its own pre-IPO registration statement (the dated document
    below), so nothing assigned after the IPO is used; an established company's is its code in
    the EDGAR company record;
  * form, doc_date, doc_url: the dated document the text comes from (all before the cutoffs);
  * text: 2,000 words of business description: the contiguous window of ten 200-word chunks in
    the document's first half with the most self-description cues ("we are a", "our mission",
    "we design / provide ...") net of risk-factor, offering and table-of-contents language;
  * emb_<model>: the normalised mean of the ten chunk embeddings (a list of floats) from approved
    models, loaded at the pinned revisions and run locally (CPU). No model is asked about a company.

kind == "13f", one row per investor (manager_id) and 2025 quarter-end: the full 13F-HR as filed
(filing_date), reduced to the issuers of its long equity positions: `issuers` (first six CUSIP
characters) and `issuer_names`. make_vectors.py derives from these, for any cutoff, sector shares
(issuer-name keywords), counts of newly appearing issuers and the co-holding matrix.

make_vectors.py reads only this parquet and data/, so it runs offline and needs no torch.
"""
import html
import os
import re

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
IDX = os.path.join(HERE, "cache", "edgar", "index.csv")
MODELS = {  # name: (repo, revision, passage prefix)
    "bge": ("BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7", ""),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753", ""),
    "e5": ("intfloat/e5-large-v2", "b322e09026e4ea05f42beadf4d661fb4e101d311", "passage: "),
}


def doc_lines(path):
    raw = open(path, "rb").read()
    xml = raw.lstrip()[:5].lower() == b"<?xml"
    soup = BeautifulSoup(raw, "xml" if xml else "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    lines = [re.sub(r"\s+", " ", x.replace("\xa0", " ").replace("\u200b", " ")).strip()
             for x in soup.get_text("\n").split("\n")]
    return [x for x in lines if x]


def doc_text(path):
    return " ".join(doc_lines(path))


DESC = re.compile(r"\b(we are (a|an|the)|is (a|an|the) (leading|global|premier|largest|diversified|"
                  r"provider|developer|designer|manufacturer|company|technology|biotechnology|"
                  r"clinical|commercial|bank)|our mission|we (design|develop|provide|offer|operate|"
                  r"manufacture|sell|build|help|serve|enable|deliver|own|focus)|founded in|"
                  r"headquartered in|our (platform|products|customers|solutions|services|"
                  r"segments|portfolio|pipeline|technology)|customers|industry|market)\b", re.I)
RISKY = re.compile(r"\b(may|could|might|adversely|risks?|uncertaint\w*|forward-looking|"
                   r"underwriters?|offering|prospectus|registration|accounting firm|"
                   r"indemnif\w*|pursuant|thereof|herein)\b", re.I)
TOC = re.compile(r"\bitem\b|\b\d{1,3}\b|table of contents|\.{4,}", re.I)
CHUNK, WIN = 200, 10


def doc_chunks(t):
    w = t.split()
    w = w[: max(len(w) // 2, CHUNK * 20)]  # business descriptions sit in the first half
    return [" ".join(w[k:k + CHUNK]) for k in range(0, len(w), CHUNK)]


def chunk_score(c):
    """Self-description cues minus risk-factor / offering / table-of-contents language."""
    n = max(len(c.split()), 1)
    return (len(DESC.findall(c)) - 3.0 * len(RISKY.findall(c)) - 1.0 * len(TOC.findall(c))) / n


def select(lines):
    """The contiguous WIN-chunk (2,000-word) window of the first half with the highest total
    chunk score: in practice the business overview (10-K Item 1, prospectus summary or the
    S-1 Business section). Returned as a list of 200-word chunks."""
    ch = doc_chunks(" ".join(lines))
    sc = np.array([chunk_score(c) for c in ch])
    if len(ch) <= WIN:
        return ch
    win = np.convolve(sc, np.ones(WIN), "valid")
    s0 = int(np.argmax(win))
    return ch[s0:s0 + WIN]


STOCK_CACHE = os.path.join(HERE, "cache", "stock_rows.parquet")


def stock_rows():
    """Slow part (text extraction and embedding); cached because it does not change."""
    if os.path.exists(STOCK_CACHE):
        return pd.read_parquet(STOCK_CACHE)
    idx = pd.read_csv(IDX)
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"))
    idx = idx.merge(comp[["stock_id", "status"]], on="stock_id")
    from sentence_transformers import SentenceTransformer
    import torch
    torch.manual_seed(0)
    sel = [select(doc_lines(p)) for p in idx.doc_path]
    idx["text"] = [" ".join(c) for c in sel]
    out = idx[["stock_id", "sic", "sic_desc", "country", "form", "doc_date", "doc_url", "text"]].copy()
    out["sic"] = out.sic.fillna(0).astype(int)
    for name, (repo, rev, pre) in MODELS.items():
        model = SentenceTransformer(repo, revision=rev, device="cpu")
        model.max_seq_length = 512
        embs = []
        for ch in sel:
            e = model.encode([pre + c for c in ch], normalize_embeddings=True, batch_size=16)
            v = e.mean(0)
            embs.append((v / np.linalg.norm(v)).astype(np.float64).tolist())
        out[f"emb_{name}"] = embs
        print(name, len(embs[0]), flush=True)
    out.to_parquet(STOCK_CACHE, index=False)
    return out


def cover_sic(path):
    """The SIC code on a registration statement's cover page: the first four-digit number after
    "Exact name of registrant", with the I.R.S. employer number removed."""
    t = open(path, "rb").read()[:300_000].decode("utf-8", "replace")
    t = html.unescape(re.sub(r"<[^>]+>", " ", t)).replace("\u200b", " ")
    t = re.sub(r"\s+", " ", t)
    m = re.search(r"Exact name of (the )?registrant", t, re.I)
    if not m:
        return None
    w = re.sub(r"\d{2}\s*-\s*\d{7}", " ", t[m.end(): m.end() + 600])
    e = re.search(r"I\.?R\.?S\.?|Employer", w, re.I)
    w = w[: e.end() + 120] if e else w
    n = re.findall(r"(?<![\d.,-])(\d{4})(?![\d.,-])", w)
    return int(n[0]) if n else None


def dated_sic(st):
    """Replace a listing's EDGAR-record SIC with the code on its own dated prospectus cover."""
    idx = pd.read_csv(IDX).set_index("stock_id")
    st = st.copy()
    pro = st.form.str.match(r"^(S-1|F-1)").to_numpy()
    codes = [cover_sic(idx.loc[s, "doc_path"]) for s in st.stock_id[pro]]
    assert all(c is not None for c in codes), "a prospectus cover without a SIC code"
    st.loc[pro, "sic"] = codes
    st["sic_source"] = np.where(pro, "prospectus cover", "EDGAR company record")
    return st.drop(columns=["sic_desc", "country"], errors="ignore")


def f13_rows():
    p = pd.read_csv(os.path.join(HERE, "cache", "13f", "positions.csv"), dtype={"cusip": str})
    p["iss"] = p.cusip.str[:6]
    p = p.drop_duplicates(["manager_id", "quarter_end", "iss"]).sort_values(["manager_id", "quarter_end", "iss"])
    g = p.groupby(["manager_id", "quarter_end", "filing_date"], sort=True)
    return pd.DataFrame([dict(manager_id=m, quarter_end=q, filing_date=f, issuers=x.iss.tolist(),
                              issuer_names=x.issuer.tolist()) for (m, q, f), x in g])


def main():
    st = dated_sic(stock_rows()).assign(kind="stock")
    fr = f13_rows().assign(kind="13f")
    out = pd.concat([st, fr], ignore_index=True)
    out.to_parquet(os.path.join(HERE, "external.parquet"), index=False)
    print("wrote external.parquet:", len(st), "stock rows,", len(fr), "13F rows")


if __name__ == "__main__":
    main()
