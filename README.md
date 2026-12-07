# HW4: Who Should Be in the Room

This repo gives 16-number vectors for 197 stocks and 200 institutional investors. The bank scores each pair by cosine. [`design.md`](design.md) explains the design and [`answers.md`](answers.md) answers the six questions.

## Reproduce the tables (offline)

Put the four supplied course files in `data/`, next to `make_vectors.py` (or in `data/` under the directory you run it from). That folder is git-ignored because it isn't part of the repo:

```
data/companies.csv  data/filings.csv  data/holdings.csv  data/manager_info.csv
```

Then run:

```bash
pip install numpy pandas pyarrow
python make_vectors.py          # writes stocks.csv and managers.csv next to the script
```

To check the format, copy the course's `check_tables.py` (it isn't part of this repo) next to `data/` and run `python check_tables.py stocks.csv managers.csv`.

`make_vectors.py` reads only `data/` and `external.parquet`. It has no randomness and no iterative fitting: one SVD, one least-squares projection and fixed formulas. Reruns are identical, and the written tables matched exactly on macOS (Accelerate; numpy 2.3, pandas 2.3) and on Linux (OpenBLAS; numpy 2.5, pandas 3.1).

## Files

| File | Role |
|---|---|
| `make_vectors.py` | Builds `stocks.csv` and `managers.csv` from `data/` + `external.parquet` |
| `external.parquet` | The one external data file (about 6 MB), all from public EDGAR and dated before the cutoffs (see below) |
| `stocks.csv`, `managers.csv` | The submitted tables |
| `fetch_edgar.py` | Downloads each company's SIC code and one dated filing (needs internet) |
| `fetch_13f.py` | Downloads every investor's full 13F-HR information tables for the 2025 quarter-ends (needs internet) |
| `build_external.py` | Turns those downloads into `external.parquet`: text window selection, local embeddings with pinned approved models, and 13F issuer lists |
| `backtest/` | Strict historical folds behind the numbers in `design.md` (`python backtest/backtest.py`, needs scipy) |

## What `external.parquet` holds

`kind == "stock"` has one row per company:

- SIC code (`sic_source`). For a listing, it's the code printed on the cover of its own pre-IPO registration statement, so no code assigned after the IPO is used. For an established company, it's the code in its EDGAR company record.
- The source filing (`form`, `doc_date`, `doc_url`):
  - established stocks: the latest 10-K/20-F filed before 15 Aug 2025;
  - listings: the last full S-1/F-1 filed before the listing date.
- The 2,000-word business-description excerpt used.
- Its embeddings from two approved models, run locally at their pinned revisions: `sentence-transformers/all-mpnet-base-v2` @ `5681fe04` and `intfloat/e5-large-v2` @ `b322e090`. The file also stores `BAAI/bge-base-en-v1.5` @ `70e8c520`, which was tested but is not used.

No model was ever asked about a company. The models only embed the company's own filing text. `make_vectors.py` fits its text transformations (centring, principal components, scales) only on documents dated by 2 March 2026. A 2026 listing's own prospectus is projected onto them, so no investor or established-stock coordinate depends on anything published after the cutoff.

`kind == "13f"` has one row per investor and 2025 quarter-end. Each row holds the filing date of the original 13F-HR and the issuers (CUSIP-6 and name) of its long equity positions. Puts and calls are excluded. `make_vectors.py` uses only reports filed by 2 March 2026.

## Rebuilding `external.parquet` (optional)

You don't need to do this to reproduce the tables. The SEC asks automated clients to identify themselves, so set a User-Agent before fetching. Requests are rate-limited to under 10 per second.

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name you@example.com"
python fetch_edgar.py
python fetch_13f.py
python build_external.py
```

Downloads are cached in `cache/`, which is git-ignored. Embedding runs on CPU.
