"""End-to-end backtests of make_vectors.build on strict 2025 folds (all three tests, real cosines).

Fold A: decision date 2025-08-15 (Q1, Q2 2025 reports filed by then). Test 1/2 on the 2025H2
listings after that date (outcome at their first quarter-end); Test 3: not held at Jun 2025,
reported at Dec 2025 (two quarters ahead, like the real test).
Fold B: decision date 2025-11-15 (Q1-Q3). Test 1/2 on listings after it; Test 3 Sep -> Dec 2025.
Everything a fold's vectors use is public by its decision date D: holdings and 13Fs filed by D, and
text transformations and scales fitted on documents dated by D. An evaluated listing adds only its
own pre-IPO filing (text and cover SIC), projected with those, as a 2026 listing does in the final run.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import make_vectors as mv
from evalkit import *  # noqa
DATA = mv.load()
EST = (C.status == "established").to_numpy(); IPO25 = (C.status == "ipo_2025H2").to_numpy()
ld = C.listing_date.values
FOLDS = {
    "A": ("2025-08-15", ["2025-03-31", "2025-06-30"], "2025-06-30", "2025-12-31"),
    "B": ("2025-11-15", ["2025-03-31", "2025-06-30", "2025-09-30"], "2025-09-30", "2025-12-31"),
}


def trading_at(q):
    return np.array([EST[k] or (pd.notna(ld[k]) and ld[k] <= np.datetime64(q)) for k in range(NS)])


def evaluate(p=None, folds=("A", "B"), verbose=True, label=""):
    res = {}
    for f in folds:
        D, qs, cur, outq = FOLDS[f]
        U, V = mv.build(DATA, D, qs, p)  # text fitted on documents dated by D only, as in the final run
        S = cos(U, V)
        cold = [k for k in range(NS) if IPO25[k] and ld[k] > np.datetime64(D)]
        r = test12(S, cold); r3 = test3(S, cur, outq, trading_at(cur))
        res[f] = (r["t1"], r["t2"], r3["t3"], r["n1"], r["n2"], r3["n3"])
    if verbose:
        print(f"{label:28s}" + "  ".join(f"{f}: T1 {v[0]:.4f} T2 {v[1]:.4f} T3 {v[2]:.4f}" for f, v in res.items()), flush=True)
    return res


if __name__ == "__main__":
    evaluate(label="final")
    evaluate(dict(gamma=0), label="no full-13F columns")
    evaluate(dict(w_sector=0), label="no 13F sector term")
    evaluate(dict(b_ipo=0, b_new=0, b_est=0), label="no propensity")
    evaluate(dict(b_new=0), label="no new-issue count")
