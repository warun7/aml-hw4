"""Backtest harness: re-implements HW4 Tests 1-3 (handout section 3) on 2025 data."""
import os
import numpy as np
import pandas as pd

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HW, "data")
H = pd.read_csv(os.path.join(D, "holdings.csv"), parse_dates=["quarter_end", "filing_date"])
F = pd.read_csv(os.path.join(D, "filings.csv"), parse_dates=["quarter_end", "filing_date"])
C = pd.read_csv(os.path.join(D, "companies.csv"), parse_dates=["listing_date"])
M = pd.read_csv(os.path.join(D, "manager_info.csv"))
SIDS = C.stock_id.tolist(); MIDS = M.manager_id.tolist()
SIX = {s: k for k, s in enumerate(SIDS)}; MIX = {m: k for k, m in enumerate(MIDS)}
QS = pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])
H["si"] = H.stock_id.map(SIX); H["mi"] = H.manager_id.map(MIX)
F["mi"] = F.manager_id.map(MIX)
NS, NM = len(SIDS), len(MIDS)


def hold(q, filed_by=None, value=False):
    """200x197 matrix of positions at quarter q (only reports filed by filed_by)."""
    x = H[H.quarter_end == pd.Timestamp(q)]
    if filed_by is not None:
        x = x[x.filing_date <= pd.Timestamp(filed_by)]
    A = np.zeros((NM, NS))
    A[x.mi.values, x.si.values] = x.value_usd.values if value else 1.0
    return A


def filed(q, filed_by=None):
    x = F[F.quarter_end == pd.Timestamp(q)]
    if filed_by is not None:
        x = x[x.filing_date <= pd.Timestamp(filed_by)]
    z = np.zeros(NM, bool); z[x.mi.values] = True
    return z


def first_q(date):
    for q in QS:
        if q >= date:
            return q
    return None


def auc(pos, neg):
    """P(pos > neg), ties 1/2."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def cos(U, V):
    Un = U / np.linalg.norm(U, axis=1, keepdims=True)
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    return Un @ Vn.T


def test12(S, listing_idx, min_holders=3):
    """S: 200x197 cosine matrix. listing_idx: stock indices of the cold listings."""
    rows = []
    for s in listing_idx:
        q = first_q(C.listing_date[s])
        if q is None:
            continue
        el = filed(q); y = hold(q)[:, s] > 0
        if (y & el).sum() < min_holders:
            continue
        rows.append((s, q, el, y))
    a1 = [auc(S[r[3] & r[2], r[0]], S[~r[3] & r[2], r[0]]) for r in rows]
    a2 = []
    for x in range(len(rows)):
        for z in range(x + 1, len(rows)):
            A, B = rows[x], rows[z]
            el = A[2] & B[2]
            I = el & A[3] & ~B[3]; J = el & B[3] & ~A[3]
            if I.sum() == 0 or J.sum() == 0:
                continue
            d = S[:, A[0]] - S[:, B[0]]
            a2.append(auc(d[I], d[J]))
    return dict(t1=np.mean(a1) if a1 else np.nan, n1=len(a1), t2=np.mean(a2) if a2 else np.nan, n2=len(a2),
                t1_each={SIDS[r[0]]: v for r, v in zip(rows, a1)})


def test3(S, cur_q, out_q, trading, min_new=3, ngroups=4):
    """trading: bool mask of stocks trading at cur_q. Uses full (eventual) reports for outcomes."""
    Hc = hold(cur_q) > 0; Ho = hold(out_q) > 0
    elo = filed(out_q)
    new = (~Hc) & Ho & elo[:, None]
    nnew = new.sum(0)
    keep = trading & (nnew >= min_new)
    pop = Hc.sum(0).astype(float)
    ks = np.where(keep)[0]
    # four groups by popularity (rank-based quartiles of the kept stocks)
    order = pd.Series(pop[ks]).rank(method="first").values
    grp = np.zeros(NS, int) - 1
    grp[ks] = np.minimum((order - 1) * ngroups // len(ks), ngroups - 1).astype(int)
    res = []
    for i in np.where(elo)[0]:
        cand = keep & ~Hc[i]
        ga = []
        for g in range(ngroups):
            c = cand & (grp == g)
            if c.sum() < 3:
                continue
            y = Ho[i, c]
            if y.all() or (~y).all():
                continue
            sc = S[i, c]
            ga.append(auc(sc[y], sc[~y]))
        if ga:
            res.append(np.mean(ga))
    return dict(t3=np.mean(res), n3=len(res), nstocks=int(keep.sum()))
