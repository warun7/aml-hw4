"""make_vectors.py: build stocks.csv and managers.csv (16 numbers per stock and per investor).

Runs offline from data/ and external.parquet with numpy and pandas only. There is no randomness
and no iterative fitting (one SVD, least squares and fixed formulas), so the output is
reproducible. Usage, from the folder that holds data/ and external.parquet:

    python make_vectors.py            # writes stocks.csv and managers.csv next to this file

Construction (design.md explains why):
  1. Content fit Sc[i, s] = profile_i . content_s. A company's content is its filing text embedded
     by two approved models (mpnet, e5; external.parquet); an investor's profile is the
     1/popularity-weighted mean content of the stocks it holds. A second, smaller term matches the
     investor's sector mix in its full 13F (issuer-name keywords) to the company's SIC sector.
  2. Affinity of investors to stocks with holdings history: the number of 2025 quarter-ends at
     which the investor reported the stock, plus 0.2 x content fit; alongside, with weight 0.75,
     the same counts for every issuer in the investors' full 13Fs held by at least three of them
     (the 197 stocks included, so their holdings count twice). A rank-13 truncated SVD of this matrix gives 13 coordinates per investor and per stock.
  3. Stocks without history (the 2026 listings, and 2025 listings no investor reported) get the
     least-squares fit of their content-fit column onto the 13 investor factors.
  4. Coordinate 14: the investor's IPO propensity (recent-IPO positions, newly appearing issuers in
     its full 13F, less a little for mega-cap breadth); every stock has 1 there.
  5. Coordinates 15 and 16 pad every investor and every stock vector to a common length, so the
     cosine the bank computes equals the dot product of coordinates 1-14 up to one constant.
Holdings and 13Fs are restricted to reports filed by the cutoff (2 March 2026), and the text
transformations and scales are fitted only on documents dated by it. A 2026 listing adds only its
own pre-IPO prospectus (text and the SIC code on its cover), projected with those fitted pieces.
"""
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOFF = "2026-03-02"
QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
K = 16
PARAMS = dict(
    rank=13,          # SVD coordinates
    kt=32,            # principal components kept per text model
    models=("mpnet", "e5"),
    idf=1.0,          # profile weight of a held stock = 1 / popularity ** idf
    w_sector=0.5,     # weight of the 13F-sector x SIC-sector fit inside the content fit
    lam_warm=0.2,     # content-fit weight added to holdings in the SVD
    gamma=0.75,       # weight of the full-13F co-holding columns in the SVD
    min_holders=3,    # full-13F issuers kept if held by at least this many investors
    beta_cold=0.75,   # content-fit weight for stocks without history, relative to IPO propensity
    b_ipo=1.25,       # IPO propensity = b_ipo * log(1 + recent-IPO positions)
    b_new=0.27,       #   + b_new * log(1 + newly appearing issuers in the latest full 13F)
    b_est=0.27,       #   - b_est * log(1 + established positions in the latest quarter)
)

# --- sectors -------------------------------------------------------------------------------
SECTORS = ["biopharma", "medtech_health", "banks", "insurance", "realestate_trusts", "mining_materials",
           "energy_utilities", "aerospace_defense", "hardware_semis_elec", "software_internet",
           "fin_markets", "consumer", "industrials", "chemicals_materials", "telecom_media", "other_services"]


def sic_sector(s):
    """SIC code -> broad sector of a company."""
    if 2830 <= s <= 2836: return "biopharma"
    if s in (3841, 3842, 3843, 3844, 3845, 3851, 3826, 8071, 8090, 8093, 8062, 8060, 8000, 8011, 5047, 5122): return "medtech_health"
    if 7370 <= s <= 7379 or s == 7389: return "software_internet"
    if 3570 <= s <= 3579 or 3600 <= s <= 3699: return "hardware_semis_elec"
    if 6020 <= s <= 6036: return "banks"
    if s in (6199, 6163, 6211, 6282, 6200, 6221, 6141, 6153, 6159, 6162, 6172, 6189, 6799): return "fin_markets"
    if 6300 <= s <= 6411: return "insurance"
    if 6500 <= s <= 6798: return "realestate_trusts"
    if 1000 <= s <= 1099 or 1040 <= s <= 1499 or s in (3330, 3334, 3339, 3341, 3350, 3360, 3290): return "mining_materials"
    if 1300 <= s <= 1389 or 2900 <= s <= 2999 or s in (4911, 4922, 4923, 4924, 4931, 4932, 4991, 4950, 4955, 6792, 3533, 4900): return "energy_utilities"
    if 3720 <= s <= 3769 or s == 3812: return "aerospace_defense"
    if 3400 <= s <= 3569 or 3580 <= s <= 3599 or 3800 <= s <= 3829 or 1500 <= s <= 1799 or 4000 <= s <= 4799: return "industrials"
    if 4800 <= s <= 4899: return "telecom_media"
    if 2000 <= s <= 2399 or 5000 <= s <= 5999 or 7000 <= s <= 7299 or 7900 <= s <= 7999 or 2700 <= s <= 2799 or 8200 <= s <= 8299: return "consumer"
    if 2800 <= s <= 2829 or 2840 <= s <= 2899 or 3000 <= s <= 3399: return "chemicals_materials"
    return "other_services"


KEYWORDS = [  # issuer name (upper case) -> sector; first match wins; no match = unclassified
    ("funds", r"\bETF\b|ISHARES|SPDR|VANGUARD|PROSHARES|INVESCO QQQ|SELECT SECTOR|\bINDEX\b|\bFUND\b|\bFDS?\b"),
    ("biopharma", r"THERAPEUTIC|PHARM|\bBIO|ONCOLOG|GENETIC|GENOMIC|IMMUN|VACCIN|MEDICINES|BIOLOGIC|\bRX\b|THERAPEUT"),
    ("medtech_health", r"MEDICAL|HEALTH|SURGICAL|DIAGNOST|HOSPITAL|DENTAL|\bLABS?\b|LIFE SCIENCE|ORTHOP|CARDIO|\bCARE\b|CLINIC"),
    ("banks", r"BANCORP|BANCSHARES|BANKSHARES|\bBANK|\bBANC\b|SAVINGS|FINL CORP|FINANCIAL CORP|FIRST .*FINANCIAL"),
    ("insurance", r"INSURANCE|ASSURANCE|REINSUR|INDEMNITY|CASUALTY|\bINS\b|UNDERWRIT"),
    ("realestate_trusts", r"\bREIT\b|REALTY|PROPERT|RESIDENTIAL|APARTMENT|\bSTORAGE\b|TOWER CORP|HOSPITALITY PPTYS|\bPPTYS\b"),
    ("mining_materials", r"MINING|\bMINES?\b|GOLD|SILVER|COPPER|METALS?\b|MINERAL|LITHIUM|STEEL|ALUMIN|RARE EARTH|URANIUM|CHEMICAL|MATERIALS"),
    ("energy_utilities", r"ENERGY|\bOIL\b|\bGAS\b|PETROL|MIDSTREAM|PIPELINE|\bPOWER\b|ELECTRIC|UTILIT|SOLAR|NUCLEAR|RESOURCES|EXPLORATION|DRILLING"),
    ("aerospace_defense", r"AEROSPACE|DEFENSE|DEFENCE|AVIATION|\bSPACE\b|AIRCRAFT|ROCKET|SATELLITE"),
    ("hardware_semis_elec", r"SEMICONDUCTOR|\bMICRO|DEVICES|ELECTRONIC|INSTRUMENT|CIRCUIT|PHOTONIC|OPTICAL|\bCHIPS?\b|COMPUTER"),
    ("software_internet", r"SOFTWARE|CLOUD|\bDATA\b|DIGITAL|ONLINE|INTERNET|CYBER|\bAI\b|PLATFORMS?\b|INTERACTIVE|\.COM|NETWORKS|SECURITY|ANALYTICS"),
    ("fin_markets", r"CAPITAL|INVESTMENT|ASSET MANAGEMENT|EXCHANGE|PAYMENT|FINANCIAL|CREDIT|LENDING|\bFINANCE\b|SECURITIES|MORTGAGE"),
    ("consumer", r"RESTAURANT|FOODS?\b|BEVERAGE|BRANDS|STORES|RETAIL|APPAREL|HOTELS?|RESORTS|ENTERTAINMENT|GAMING|CASINO|LEISURE|HOMES\b|BREW|SPIRITS|COFFEE|FASHION|\bAUTO"),
    ("industrials", r"INDUSTR|MANUFACTUR|ENGINEER|CONSTRUCT|MACHINE|EQUIPMENT|LOGISTIC|TRANSPORT|\bRAIL|AIRLINE|TRUCK|AUTOMATION|AEROSP|BUILDING|WASTE|ENVIRONMENTAL"),
]
_KW = [(k, re.compile(rx)) for k, rx in KEYWORDS]


def name_sector(name):
    u = str(name).upper()
    for k, rx in _KW:
        if rx.search(u):
            return k
    return "unclassified"


# --- data ----------------------------------------------------------------------------------
def load():
    # the supplied course files: data/ next to this script, else data/ in the working directory
    d = next((x for x in (os.path.join(HERE, "data"), os.path.join(os.getcwd(), "data"))
              if os.path.exists(os.path.join(x, "companies.csv"))), os.path.join(HERE, "data"))
    H = pd.read_csv(os.path.join(d, "holdings.csv"), parse_dates=["quarter_end", "filing_date"])
    C = pd.read_csv(os.path.join(d, "companies.csv"), parse_dates=["listing_date"])
    M = pd.read_csv(os.path.join(d, "manager_info.csv"))
    X = pd.read_parquet(os.path.join(HERE, "external.parquet"))
    S = X[X.kind == "stock"].set_index("stock_id").loc[C.stock_id]
    F = X[X.kind == "13f"][["manager_id", "quarter_end", "filing_date", "issuers", "issuer_names"]].copy()
    F["quarter_end"] = pd.to_datetime(F.quarter_end); F["filing_date"] = pd.to_datetime(F.filing_date)
    return dict(H=H, C=C, M=M, S=S, F=F)


def holdings_tensor(H, C, M, cutoff, quarters):
    """List of 200 x 197 0/1 matrices, one per quarter, from reports filed by the cutoff."""
    six = {s: k for k, s in enumerate(C.stock_id)}
    mix = {m: k for k, m in enumerate(M.manager_id)}
    x = H[H.filing_date <= pd.Timestamp(cutoff)]
    out = []
    for q in quarters:
        y = x[x.quarter_end == pd.Timestamp(q)]
        A = np.zeros((len(M), len(C)))
        A[y.manager_id.map(mix).values, y.stock_id.map(six).values] = 1.0
        out.append(A)
    return out


def f13_features(F, M, cutoff, quarters, min_holders):
    """From full 13Fs filed by the cutoff: co-holding counts over all issuers (200 x n),
    sector shares in the latest quarter (200 x sectors), newly appearing issuers (200)."""
    F = F[(F.filing_date <= pd.Timestamp(cutoff)) & F.quarter_end.isin(pd.to_datetime(quarters))]
    mix = {m: k for k, m in enumerate(M.manager_id)}
    rows = [(mix[r.manager_id], q, iss, nm) for r in F.itertuples() for q in [r.quarter_end]
            for iss, nm in zip(r.issuers, r.issuer_names)]
    P = pd.DataFrame(rows, columns=["mi", "q", "iss", "name"])
    # co-holding counts: number of quarters each investor reported each issuer
    g = P.groupby(["mi", "iss"]).q.nunique().reset_index()
    holders = g.groupby("iss").mi.nunique()
    keep = sorted(holders[holders >= min_holders].index)
    col = {c: k for k, c in enumerate(keep)}
    g = g[g.iss.isin(col)]
    Xo = np.zeros((len(M), len(keep)))
    Xo[g.mi.values, g.iss.map(col).values] = g.q.values
    # latest quarter: sector shares and issuers absent from every first-quarter report
    last = P[P.q == pd.Timestamp(quarters[-1])].copy()
    last["sector"] = last.name.map(name_sector)
    cnt = last.groupby(["mi", "sector"]).iss.nunique().unstack(fill_value=0).reindex(
        index=range(len(M)), columns=SECTORS, fill_value=0)
    share = cnt.div(last.groupby("mi").iss.nunique().reindex(range(len(M))).fillna(0).replace(0, 1), axis=0)
    seen = set(P[P.q == pd.Timestamp(quarters[0])].iss)
    nnew = last[~last.iss.isin(seen)].groupby("mi").iss.nunique().reindex(range(len(M)), fill_value=0)
    share, nnew = np.array(share.to_numpy(float)), np.array(nnew.to_numpy(float))  # writable copies (pandas 3)
    # an investor without a full 13F for the latest quarter (in backtests: not yet filed by the
    # decision date; at the final cutoff every investor has one) gets the average sector mix and
    # the median new-issue count, not zeros that would read as a profile
    has = np.zeros(len(M), bool); has[last.mi.unique()] = True
    if (~has).any():
        share[~has] = share[has].mean(0)
        nnew[~has] = np.median(nnew[has])
    return Xo, share, nnew


def text_features(S, models, kt, fit):
    """Per model: centre, keep kt principal components, scale to unit mean squared norm; concat.
    The centring, components and scale are fitted on the rows in `fit` only."""
    parts = []
    for nm in models:
        Z = np.array(S[f"emb_{nm}"].tolist(), dtype=float)
        Z = Z - Z[fit].mean(0)
        _, _, Vt = np.linalg.svd(Z[fit], full_matrices=False)
        Z = Z @ Vt[:kt].T
        parts.append(Z / np.sqrt((Z[fit] ** 2).sum(1).mean()))
    return np.hstack(parts)


def sign_fix(U, V):
    """Make each SVD component's largest-magnitude column loading positive (deterministic signs)."""
    for k in range(V.shape[1]):
        j = np.argmax(np.abs(V[:, k]))
        if V[j, k] < 0:
            U[:, k] *= -1
            V[:, k] *= -1
    return U, V


# --- construction --------------------------------------------------------------------------
def build(data, cutoff=CUTOFF, quarters=QUARTERS, p=None, doc_cutoff=None):
    """Investor vectors (200 x 16) and stock vectors (197 x 16) from information public by cutoff.
    Company texts are each dated before their own listing. The text transformations (centring,
    principal components) and the content-fit scales are fitted only on documents dated by
    doc_cutoff, which defaults to the cutoff; a later listing's own pre-IPO filing is projected
    with them but never used to fit them, so no investor or established-stock coordinate depends
    on anything published after the cutoff."""
    p = dict(PARAMS, **(p or {}))
    doc_cutoff = cutoff if doc_cutoff is None else doc_cutoff
    C, M, S = data["C"], data["M"], data["S"]
    Hs = holdings_tensor(data["H"], C, M, cutoff, quarters)
    est = (C.status == "established").to_numpy()
    ipo25 = (C.status == "ipo_2025H2").to_numpy()
    X = sum(Hs)
    warm = X.sum(0) > 0          # stocks with holdings history by the cutoff
    cold = ~warm
    X = X * warm[None, :]
    Xo, share, nnew = f13_features(data["F"], M, cutoff, quarters, p["min_holders"])

    fit = pd.to_datetime(S.doc_date).to_numpy() <= np.datetime64(doc_cutoff)
    cf = cold & fit              # no-history stocks, documents dated by the cutoff: set the content-fit scale

    # 1. content fit: text profile, plus 13F sector mix x SIC sector
    Cf = text_features(S, p["models"], p["kt"], fit)
    Cf = Cf - Cf[warm].mean(0)
    pop = X.sum(0)
    w = np.where(pop > 0, 1.0 / np.maximum(pop, 1.0) ** p["idf"], 0.0)
    Xw = X * w
    prof = Xw @ Cf / np.maximum(Xw.sum(1, keepdims=True), 1e-12)
    Sc = prof @ Cf.T
    Sc = Sc / Sc[:, cf].std(0).mean()
    sect = np.array([SECTORS.index(sic_sector(int(s))) for s in S.sic.fillna(0)])
    Ss = np.eye(len(SECTORS))[sect]
    S13 = (share - share.mean(0)) @ (Ss - Ss.mean(0)).T
    Sc = Sc + p["w_sector"] * S13 / S13[:, cf].std(0).mean()
    Sc = Sc / Sc[:, cf].std(0).mean()

    # 2. rank-r SVD of [holdings + content fit | full-13F co-holdings]
    r = p["rank"]
    nw = int(warm.sum())
    A = np.hstack([X[:, warm] + p["lam_warm"] * Sc[:, warm], p["gamma"] * Xo])
    U0, s, Vt = np.linalg.svd(A, full_matrices=False)
    U0, V0 = sign_fix(U0[:, :r].copy(), Vt[:r].T.copy())
    U = U0 * np.sqrt(s[:r])
    V = np.zeros((len(C), r))
    V[warm] = V0[:nw] * np.sqrt(s[:r])
    # 3. stocks without history: least squares of beta * Sc[:, s] on the investor factors U
    V[cold] = (p["beta_cold"] * Sc[:, cold]).T @ U0 / np.sqrt(s[:r])
    if r < K - 3:  # unused coordinates stay zero
        U = np.hstack([U, np.zeros((len(U), K - 3 - r))]); V = np.hstack([V, np.zeros((len(V), K - 3 - r))])

    # 4. IPO propensity (investors) against a constant 1 (stocks)
    held_any = np.max(np.stack(Hs), 0)
    a = (p["b_ipo"] * np.log1p(held_any[:, ipo25 & warm].sum(1)) + p["b_new"] * np.log1p(nnew)
         - p["b_est"] * np.log1p(Hs[-1][:, est].sum(1)))
    a = a / a.std() if a.std() > 0 else a
    Uf = np.hstack([U, a[:, None]])
    Vf = np.hstack([V, np.ones((len(V), 1))])

    # 5. pad to a common length so that cosine = dot product / constant
    nu = np.linalg.norm(Uf, axis=1); nv = np.linalg.norm(Vf, axis=1)
    Ru = nu.max() * 1.05; Rv = nv.max() * 1.05
    Uf = np.hstack([Uf, np.sqrt(Ru ** 2 - nu ** 2)[:, None], np.zeros((len(Uf), 1))])
    Vf = np.hstack([Vf, np.zeros((len(Vf), 1)), np.sqrt(Rv ** 2 - nv ** 2)[:, None]])
    assert Uf.shape[1] == K and Vf.shape[1] == K
    return Uf, Vf


def main():
    data = load()
    U, V = build(data)
    cols = [f"d{j}" for j in range(1, K + 1)]
    s = pd.DataFrame(V, columns=cols); s.insert(0, "stock_id", data["C"].stock_id.values)
    m = pd.DataFrame(U, columns=cols); m.insert(0, "manager_id", data["M"].manager_id.values)
    s.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.10f")
    m.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.10f")
    print("wrote stocks.csv", s.shape, "and managers.csv", m.shape)


if __name__ == "__main__":
    main()
