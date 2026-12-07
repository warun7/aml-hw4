# HW4 design: who should be in the room

## Data and cutoffs

Holdings: four 2025 quarter-ends, filed by 2 March 2026. Everything else is dated EDGAR data (`external.parquet`):

- **Company text.** For established stocks, the latest 10-K/20-F filed before 15 August 2025, my earliest backtest date. For listings, the last full S-1/F-1 filed before listing, skipping exhibit-only amendments. I keep the 2,000-word window richest in self-description ("we are a"), net of risk-factor and offering language. all-mpnet-base-v2 and e5-large-v2, pinned and run locally, embed it; no model is asked about a company.
- **SIC code:** a listing's from its own prospectus cover (EDGAR's current code, possibly assigned later, differs for 17 of 97); otherwise EDGAR's.
- **Full 13F-HRs** of every investor, 2025 quarters: about 30,000 long positions each, with filing dates.

## Cosine as a designed dot product

d15 (investors) and d16 (stocks) pad every vector to one common length. Cosine then equals the d1–d14 dot product divided by a constant, which I design directly. Against plain cosine: Test 3 +.006–.012, Test 1 +.021 (B) and −.004 (A).

## Content fit

Company content is 32 principal components per text model, fitted only on documents dated by 2 March 2026; later prospectuses are projected. An investor's profile is the mean content of its holdings, weighted 1/popularity, so its IPO and niche positions outweigh its mega-caps. Content fit is profile · content, plus a half-weight term matching the investor's 13F sector mix (issuer-name keywords) to the company's SIC sector.

## Factors (d1–d13)

The affinity matrix has two blocks:

- **Stocks with holdings history:** quarters held (0–4) plus 0.2 × content fit.
- **Full-13F issuers, weight 0.75:** the same counts for every issuer at least three investors hold in their full 13Fs, the 197 stocks included (excluding them cost .010–.011 on Test 3). They describe each investor's whole book.

A rank-13 SVD gives U√s for investors and V√s for stocks, signs fixed by the largest loading.

A stock without holdings history (64 listings) gets the least-squares fit of 0.75 × its content-fit column onto the 13 investor factors, keeping only text matches holdings can express. This beat adding those columns to the SVD on fold A's Test 2 (.735 vs .691) and Test 3, not on fold B's six pairs.

## IPO propensity (d14)

Who buys new listings at all is Test 1's strongest signal; two-thirds of investors held no 2025H2 listing in December.

> a = 1.25·log1p(2025H2-listing positions) + 0.27·log1p(issuers new to the 13Fs since March) − 0.27·log1p(December established positions), standardised.

Weights: a logistic regression of October–December 2025 IPO participation on September features (leave-one-listing-out AUC 0.87). Every stock has 1 on d14, so it moves Test 1, cancels exactly in Test 2 and is constant within Test 3's per-investor ranking.

## Testing

Two strict folds rerun all three tests using only what was public at the fold date, text transformations and scales included; evaluated listings add only their own pre-IPO filing, as in the real test.

- **Fold A** (15 August 2025, Q1–Q2): 14 later listings, 90 pairs; Test 3 June→December, two quarters ahead like the real test.
- **Fold B** (15 November 2025, Q1–Q3): 4 listings, 6 pairs, the only fold with IPO history; Test 3 September→December.

| AUC | A T1 | A T2 | A T3 | B T1 | B T2 | B T3 |
|---|---|---|---|---|---|---|
| **final** | **.860** | **.735** | **.654** | **.912** | **.811** | **.687** |
| no full-13F columns | .851 | .678 | .634 | .913 | .783 | .671 |
| no 13F sector term | .856 | .661 | .654 | .907 | .780 | .687 |
| no propensity | .767 | .735 | .654 | .791 | .811 | .687 |
| no new-issue count | .723 | .735 | .654 | .914 | .811 | .687 |

Propensity weights were fitted on October–December 2025 outcomes, overlapping both folds' Test 1, which is therefore optimistic.

## Choices and 16 dimensions

- **Holdings model:** plain SVD matched implicit ALS and neighbour methods on Test 3 (0.62–0.67), and is deterministic.
- **Text:** e5 was the best single model (Test 2 .739/.815; bge .714/.755); adding mpnet changed little. Text beat SIC sectors alone on Test 2 (.661/.780 against .648/.565).
- **Rank:** Tests 2 and 3 rose up to rank 12–13 (fold A Test 2: .670 at rank 6, .735 at 13), giving 13 factors + 1 propensity + 2 pads.
- **Weights:** chosen from plateaus, not peaks; fold B is tiny.
- **Dropped:** a popularity bias (no gain) and offering size, which predicted how many investors buy (ρ = 0.57) but not which kind.

## Limits

Validation rests on 14 listings. The keywords classify under a third of issuers, and anything outside the 13Fs is unseen.
