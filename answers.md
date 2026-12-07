# HW4 answers

## 1.

AUC is the share of holder–non-holder pairs in which the holder scores higher. Any strictly increasing transformation of the cosines keeps every pairwise order, so AUC is unchanged.

A non-rank alternative is log-loss (or Brier score) after mapping cosine to a probability with a logistic fit. It shows calibration: how many called investors will actually buy, and how far down the list to call.

It can mislead because few investors buy any listing. A flat low-probability forecast then scores well, and a good ranker is penalised when its mapping was fitted in another period.

## 2.

Stocks with history: a rank-13 truncated SVD, minimising ‖A − UVᵀ‖²_F. Here A_is = (quarters i reported s) + 0.2·contentfit_is, alongside 0.75 × quarter counts for every full-13F issuer (≥3 holders).

Stocks without history: v_s = argmin_v ‖0.75·contentfit_·s − Uv‖². d14 is the closed-form IPO propensity, and d15–d16 are pads.

A missing holding enters A as 0, weighted like an observed position. "Never looked", "too small" and "rejected" are therefore conflated, and the SVD fills in a score from similar investors.

Sixteen dimensions lose niche specialisms, position sizes and the order of entries and exits.

## 3.

Yes, Test 1 could still score well. It ranks investors within one listing, so a common stock vector aligned with an "IPO buyer" direction ranks habitual IPO buyers first. An IPO-propensity score from September features alone reached about 0.87 on October–December 2025 listings.

Test 2 would score exactly 0.5. With v_A = v_B, cos(i,A) + cos(j,B) = cos(i,B) + cos(j,A), so every comparison ties.

A high Test 1 score can therefore come entirely from knowing who buys IPOs in general, without matching any investor to any company. Test 2 isolates that matching.

## 4.

**Follow-on offerings and block trades:** the best buyers for a stake are high-cosine non-holders. Shared holdings capture mandate and style beyond sector. Before trusting it, I would check that high-cosine investors took allocations in past follow-ons.

**Peer groups for valuation or benchmarking:** stock-to-stock cosine groups companies by shared investor base, which complements SIC codes. Before relying on it, I would want the groups to be stable across quarters and to beat SIC peers at predicting return co-movement and valuation multiples.

## 5.

First, a 13F is a quarter-end snapshot of long US-listed equity. Shares bought and sold within the quarter, shorts, swaps and confidential positions are invisible, and a reported long may be a hedge.

Second, positions reflect constraints, not only interest. IPO allocations are rationed by the bank, mandates and liquidity limits cap sizes, and an investor that flipped its allocation shows nothing.

An extra test: score against the bank's book-building records (investors' indications of interest and orders). Without those, count only new positions above a minimum portfolio weight, so token holdings don't count as conviction.

## 6.

The advantage would mostly disappear, because everyone would mine the same public 13F and EDGAR data. The edge would move to proprietary inputs: order books, roadshow feedback and relationships.

Banks would crowd the same IPO-active funds, which would gain bargaining power over allocations and pricing. Overlooked investors would become an opening for contrarian banks.

Companies' shareholder bases would grow more alike, raising correlated-selling risk.

Investors might shape their visible holdings to get called. Allocations steered by the tools would also feed future 13Fs, making the data self-confirming and less informative.
