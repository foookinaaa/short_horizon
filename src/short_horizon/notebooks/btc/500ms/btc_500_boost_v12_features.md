# BTC 500 ms v12: feature guide in descending importance
33 features

## What the model predicts

At each BTC prediction timestamp `t` (every 500 ms), CatBoost predicts `y_500ms` for `BTCUSDT_PERP`:

```text
mid(u) = (best_bid(u) + best_ask(u)) / 2
y_500ms(t) = ln(mid(t + 510 ms) / mid(t + 10 ms))
```

The 10 ms delay represents order submission latency. Inputs use observations available through `t`; the future prices belong only to the target. Targets and predictions are decimal log returns. Multiplying by 10,000 expresses them in basis points (bps); 1 bp is 0.01%. Target clipping uses the training period's 0.1% and 99.9% quantiles and is also applied to validation labels. It does not clip feature values. Rows with labels reaching the next phase boundary are purged.

## How importance was calculated

The saved ranking uses **permutation-based interventional SHAP**.

For each explained row, the algorithm starts with background predictions, inserts the row's features in random order, and attributes each prediction change to the feature inserted.

```text
importance_j = 10,000 × mean_over_900_rows(abs(SHAP_j))
share_j (%) = 100 × importance_j / sum_over_features(importance)
expected_prediction + sum_j(SHAP_j) = model_prediction
```

A score of 0.021168 means an average absolute contribution of 0.021168 bps of predicted return.

## Shared notation and data rules

- `p_b`, `p_a`: current best bid/ask price; `m = (p_b + p_a)/2`.
- `q_b`, `q_a`: base-asset quantities at the **best prices only**. `I = (q_b - q_a)/(q_b + q_a)` is top-of-book imbalance.
- `B_k = sum(bid_v01 … bid_v{k})`, `A_k = sum(ask_v01 … ask_v{k})`; `D_k = (B_k - A_k)/(B_k + A_k)` is cumulative bucket-depth imbalance. Bucket volumes are in the **quote currency** (USDT for BTCUSDT), not base-asset units. A bucket is a price-distance interval, not a single order-book level.
- `Q_b(W)`, `Q_s(W)`: buyer-/seller-initiated base quantity summed over `(t-W, t]`. `N_b(W)`, `N_s(W)` are trade counts over the same interval. Buys are aggressive buys, not resting bids.
- `V(W)` is combined buy-and-sell execution VWAP: total traded quote notional divided by total base quantity. `ln` is the natural logarithm; `log1p(z) = ln(1+z)`.
- `ratio(a,b)` in the loaders is `a/b` when finite `b > 0`, zero for finite nonpositive denominators, and NaN for nonfinite arguments. Valid empty books or empty trade windows consequently have zero imbalance.

`book` is sampled every 500 ms; sparse `bbo` records quote changes on the intervening 100 ms grid. Trade rows are completed 100 ms bars: the row ending at `s` covers `(s-100 ms, s]`. Window calculations use bar-end times, including the current completed bar and excluding a bar ending exactly at the lower boundary. The 100 ms features are still evaluated only once per 500 ms prediction row.

Nominal bucket intervals in bps from mid are `0–0.5`, `0.5–1`, `1–1.5`, `1.5–2`, `2–10`, `10–20`, `20–30`, `30–40`, `40–50`, `50–75`, `75–100`. Actual daily boundaries can widen with tick size and live in `meta/daily.parquet`. In particular, `depth_imbalance_1` is not the same feature as best-price `imbalance`.

### Shared Hawkes formulas

For side `a` (buy/sell), decay constant `tau` in milliseconds, and marks `z_a(s)`:

```text
E_a(t; tau, z) = (1000/tau) × sum_{loaded bar ends s <= t}
                              z_a(s) × exp(-(t-s)/tau)
H_tau = (E_buy(count) - E_sell(count)) / (E_buy(count) + E_sell(count))
L_tau = ln(1 + E_buy(count) + E_sell(count))
U_tau = (E_buy(volume) - E_sell(volume)) / (E_buy(volume) + E_sell(volume))
```

Count marks are `buy_n`/`sell_n`; volume marks are `buy_qty`/`sell_qty`. Count states have trades/second units before the logarithm; volume states have base units/second. The factor `1000/tau` makes rates comparable across decay constants. `tau` is an e-folding time: an observation's weight falls to about 36.8% after `tau`, not to zero. A 100 ms kernel has a half-life of about 69.3 ms and is approximated from 100 ms bars.

The dense recurrence is `E_s = exp(-100/tau) × E_(s-100ms) + (1000/tau) × z_s`; absent bars contribute zero. At off-bar query times the state decays by the extra elapsed time. Loaded history starts at UTC midnight minus 120 seconds, initialized from zero; it then accumulates through the day. This is a finite-history approximation, not a rolling hard cutoff at `tau`.

## Detailed definitions

### 1. `depth_imbalance_1`

**What:** bid-versus-ask resting liquidity in the innermost price-distance bucket. **Calculation:** `D_1 = (bid_v01 - ask_v01)/(bid_v01 + ask_v01)` from the current BTC book. **Interpretation:** +1 is entirely bid-side depth, −1 entirely ask-side, zero balanced or empty. For bid volume 300,000 USDT and ask volume 100,000 USDT, the value is 0.5. It measures a wider area than the single best-price queues. Only the first pair of buckets is checked for validity in this original extra feature.

### 2. `microprice_offset_bps`

Saved mean |SHAP|: **0.016851 bps**; attribution share: **5.997241%**.

**What:** best-queue-weighted price displacement from the midpoint. **Calculation:** `10,000 × ((p_a - p_b)/(2m)) × I`, equivalently `10,000 × (microprice - m)/m`, where `microprice = (p_a*q_b + p_b*q_a)/(q_b+q_a)` for positive total quantity. This is a relative price difference, not a log return. **Interpretation:** more bid quantity shifts microprice toward the ask, producing a positive value; more ask quantity gives a negative value. With valid quantities, the offset is bounded by half the spread in bps. It combines direction with spread size; it uses best-price quantities, not bucket volumes.

### 3. `imbalance_cubic`

Saved mean |SHAP|: **0.015227 bps**; attribution share: **5.419283%**.

**What:** a nonlinear transform of BTC best-price queue imbalance. **Calculation:** `I**3` at the current row. **Interpretation:** it preserves direction and shrinks moderate imbalances relative to extreme ones: `0.5**3 = 0.125`, whereas `1**3 = 1`. It adds no new raw information or history, but offers a transformed input to the model. Its separate attribution is affected by dependence on `imbalance` and `imbalance_fifth`.

### 4. `depth_divergence_1_11`

Saved mean |SHAP|: **0.014191 bps**; attribution share: **5.05049%**.

**What:** disagreement between near-mid liquidity and the entire stored depth range. **Calculation:** `D_1 - D_11` at `t`; `D_11` sums all 11 quote-volume buckets per side. **Interpretation:** positive means the innermost bucket is more bid-heavy (or less ask-heavy) than the overall depth, not necessarily that either imbalance is positive. For `D_1=0.6` and `D_11=-0.2`, divergence is 0.8. Range is [−2, 2] on valid inputs. Research depth calculations require all 22 depth fields to be finite and nonnegative.

### 5. `imbalance_fifth`

Saved mean |SHAP|: **0.013893 bps**; attribution share: **4.944491%**.

**What:** a stronger extreme-imbalance transform. **Calculation:** `I**5`. **Interpretation:** signed like `I`, with `0.5**5=0.03125` and `1**5=1`; values away from ±1 shrink more than under the cube. It is dimensionless and deterministic from the same current best queues. High SHAP does not establish independent information beyond the other imbalance transforms.

### 6. `vwap_gap_100ms_bps`

Saved mean |SHAP|: **0.012369 bps**; attribution share: **4.402071%**.

**What:** where the latest 100 ms of BTC executions occurred relative to the current mid. **Calculation:** `10,000 × ln(V(100ms)/m(t))`. Within the window, sum `buy_qty*buy_vwap + sell_qty*sell_vwap` across bars, then divide by total buy plus sell quantity. **Interpretation:** positive means executions averaged above the current mid; negative means below. This is a price-location signal, not a buy/sell volume imbalance. No trades gives zero. A zero-volume side may have a missing VWAP; a positive-volume side needs a finite positive price. Research trade loader.

### 7. `imbalance_residual`

Saved mean |SHAP|: **0.012038 bps**; attribution share: **4.284477%**.

**What:** the part of the current best-queue imbalance left after the Kalman measurement update. **Calculation:** `I_t - K_t`, with `K_t` the filtered imbalance defined in rank 26. Equivalently `(1-gain_t)*(I_t-K_previous)` for a finite observation. **Interpretation:** positive means the latest queue is more bid-heavy than the updated smooth estimate; negative means more ask-heavy. It is the post-update residual, not the pre-update innovation. The first initialized observation each day has residual zero. Dimensionless.

### 8. `imbalance_ETHUSDT_PERP`

Saved mean |SHAP|: **0.011109 bps**; attribution share: **3.953812%**.

**What:** ETH perpetual's current best-price queue balance, used as linked-market context for BTC. **Calculation:** `(ETH_bid_qty - ETH_ask_qty)/(ETH_bid_qty + ETH_ask_qty)` at exactly BTC timestamp `t`. **Interpretation:** positive is ETH bid-heavy, negative ETH ask-heavy. Quantities are in ETH, but normalization removes the scale. This measures resting queues, not ETH executions. Missing file, timestamp, or invalid quantities gives final zero; no stale forward fill.

### 9. `trade_flow_100ms`

Saved mean |SHAP|: **0.010831 bps**; attribution share: **3.854799%**.

**What:** BTC aggressive traded-volume direction in the latest completed 100 ms. **Calculation:** `(Q_b(100ms)-Q_s(100ms))/(Q_b(100ms)+Q_s(100ms))`. **Interpretation:** +1 means all observed volume was buyer-initiated; −1 all seller-initiated; zero balanced or no trades. For 3 BTC bought and 1 BTC sold, the feature is 0.5, regardless of the number of executions. This is a hard window with equal weighting inside it. Invalid quantity pairs are replaced by zero before summing in the research loader.

### 10. `return_500ms_bps`

Saved mean |SHAP|: **0.010463 bps**; attribution share: **3.723757%**.

**What:** BTC's immediately preceding 500 ms log-mid move. **Calculation:** `10,000 × ln(m_quote(t)/m_quote(t-500ms))` using the combined current book, prior book tail, and sparse BBO quotes. Each endpoint uses the most recent quote no later than that endpoint. **Interpretation:** positive is a recent price rise, negative a fall; this supplies recent momentum/reversal context. It is historical and has no 10 ms target delay. Quote prices must be finite, positive, and non-crossed.

### 11. `hawkes_count_imbalance_500ms_ETHUSDT_PERP`

Saved mean |SHAP|: **0.010047 bps**; attribution share: **3.57586%**.

**What:** exponentially weighted buyer/seller trade-count balance in ETH. **Calculation:** ETH `H_500` from the shared Hawkes formulas, using ETH bar counts and a 500 ms e-folding time, evaluated on BTC timestamps. **Interpretation:** positive means recent ETH executions are buyer-dominated in count; negative seller-dominated. Many small executions can dominate this feature even when their total volume is small. Its history decays rather than dropping out after 500 ms. Range [−1, 1].

### 12. `hawkes_count_imbalance_100ms`

Saved mean |SHAP|: **0.009719 bps**; attribution share: **3.45919%**.

**What:** BTC's fastest exponentially decayed trade-count direction. **Calculation:** BTC `H_100`. **Interpretation:** emphasizes the last completed trade bars; +1 is all surviving buy-count excitation and −1 all sell-count excitation. Counts, rather than base quantity, distinguish this from rank 16. A no-excitation denominator gives zero; absent bars allow existing states to decay.

### 13. `depth_imbalance_2`

Saved mean |SHAP|: **0.00946 bps**; attribution share: **3.366929%**.

**What:** bid/ask balance across the first two BTC depth buckets. **Calculation:** `D_2 = (bid_v01+bid_v02-ask_v01-ask_v02)/(bid_v01+bid_v02+ask_v01+ask_v02)`. **Interpretation:** includes a slightly wider price band than rank 1 (nominally through 1 bp, subject to daily boundaries). It is cumulative, not bucket 2 alone. Range [−1, 1]. This research calculation checks all 11 buckets on both sides for validity, even though the formula sums only two.

### 14. `hawkes_count_burst_100_2000ms`

Saved mean |SHAP|: **0.008237 bps**; attribution share: **2.931567%**.

**What:** short-term BTC trade-count acceleration relative to a slower baseline. **Calculation:** `L_100 - L_2000 = ln((1+E_buy_count_100+E_sell_count_100)/(1+E_buy_count_2000+E_sell_count_2000))`. **Interpretation:** positive means the fast estimated count rate exceeds the slow rate, negative means activity has cooled. It has no buy/sell direction on its own. Because rates are normalized by their decay constants, this compares activity scales rather than raw sums. It is dimensionless, not a count and not restricted to [−1, 1].

### 15. `depth_change_500ms`

Saved mean |SHAP|: **0.007993 bps**; attribution share: **2.844826%**.

**What:** recent change in the nearest-bucket liquidity balance. **Calculation:** `D_1(t)-D_1(t-500ms)`, requiring an exact lagged book row. **Interpretation:** positive means near-mid depth became more bid-heavy; negative means more ask-heavy. It can change because of additions, cancellations, executions, or bucket membership changes as mid moves; it does not identify the cause. It is a difference of normalized imbalances, not volume change or a bps return. Range [−2, 2]. Research depth validity checks all buckets.

### 16. `hawkes_volume_imbalance_100ms`

Saved mean |SHAP|: **0.007088 bps**; attribution share: **2.522806%**.

**What:** BTC's fastest exponentially decayed trade-volume direction. **Calculation:** BTC `U_100`, with base-asset quantities as marks. **Interpretation:** positive means decayed buyer-initiated BTC quantity exceeds seller-initiated quantity. Large trades matter more than small ones; one large sell can outweigh many small buys. Unlike rank 9, weights decay exponentially through the loaded history. Range [−1, 1].

### 17. `hawkes_log_trade_rate_100ms`

Saved mean |SHAP|: **0.007036 bps**; attribution share: **2.504088%**.

**What:** BTC's fast, unsigned execution activity. **Calculation:** BTC `L_100 = ln(1+E_buy_count_100+E_sell_count_100)`. **Interpretation:** a larger value means more recent executions per second under the 100 ms kernel, regardless of direction. The logarithm compresses bursts. It is nonnegative on valid data; the underlying rate is trades/second but the logged feature is a numerical log-rate transform. It complements directional imbalances by describing their activity context.

### 18. `imbalance`

Saved mean |SHAP|: **0.00699 bps**; attribution share: **2.487908%**.

**What:** BTC best-price resting queue imbalance, the core signal from which the cube, fifth power, Kalman estimate, and residual are derived. **Calculation:** `I=(q_b-q_a)/(q_b+q_a)` if total is positive, otherwise zero, using current `book.bid_qty` and `book.ask_qty`. **Interpretation:** +1 is entirely bid quantity and −1 entirely ask quantity. For 6 BTC bid and 2 BTC ask, `I=0.5`. Best-price queues can differ greatly from bucket-depth volume. The notebook's core formula tests positive total directly rather than applying the loaders' full nonnegative/finite quantity validation; final nonfinite selected rows are dropped.

### 19. `mid_change_rate_60s`

Saved mean |SHAP|: **0.00658 bps**; attribution share: **2.341846%**.

**What:** fraction of recent valid 500 ms book-price pairs whose mid changed. **Calculation:** over `(t-60s,t]`, average `1[m(s) != m(s-500ms)]` across valid pairs, requiring at least 100 pairs. A pair must be exactly 500 ms apart with valid prices at both endpoints; gaps are excluded. **Interpretation:** 0.8 means the mid changed in 80% of eligible pairs. Range [0, 1]. It is not changes per second, and measures frequency rather than move size. Prior-day book prices warm the window; insufficient pairs leave missing values and the selected row is dropped.

### 20. `log_trade_count_500ms`

Saved mean |SHAP|: **0.006356 bps**; attribution share: **2.262105%**.

**What:** BTC execution frequency in a hard 500 ms window. **Calculation:** `ln(1+N_b(500ms)+N_s(500ms))` from `buy_n` and `sell_n`. **Interpretation:** larger means more executions, with diminishing sensitivity at high counts; e.g. 9 executions gives `ln(10)≈2.303`. It ignores trade size and direction. Zero executions gives zero. Invalid count pairs are treated as zero before summation by the research loader. Unlike Hawkes rates, every execution in the window has equal weight and older bars drop out completely.

### 21. `trade_vwap_gap_500ms_bps`

Saved mean |SHAP|: **0.00599 bps**; attribution share: **2.131927%**.

**What:** average execution-price location over the preceding 500 ms versus current BTC mid. **Calculation:** `10,000 × ln(V(500ms)/m(t))`, from quantity-weighted combined buy/sell notional. **Interpretation:** positive means recent trades averaged above current mid; negative below. For a VWAP 0.01% above mid, the gap is approximately +1 bp. This is the original extra-source loader, whereas rank 6 and rank 33 use research trade calculations. No-trade windows yield zero; invalid active VWAP or quantity makes the window unavailable and finally zero. It is not the difference between buy VWAP and sell VWAP.

### 22. `imbalance_SOLUSDT_PERP`

Saved mean |SHAP|: **0.005565 bps**; attribution share: **1.980457%**.

**What:** SOL perpetual's current best-price queue balance. **Calculation:** `(SOL_bid_qty-SOL_ask_qty)/(SOL_bid_qty+SOL_ask_qty)` at exactly `t`. **Interpretation:** positive is bid-heavy SOL, potentially giving BTC information about broader market pressure. Quantities are SOL units but the ratio is dimensionless and ranges [−1, 1]. It uses the same exact-match and zero-fill rules as the ETH book imbalance; no SOL future return or target enters.

### 23. `return_500ms_bps_ETHUSDT_PERP`

Saved mean |SHAP|: **0.005449 bps**; attribution share: **1.939407%**.

**What:** ETH perpetual's recent price move as context for BTC. **Calculation:** `10,000 × ln(m_ETH(t)/m_ETH(t-500ms))`, requiring valid exact book timestamps at both endpoints. **Interpretation:** positive means ETH rose during the preceding half-second. This can let the model learn cross-market continuation or relative adjustment, but SHAP magnitude alone does not prove ETH leads BTC. Unlike BTC quote returns, this loader uses 500 ms books only and does not backward-fill endpoints from BBO. The preceding day's last 500 ms supports the midnight lag; missing endpoints map to zero.

### 24. `return_100ms_bps`

Saved mean |SHAP|: **0.005415 bps**; attribution share: **1.927055%**.

**What:** BTC's most recent 100 ms quote move. **Calculation:** `10,000 × ln(m_quote(t)/m_quote(t-100ms))` from combined book/BBO observations, with backward endpoint lookup. **Interpretation:** positive means an immediate rise; negative a fall. It gives finer recent-price information than the 500 ms return. Sparse BBO records unchanged intervals implicitly: the latest earlier quote is retained. There is no volatility scaling or annualization. The feature is evaluated on the 500 ms prediction grid, not on every 100 ms bar.

### 25. `imbalance_1000PEPEUSDT_PERP`

Saved mean |SHAP|: **0.005399 bps**; attribution share: **1.921542%**.

**What:** the 1000PEPE perpetual's current best-price queue balance. **Calculation:** `(bid_qty-ask_qty)/(bid_qty+ask_qty)` on that instrument's book at exactly BTC timestamp `t`. **Interpretation:** a dimensionless indication of bid/ask pressure in another active market. The contract's 1000PEPE denomination cancels in this ratio; no price conversion or multiplication by 1,000 is needed. This is not PEPE spot data. Same validation, empty-total, and zero-fill rules as the other cross-book imbalances.

### 26. `imbalance_kalman`

Saved mean |SHAP|: **0.005026 bps**; attribution share: **1.788629%**.

**What:** a causal smoothed estimate of BTC best-price imbalance. **Calculation:** initialize each day's first finite value with `K=I`, variance `P=1`. At each following row, use:

```text
P_prior = P_previous + 0.3 × (elapsed_ms / 500)
gain = P_prior / (P_prior + 1.0)
K_t = K_previous + gain × (I_t - K_previous)
P_t = (1-gain) × P_prior
```

**Interpretation:** persistent imbalance is retained while rapid fluctuations are damped; elapsed-time gaps increase uncertainty and give the next observation more weight. `q=0.3` is process variance per 500 ms, `r=1.0` observation variance. These are fixed parameters, not fitted on targets. Missing measurements skip the measurement update and retain the prior state; their residual is missing. The filter resets daily and receives no previous-day warm-up. It does not use future smoothing.

### 27. `hawkes_signed_burst_100_2000ms`

Saved mean |SHAP|: **0.004892 bps**; attribution share: **1.74104%**.

**What:** fast trade-count direction multiplied by activity acceleration. **Calculation:** `H_100 × (L_100-L_2000)`. **Interpretation:** positive can mean buyer-dominated acceleration **or seller-dominated cooling**; negative can mean seller-dominated acceleration or buyer-dominated cooling. Therefore its sign alone is not simply buy versus sell pressure. If the fast direction is balanced, the feature is near zero even during a large burst. It is a dimensionless interaction and not bounded to [−1, 1].

### 28. `hawkes_log_trade_rate_10000ms`

Saved mean |SHAP|: **0.004839 bps**; attribution share: **1.722403%**.

**What:** slower BTC execution-activity background. **Calculation:** BTC `L_10000`, using a 10-second exponential decay constant. **Interpretation:** larger means sustained recent trading activity, with executions older than 10 seconds still contributing diminishing weight. It is unsigned and log-compressed. It is not `ln(1 + trades in the last 10 seconds)` and not a 10-second hard-window count. The 120-second prior-day warm-up covers 12 of these decay constants.

### 29. `hawkes_log_trade_rate_500ms_ETHUSDT_PERP`

Saved mean |SHAP|: **0.004706 bps**; attribution share: **1.674966%**.

**What:** ETH's exponentially weighted execution activity alongside BTC's own activity features. **Calculation:** ETH `L_500 = ln(1+E_buy_count_500+E_sell_count_500)` on BTC query timestamps. **Interpretation:** larger values mean a more active ETH market, regardless of buy/sell direction or ETH trade size. It can contextualize rank 11's ETH count imbalance. An absent ETH trade file or invalid state is finally zero; valid missing bars cause decay, not forward-filled counts.

### 30. `hawkes_count_burst_500_10000ms`

Saved mean |SHAP|: **0.004618 bps**; attribution share: **1.643405%**.

**What:** medium-fast BTC execution activity versus a slower baseline. **Calculation:** `L_500-L_10000`. **Interpretation:** positive means the half-second rate exceeds the ten-second rate, negative means slower recent activity. It captures a broader burst scale than rank 14's 100 ms versus 2 s comparison. No trade direction is included; the natural log and `+1` stabilize rate comparisons near zero. Values are dimensionless and can be positive or negative.

### 31. `realized_vol_30s_bps`

Saved mean |SHAP|: **0.004241 bps**; attribution share: **1.509312%**.

**What:** dispersion of recent BTC 500 ms log returns over 30 seconds. **Calculation:** construct `r_s=10,000 × ln(m(s)/m(s-500ms))` from exact book endpoints, then take the sample standard deviation of finite returns whose ending times lie in `(t-30s,t]`. With `n` eligible returns:

```text
r_mean = sum(r_s)/n
vol = sqrt(sum((r_s-r_mean)**2)/(n-1))
```

At least 20 finite returns are required; nominally a full window contains 60. **Interpretation:** larger means a more volatile recent market, regardless of direction. The code uses sample standard deviation (ddof=1), not square root of summed squared returns despite the name “realized vol.” Units are bps per 500 ms return; no square-root-of-time or annualization factor is applied. Missing warm-up produces an unavailable research feature, finally zero.

### 32. `volatility_60s_bps`

Saved mean |SHAP|: **0.003683 bps**; attribution share: **1.310682%**.

**What:** slower BTC volatility context. **Calculation:** sample standard deviation of finite **decimal** 500 ms log-mid returns ending in `(t-60s,t]`, multiplied by 10,000. It requires at least 100 valid returns; a full window has 120. Only consecutive book rows exactly 500 ms apart form a return, and invalid or crossed prices are excluded. **Interpretation:** bps dispersion of a typical half-second move, not total volatility accumulated over a minute. Unlike the 30 s research feature, insufficient history remains missing and causes row exclusion at batching. Prior-day price history warms the calculation.

### 33. `vwap_gap_2s_bps`

Saved mean |SHAP|: **0.003506 bps**; attribution share: **1.247742%**.

**What:** execution-price location over a longer BTC trade window. **Calculation:** `10,000 × ln(V(2s)/m(t))`, weighting every buy/sell execution by base quantity in `(t-2s,t]`. **Interpretation:** positive means the two-second execution VWAP lies above current mid; negative below. Its longer memory can reflect price displacement relative to recent trading, but does not alone prescribe continuation or reversal. No trades gives zero; invalid active prices/quantities make the result unavailable before zero filling. It uses the research trade loader and previous-day trade tail.
