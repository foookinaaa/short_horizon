# PEPE 8 s v3: features from most to least important

19 active features from [pepe_8_v3.ipynb](pepe_8_v3.ipynb), ordered by its saved validation SHAP table. Commented-out features are not included. Values match the adjacent [research results](pepe_8_v3_research.json).

## What the model predicts

Every 500 ms, the model predicts PEPE’s price change over the next **8 seconds**, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_8s(t) = ln(mid(t + 8010 ms) / mid(t + 10 ms))
```

`mid` is the price halfway between the best buy and sell prices. `ln` means natural logarithm. A **basis point (bp)** is 0.01%; return and price-gap features below use bps. The prediction target itself is a decimal log return.

The own market is **`1000PEPEUSDT_PERP`**, whose price convention is per 1,000 PEPE. The active `1000PEPEUSDC_PERP` venue uses the same 1,000-PEPE convention. Quantity ratios use the supplied quantities within each market; the code never adds quantities from different assets. PEPE spot basis was screened with the required 1,000-to-1 price adjustment, but no spot-basis feature is active in this selected set.

## Terms used below

- **Bid:** an order waiting to buy. **Ask:** an order waiting to sell.
- **Best bid / best ask:** the highest buy price and lowest sell price.
- **Bucket:** a price band near the mid. Bucket 1 is closest; buckets 1–2 cover a wider band. Each bucket stores the value of waiting orders in USDT. Exact band widths can vary by day.
- **Imbalance:** `(buy amount - sell amount) / (buy amount + sell amount)`. Positive means more on the buy side; negative means more on the sell side. A zero total gives zero.
- **VWAP:** average trade price, weighting by traded quantity. A trade of 2 quantity units has twice the weight of a trade of 1 unit.
- **Buyer-/seller-initiated trade:** an execution classified on the aggressive buy/sell side of the supplied trade summaries, rather than a waiting book order.
- **Spot versus perpetual:** spot is the asset market; a perpetual is a derivative with no expiry. USDT and USDC are quote currencies.
- **Exponential decay:** older observations gradually lose weight. The decay time `τ` is the time after which weight falls to `exp(-1)`, about 37%.

In the formulas, `I` is PEPE’s imbalance at the best prices, `D1` is its imbalance in bucket 1, and `m` means the current mid. Unless another market is named, the source is `1000PEPEUSDT_PERP`.

**Importance** means average absolute SHAP contribution to the predicted return, converted to bps. The percentage is its share of the total mean absolute importance. These are not raw feature units or guaranteed forecasting gains. The sign explanations below describe feature values; they do not guarantee that the model’s response is monotonic. Correlated inputs can share attribution.

The saved SHAP table explains **900 later validation observations**: 300 per chronological fold, with 32 training-only background rows per fold and 16 paired forward/reverse random feature orders. Contributions were checked to reconstruct every explained prediction. The same development folds informed feature selection and parameter tuning.

The measured mean daily validation correlation is **0.145795**, compared with **0.134971** for the original three-feature model under matched sampling. Selection screened 192 candidates and ran 20 Optuna trials (13 complete, 7 pruned). All 90 full-validation days improved against the baseline. These development days informed selection and tuning; the July 15–September 14 holdout was not evaluated.

The selected set has 19 inputs, including four Hawkes features. `microprice_offset_bps` was removed after its contribution changed direction across folds alongside the closely related raw imbalance. Its removal slightly improved validation and made the core imbalance SHAP profiles more consistent. It is not an active model input. Kalman `q=0.001` comes from the original 8s notebook; the smoother is rebuilt from raw daily PEPE book observations before joining fresh `y_8s` labels. Phase boundaries purge the 8,000 ms horizon plus 10 ms delay.

## Feature explanations

### 1. `imbalance`

Importance: **0.106034 bps** (13.536458% of total).

Whether more PEPE is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 quantity units waiting at the best buy price and 2 units at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 2. `imbalance_residual`

Importance: **0.099073 bps** (12.647753% of total).

How far the current PEPE imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`. The smoother uses `q = 0.001`, `r = 1`, and initial variance `P = 1`. Start each day with `smoothed = I` and `P = 1`. For each following observation:

```text
P = previous_P + 0.001 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
imbalance_residual = I - smoothed
```

**Meaning:** Positive means the current order balance is more tilted toward buying than its smoothed value; negative means more tilted toward selling. A longer gap gives the next observation more weight. The filter restarts each day. `imbalance_kalman` is calculated internally but is not a separate active input.

### 3. `depth_imbalance_1`

Importance: **0.088696 bps** (11.323030% of total).

Whether there is more money waiting to buy or sell in the closest price band.

**Calculation:** `B1 = bid_v01`

`A1 = ask_v01`

`D1 = (B1 - A1) / (B1 + A1)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. This measures the closest price band, rather than just the best quote.

### 4. `depth_imbalance_3`

Importance: **0.051889 bps** (6.624250% of total).

Whether there is more money waiting to buy or sell across the 3 closest price bands.

**Calculation:** `B3 = sum(bid_v01 … bid_v03)`

`A3 = sum(ask_v01 … ask_v03)`

`D3 = (B3 - A3) / (B3 + A3)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_2`. The bands are added together before calculating the ratio.

### 5. `depth_imbalance_2`

Importance: **0.049093 bps** (6.267345% of total).

Whether there is more money waiting to buy or sell across the 2 closest price bands.

**Calculation:** `B2 = sum(bid_v01 … bid_v02)`

`A2 = sum(ask_v01 … ask_v02)`

`D2 = (B2 - A2) / (B2 + A2)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_1`. The bands are added together before calculating the ratio.

### 6. `depth_ring_2_4`

Importance: **0.048118 bps** (6.142866% of total).

Whether there is more money waiting to buy or sell in price bands 2 through 4.

**Calculation:** `B = bid_v02 + bid_v03 + bid_v04`

`A = ask_v02 + ask_v03 + ask_v04`

`feature = (B - A) / (B + A)`.

**Meaning:** Looks just outside the closest price band: bucket 1 is excluded. Positive means more buy orders by USDT value; negative means more sell orders. It separates this outer area from the closest-band imbalance.

### 7. `imbalance_ETHUSDT_PERP`

Importance: **0.039090 bps** (4.990295% of total).

Whether more ETH is waiting to buy or sell at its best prices.

**Calculation:** `(ETHUSDT_PERP_bid_qty - ETHUSDT_PERP_ask_qty) / (ETHUSDT_PERP_bid_qty + ETHUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `ETHUSDT_PERP` book at exactly the PEPE prediction timestamp. It gives the PEPE model information about another perpetual market’s order balance. Quantities are compared within that market, rather than combining quantities from different assets.

### 8. `hawkes_count_burst_100_2000ms`

Importance: **0.033148 bps** (4.231671% of total).

Whether PEPE trading activity has accelerated on a fast time scale relative to a slower background.

**Calculation:** `R_100 - R_2000`, where `R_τ = ln(1 + C_buy_τ + C_sell_τ)` and the decayed count states are defined below. Equivalently, `ln((1 + C_buy_100 + C_sell_100) / (1 + C_buy_2000 + C_sell_2000))`.

**Meaning:** Positive means the fast 100 ms trade-count rate exceeds the slower 2-second rate; negative means recent activity has slowed relative to that background. Uses both buy and sell trades from `1000PEPEUSDT_PERP`, so it measures an activity burst without specifying its direction. The states are normalized per second before taking logarithms, making the two decay scales comparable. These scales are decay constants, not hard rolling-window cutoffs.

### 9. `imbalance_change_500ms_BTCUSDT_PERP`

Importance: **0.031328 bps** (3.999395% of total).

How BTC’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `BTC_imbalance_now - BTC_imbalance_500ms_ago`.

**Meaning:** Positive means BTC’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available. This is a cross-market input for the PEPE model.

### 10. `depth_change_500ms`

Importance: **0.030696 bps** (3.918674% of total).

How the balance of nearby PEPE buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the nearby order-value balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. This compares two exact timestamps, rather than subtracting an average.

### 11. `quote_basis_bps_1000PEPEUSDC_PERP`

Importance: **0.029451 bps** (3.759709% of total).

How the 1,000-PEPE/USDC perpetual price compares with the 1,000-PEPE/USDT perpetual price after converting USDC to USDT.

**Calculation:** `10,000 × ln((1000PEPEUSDC_perpetual_mid × USDCUSDT_mid) / 1000PEPEUSDT_perpetual_mid)`.

**Meaning:** Positive means the converted USDC perpetual is more expensive; negative means it is cheaper. A value near `+1 bp` means about `0.01%` higher. Both perpetual prices use the same 1,000-PEPE convention, so no 1,000 multiplier is needed. This differs from a PEPE spot basis, where that adjustment is required. The venue book matches the prediction timestamp exactly; the currency conversion uses the latest quote at or before that time, at most 1,500 ms old. The conversion quote must have finite nonnegative `stale_ms <= 5,000` and a mid within `0.005` of 1. Missing or invalid inputs produce zero.

### 12. `deviation_5s__depth_imbalance_1`

Importance: **0.028165 bps** (3.595602% of total).

How the current PEPE order-value imbalance in the closest price band differs from its average over the last 5 seconds.

**Calculation:** `depth_imbalance_1_now - mean(depth_imbalance_1 over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 13. `vwap_gap_100ms_bps`

Importance: **0.027700 bps** (3.536237% of total).

How the average PEPE trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded PEPE quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 14. `hawkes_log_trade_rate_100ms`

Importance: **0.025824 bps** (3.296748% of total).

How active PEPE trading has been, using an exponentially decayed trade-count rate with a 100 ms time scale.

**Calculation:** `ln(1 + C_buy_100 + C_sell_100)`, using `τ = 100 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It responds sharply to the latest completed trade bars. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 15. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.022895 bps** (2.922842% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOLUSDT_SPOT_bid_qty - SOLUSDT_SPOT_ask_qty) / (SOLUSDT_SPOT_bid_qty + SOLUSDT_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the PEPE prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from SOL perpetual imbalance.

### 16. `venue_imbalance_1000PEPEUSDC_PERP`

Importance: **0.022392 bps** (2.858590% of total).

Whether more quantity is waiting to buy or sell at the best prices in the 1,000-PEPE/USDC perpetual market.

**Calculation:** `(1000PEPEUSDC_PERP_bid_qty - 1000PEPEUSDC_PERP_ask_qty) / (1000PEPEUSDC_PERP_bid_qty + 1000PEPEUSDC_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the USDC perpetual book at exactly the PEPE prediction timestamp. Quantities are compared within that venue, so neither a stablecoin conversion nor a spot/perpetual quantity conversion is needed. This is a separate input from the own-market `1000PEPEUSDT_PERP` imbalance. A zero total gives zero; unavailable auxiliary observations use the neutral-zero fallback.

### 17. `hawkes_count_imbalance_10000ms`

Importance: **0.022235 bps** (2.838600% of total).

Whether recent PEPE trades are more tilted toward buying or selling by trade count, with a 10-second exponential decay scale.

**Calculation:** `J_10000 = (C_buy_10000 - C_sell_10000) / (C_buy_10000 + C_sell_10000)`.

**Meaning:** Positive means more buyer-initiated trades by decayed count; negative means more seller-initiated trades. A trade counts equally regardless of its quantity, but loses weight exponentially as it gets older. With `τ = 10,000 ms`, its weight falls to about 37% after 10 seconds. This uses `1000PEPEUSDT_PERP` trades. No activity gives zero.

### 18. `imbalance_BTCUSDT_PERP`

Importance: **0.016771 bps** (2.141072% of total).

Whether more BTC is waiting to buy or sell at its best prices.

**Calculation:** `(BTCUSDT_PERP_bid_qty - BTCUSDT_PERP_ask_qty) / (BTCUSDT_PERP_bid_qty + BTCUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `BTCUSDT_PERP` book at exactly the PEPE prediction timestamp. It gives the PEPE model information about another perpetual market’s order balance. Quantities are compared within that market, rather than combining quantities from different assets.

### 19. `hawkes_direction_change_500_10000ms`

Importance: **0.010723 bps** (1.368861% of total).

How PEPE's recent buy/sell trade-count balance differs from its slower background balance.

**Calculation:** `J_500 - J_10000`, where `J_τ = (C_buy_τ - C_sell_τ) / (C_buy_τ + C_sell_τ)`; a zero denominator gives zero.

**Meaning:** Positive means the fast 500 ms balance is more tilted toward buying than the 10-second balance; negative means it is more tilted toward selling. For `J_500 = 0.3` and `J_10000 = -0.2`, the feature is `0.5`. A positive difference can also occur when both balances are negative, so it does not necessarily mean that buyers dominate. Uses `1000PEPEUSDT_PERP` trade counts, not waiting book quantities or traded volume.

## How the Hawkes features are calculated

Four Hawkes-style features are active: a log trade-count rate at 100 ms, a count-rate burst comparing 100 ms with 2 seconds, a count imbalance at 10 seconds, and a direction change comparing 500 ms with 10 seconds. All four use **`1000PEPEUSDT_PERP` trades**, evaluated at the PEPE prediction timestamps. None of these active Hawkes features uses BTC, ETH or SOL trades. Shared helper group names containing `btc` do not change the source of unsuffixed inputs.

The data supplies completed 100 ms trade summaries. For each bar ending at time `s`, let `buy_n(s)` and `sell_n(s)` be trade counts. At prediction time `t`:

```text
C_buy_τ(t)  = sum[buy_n(s)  × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
C_sell_τ(t) = sum[sell_n(s) × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
R_τ(t) = ln(1 + C_buy_τ(t) + C_sell_τ(t))
J_τ(t) = (C_buy_τ(t) - C_sell_τ(t)) / (C_buy_τ(t) + C_sell_τ(t))
```

Only bars with `s <= t` enter the sum. Count states have trade-count-per-second units. A zero total gives `J_τ = 0`. The same rate normalization appears on both sides and cancels in the imbalance ratio. No traded-quantity state is an active input in this notebook.

The implementation starts from the previous day's last 120 seconds of available trade bars, then carries the exponential state through the current day. It includes no future bars. Missing bars contribute no new activity and the state decays; a missing current-day trade file is treated as unavailable data and outputs zero. Invalid trade bars make affected features unavailable for the configured 120-second validity window, also producing zero.

These are fixed exponential-kernel states inspired by Hawkes models, rather than fitted point-process intensities. A 10-second decay constant does not mean that trades older than 10 seconds are dropped abruptly.

## Frozen model parameters

The selected CatBoost model uses 750 trees, learning rate `0.015489682048973996`, depth 5, `grow_policy='Depthwise'`, `min_data_in_leaf=1263`, `l2_leaf_reg=2.39166565772096`, `random_strength=2.0561342969680227` and `rsm=0.6526198234141619`. It uses RMSE loss and seed 42, with no validation early stopping. Full settings and the rejected compact comparisons are saved in the adjacent research JSON.
