# SOL 8 s v3: features from most to least important

30 active features from [sol_8_v3.ipynb](sol_8_v3.ipynb), ordered by its saved validation SHAP table. Commented-out features are not included. Values match the adjacent [research results](sol_8_v3_research.json).

## What the model predicts

Every 500 ms, the model predicts SOL’s price change over the next **8 seconds**, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_8s(t) = ln(mid(t + 8010 ms) / mid(t + 10 ms))
```

`mid` is the price halfway between the best buy and sell prices. `ln` means natural logarithm. A **basis point (bp)** is 0.01%; return and price-gap features below use bps. The prediction target itself is a decimal log return.

## Terms used below

- **Bid:** an order waiting to buy. **Ask:** an order waiting to sell.
- **Best bid / best ask:** the highest buy price and lowest sell price.
- **Bucket:** a price band near the mid. Bucket 1 is closest; buckets 1–2 cover a wider band. Each bucket stores the value of waiting orders in USDT. Exact band widths can vary by day.
- **Imbalance:** `(buy amount - sell amount) / (buy amount + sell amount)`. Positive means more on the buy side; negative means more on the sell side. A zero total gives zero.
- **VWAP:** average trade price, weighting by traded quantity. A 2 SOL trade has twice the weight of a 1 SOL trade.
- **Buyer-/seller-initiated trade:** an execution classified on the aggressive buy/sell side of the supplied trade summaries, rather than a waiting book order.
- **Spot versus perpetual:** spot is the asset market; a perpetual is a derivative with no expiry. USDT, USDC, FDUSD and USD1 are quote currencies.
- **Exponential decay:** older observations gradually lose weight. The decay time `τ` is the time after which weight falls to `exp(-1)`, about 37%.

In the formulas, `I` is SOL’s imbalance at the best prices, `D1` is its imbalance in bucket 1, and `m` means the current mid. Unless another market is named, the source is `SOLUSDT_PERP`.

**Importance** means average absolute SHAP contribution to the predicted return, converted to bps. The percentage is its share of the total mean absolute importance. These are not raw feature units or guaranteed forecasting gains. The sign explanations below describe feature values; they do not guarantee that the model’s response is monotonic. Correlated inputs can share attribution.

The saved importance table explains **900 later validation observations**: 300 from each of three chronological folds, with 32 training-only background rows per fold and 16 paired forward/reverse random feature orders. SHAP contributions were checked to reconstruct each model prediction. These development folds also informed feature selection and parameter tuning.

## Feature explanations

### 1. `imbalance`

Importance: **0.117019 bps** (10.786257% of total).

Whether more SOL is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 SOL waiting at the best buy price and 2 SOL at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 2. `microprice_offset_bps`

Importance: **0.109102 bps** (10.056550% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More SOL waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider bid–ask spread makes the effect larger. This is a relative price difference, rather than the log-return formula used for the return and VWAP features.

### 3. `deviation_5s__microprice_offset_bps`

Importance: **0.108643 bps** (10.014262% of total).

How the current microprice offset differs from its average over the last 5 seconds.

**Calculation:** `microprice_offset_bps_now - mean(microprice_offset_bps over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the size-weighted price offset is more positive, or less negative, than its recent average. Units are bps. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 4. `depth_divergence_1_11`

Importance: **0.092582 bps** (8.533756% of total).

How the balance of orders nearest the SOL mid differs from the balance across all 11 price bands.

**Calculation:** `D1 = (bid_v01 - ask_v01) / (bid_v01 + ask_v01)`

`B11 = sum(bid_v01 … bid_v11)`

`A11 = sum(ask_v01 … ask_v11)`

`D11 = (B11 - A11) / (B11 + A11)`

`feature = D1 - D11`.

**Meaning:** Positive means the closest band is more tilted toward buying than the wider book; negative means it is more tilted toward selling. For `D1 = 0.6` and `D11 = 0.2`, the value is `0.4`. The wide-book imbalance includes bucket 1; this compares two nested areas, rather than two disjoint rings. `depth_imbalance_11` is calculated internally but is not a separate active input.

### 5. `depth_imbalance_1`

Importance: **0.085398 bps** (7.871568% of total).

Whether there is more money waiting to buy or sell in the closest price band.

**Calculation:** `B1 = bid_v01`

`A1 = ask_v01`

`D1 = (B1 - A1) / (B1 + A1)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. This measures the closest price band, rather than just the best quote.

### 6. `deviation_5s__imbalance`

Importance: **0.079122 bps** (7.293091% of total).

How the current SOL imbalance at the best prices differs from its average over the last 5 seconds.

**Calculation:** `imbalance_now - mean(imbalance over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the current order balance is more tilted toward buying than its recent average; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 7. `imbalance_residual`

Importance: **0.040991 bps** (3.778383% of total).

How far the current SOL imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`. The smoother uses `q = 0.01`, `r = 1`, and initial variance `P = 1`. Start each day with `smoothed = I` and `P = 1`. For each following observation:

```text
P = previous_P + 0.01 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
imbalance_residual = I - smoothed
```

**Meaning:** Positive means the current order balance is more tilted toward buying than its smoothed value; negative means more tilted toward selling. A longer gap gives the next observation more weight. The filter restarts each day. `imbalance_kalman` is calculated internally but is not a separate active input.

### 8. `mean_2s__microprice_offset_bps`

Importance: **0.037070 bps** (3.416945% of total).

The recent average of SOL’s size-weighted price offset from the mid.

**Calculation:** `mean(microprice_offset_bps over (t - 2 seconds, t])`. The average includes the current observation and requires at least 2 finite observations.

**Meaning:** Positive means the microprice has generally been above the mid during the recent window; negative means below. It smooths the current microprice offset, retaining bps units. This is an average of observed offsets, rather than the offset exactly 2 seconds ago or the average SOL price. Previous-day history warms the window where available; an unavailable auxiliary feature becomes zero.

### 9. `relative_return_eth_sol_2s_bps`

Importance: **0.034609 bps** (3.190069% of total).

How ETH’s price change over the past 2 seconds compares with SOL’s price change over the same interval.

**Calculation:**

```text
r_ETH = 10,000 × ln(ETH_mid(t) / ETH_mid(t - 2 seconds))
r_SOL = 10,000 × ln(SOL_mid(t) / SOL_mid(t - 2 seconds))
feature = r_ETH - r_SOL
```

**Meaning:** Positive means ETH outperformed SOL over the past 2 seconds; negative means SOL outperformed ETH. If ETH rose by approximately 3 bps and SOL rose by approximately 1 bp, the value is approximately `+2 bps`. Uses `ETHUSDT_PERP` and `SOLUSDT_PERP` book mids aligned to the SOL observation grid, with exact past timestamp lookups and previous-day history where available. This compares past returns, not the nominal ETH and SOL price levels or future target returns. Unavailable inputs give zero.

### 10. `deviation_5s__depth_imbalance_1`

Importance: **0.032365 bps** (2.983240% of total).

How the current SOL order-value imbalance in the closest price band differs from its average over the last 5 seconds.

**Calculation:** `depth_imbalance_1_now - mean(depth_imbalance_1 over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 11. `imbalance_ETHUSDT_PERP`

Importance: **0.032233 bps** (2.971125% of total).

Whether more ETH is waiting to buy or sell at its best prices.

**Calculation:** `(ETHUSDT_PERP_bid_qty - ETHUSDT_PERP_ask_qty) / (ETHUSDT_PERP_bid_qty + ETHUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `ETHUSDT_PERP` book at exactly the SOL prediction timestamp. It gives the SOL model information about another perpetual market’s order balance. Quantities are compared within that market, rather than adding BTC, ETH and SOL quantities together.

### 12. `imbalance_change_500ms_ETHUSDT_PERP`

Importance: **0.028749 bps** (2.649978% of total).

How ETH’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `ETH_imbalance_now - ETH_imbalance_500ms_ago`.

**Meaning:** Positive means ETH’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available. This is a cross-market input for the SOL model.

### 13. `imbalance_1000PEPEUSDT_PERP`

Importance: **0.022528 bps** (2.076535% of total).

Whether more 1000PEPE is waiting to buy or sell at its best prices.

**Calculation:** `(1000PEPEUSDT_PERP_bid_qty - 1000PEPEUSDT_PERP_ask_qty) / (1000PEPEUSDT_PERP_bid_qty + 1000PEPEUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `1000PEPEUSDT_PERP` book at exactly the SOL prediction timestamp. It gives the SOL model information about another perpetual market’s order balance. Quantities are compared within that market, rather than adding BTC, ETH and SOL quantities together.

### 14. `venue_imbalance_SOLUSDC_SPOT`

Importance: **0.021086 bps** (1.943586% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDC spot market.

**Calculation:** `(SOLUSDC_SPOT_bid_qty - SOLUSDC_SPOT_ask_qty) / (SOLUSDC_SPOT_bid_qty + SOLUSDC_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the SOL prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from SOL perpetual imbalance.

### 15. `depth_change_500ms`

Importance: **0.019380 bps** (1.786387% of total).

How the balance of nearby SOL buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the nearby order-value balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. This compares two exact timestamps, rather than subtracting an average.

### 16. `depth_imbalance_2`

Importance: **0.019244 bps** (1.773821% of total).

Whether there is more money waiting to buy or sell across the 2 closest price bands.

**Calculation:** `B2 = sum(bid_v01 … bid_v02)`

`A2 = sum(ask_v01 … ask_v02)`

`D2 = (B2 - A2) / (B2 + A2)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_1`. The bands are added together before calculating the ratio. A zero total gives zero.

### 17. `spot_basis_bps_SOLFDUSD_SPOT`

Importance: **0.018875 bps** (1.739855% of total).

How the SOL/FDUSD spot price compares with the SOL/USDT perpetual price after converting FDUSD to USDT.

**Calculation:** `10,000 × ln((SOLFDUSD_spot_mid × FDUSDUSDT_mid) / SOL_perpetual_mid)`.

**Meaning:** Positive means the converted SOL spot price is above the SOL perpetual price; negative means below. A value near `+1 bp` means spot is about `0.01%` higher. Uses SOL prices on both sides of the comparison. The SOL spot book must match the prediction timestamp; the conversion uses an allowed FDUSD/USDT quote from at or before that time. Unavailable or invalid inputs give zero.

### 18. `venue_imbalance_ETHUSDC_SPOT`

Importance: **0.018428 bps** (1.698571% of total).

Whether more ETH is waiting to buy or sell at the best prices in the ETH/USDC spot market.

**Calculation:** `(ETHUSDC_SPOT_bid_qty - ETHUSDC_SPOT_ask_qty) / (ETHUSDC_SPOT_bid_qty + ETHUSDC_SPOT_ask_qty)`.

**Meaning:** Positive means more ETH waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the SOL prediction time. The ratio compares ETH quantities within one market and does not require a stablecoin conversion. This is a cross-market input for SOL, separate from the SOL spot and perpetual imbalances.

### 19. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.018396 bps** (1.695692% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOLUSDT_SPOT_bid_qty - SOLUSDT_SPOT_ask_qty) / (SOLUSDT_SPOT_bid_qty + SOLUSDT_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the SOL prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from SOL perpetual imbalance.

### 20. `spot_basis_bps_SOLUSDT_SPOT`

Importance: **0.018121 bps** (1.670326% of total).

How the SOL/USDT spot price compares with the SOL/USDT perpetual price.

**Calculation:** `10,000 × ln(SOLUSDT_spot_mid / SOLUSDT_perpetual_mid)`.

**Meaning:** Positive means SOL spot is above the SOL perpetual price; negative means below. A value near `+1 bp` means spot is about `0.01%` higher. Both prices describe SOL and are quoted in USDT, so no quote-currency conversion is needed. Uses the spot book at the prediction timestamp; unavailable or invalid prices give zero.

### 21. `imbalance_BTCUSDT_PERP`

Importance: **0.017532 bps** (1.616027% of total).

Whether more BTC is waiting to buy or sell at its best prices.

**Calculation:** `(BTCUSDT_PERP_bid_qty - BTCUSDT_PERP_ask_qty) / (BTCUSDT_PERP_bid_qty + BTCUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `BTCUSDT_PERP` book at exactly the SOL prediction timestamp. It gives the SOL model information about another perpetual market’s order balance. Quantities are compared within that market, rather than adding BTC, ETH and SOL quantities together.

### 22. `depth_ring_2_4`

Importance: **0.014282 bps** (1.316493% of total).

Whether there is more money waiting to buy or sell in SOL price bands 2 through 4.

**Calculation:** `B = bid_v02 + bid_v03 + bid_v04`

`A = ask_v02 + ask_v03 + ask_v04`

`feature = (B - A) / (B + A)`.

**Meaning:** Looks just outside the closest price band: bucket 1 is excluded. Positive means more buy orders by USDT value; negative means more sell orders. It separates this outer area from the closest-band imbalance. A zero total gives zero.

### 23. `hawkes_volume_imbalance_10000ms`

Importance: **0.014003 bps** (1.290762% of total).

Whether recent SOL trading is more tilted toward buying or selling by traded quantity, using a 10-second exponential decay scale.

**Calculation:** `(V_buy_10000 - V_sell_10000) / (V_buy_10000 + V_sell_10000)`, using the decayed SOL quantity states defined below.

**Meaning:** Positive means more recent buyer-initiated SOL quantity; negative means more seller-initiated quantity. Large trades matter more than small trades. With `τ = 10000 ms`, a trade retains about 37% of its original weight after 10 seconds; older trades lose weight gradually instead of being dropped at a fixed cutoff. A zero total gives zero. This is a normalized signed ratio, not a log activity rate. The saved dependence plots show a broadly decreasing SHAP response across the three folds: a positive input value does not automatically imply a positive predicted return.

### 24. `spot_basis_bps_SOLUSDC_SPOT`

Importance: **0.013799 bps** (1.271965% of total).

How the SOL/USDC spot price compares with the SOL/USDT perpetual price after converting USDC to USDT.

**Calculation:** `10,000 × ln((SOLUSDC_spot_mid × USDCUSDT_mid) / SOL_perpetual_mid)`.

**Meaning:** Positive means the converted SOL spot price is above the SOL perpetual price; negative means below. A value near `+1 bp` means spot is about `0.01%` higher. Uses SOL prices on both sides of the comparison. The conversion uses an allowed USDC/USDT quote from at or before the prediction time.

### 25. `trade_flow_100ms`

Importance: **0.012649 bps** (1.165944% of total).

Whether more SOL was traded by aggressive buyers or aggressive sellers over the last 100 ms.

**Calculation:** `B = buy_qty over (t - 100 ms, t]`

`S = sell_qty over (t - 100 ms, t]`

`feature = (B - S) / (B + S)`.

**Meaning:** Positive means more buyer-initiated traded quantity; negative means more seller-initiated quantity. For 3 SOL bought aggressively and 1 SOL sold aggressively, the value is `0.5`. Measures executed trades, unlike book imbalance, which measures waiting orders. No traded quantity gives zero.

### 26. `depth_imbalance_3`

Importance: **0.012158 bps** (1.120704% of total).

Whether there is more money waiting to buy or sell across the 3 closest price bands.

**Calculation:** `B3 = sum(bid_v01 … bid_v03)`

`A3 = sum(ask_v01 … ask_v03)`

`D3 = (B3 - A3) / (B3 + A3)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_2`. The bands are added together before calculating the ratio. A zero total gives zero.

### 27. `depth_change_2s`

Importance: **0.012006 bps** (1.106692% of total).

How the balance of nearby SOL buy/sell orders changed over the last 2 seconds.

**Calculation:** `D1_now - D1_2_seconds_ago`.

**Meaning:** Positive means the nearby order-value balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. This compares two exact book timestamps, rather than subtracting a rolling average. Previous-day history is used when needed and available; an unavailable auxiliary feature becomes zero.

### 28. `venue_return_500ms_bps_ETHUSD1_SPOT`

Importance: **0.011954 bps** (1.101824% of total).

How the ETH/USD1 spot mid changed over the last 500 ms.

**Calculation:** `10,000 × ln(ETHUSD1_spot_mid(t) / ETHUSD1_spot_mid(t - 500 ms))`.

**Meaning:** Positive means ETH rose against USD1; negative means it fell. Uses exact book observations at the SOL prediction timestamp and 500 ms earlier, with previous-day history when available. No USD1-to-USDT conversion is applied: both prices use the same quote currency, so USD1 movements can also affect the measured return. This is a past return from another market, rather than SOL’s future 8-second target. Unavailable or invalid prices give zero.

### 29. `vwap_gap_100ms_bps`

Importance: **0.011302 bps** (1.041758% of total).

How the average SOL trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded SOL quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 30. `imbalance_change_500ms_BTCUSDT_PERP`

Importance: **0.011259 bps** (1.037832% of total).

How BTC’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `BTC_imbalance_now - BTC_imbalance_500ms_ago`.

**Meaning:** Positive means BTC’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available. This is a cross-market input for the SOL model.

## How the Hawkes feature is calculated

One Hawkes-style feature is active: **SOL perpetual volume imbalance with a 10-second decay constant**. It uses `SOLUSDT_PERP` trades. The count-rate, log-volume-rate, shorter-decay and cross-market Hawkes candidates remain inactive. Shared helper names containing `btc` do not change this feature’s source market.

The data supplies completed 100 ms trade summaries. For each bar ending at time `s`, let `buy_qty(s)` and `sell_qty(s)` be executed SOL quantities. At SOL prediction time `t`:

```text
τ_ms = 10000
V_buy_τ(t)  = sum[buy_qty(s)  × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
V_sell_τ(t) = sum[sell_qty(s) × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
feature = (V_buy_τ - V_sell_τ) / (V_buy_τ + V_sell_τ)
```

Only bars with `s <= t` enter the sum. The states have SOL-per-second units. Their common per-second normalization cancels in the imbalance ratio, leaving a dimensionless value between `-1` and `+1`. A zero total gives zero.

The implementation starts from the previous day’s last 120 seconds of available trade bars, then carries the exponential state through the current day. It includes no future bars. Missing bars contribute no new quantity and the states decay; a missing current-day trade file is treated as unavailable data and outputs zero. Invalid quantity bars make the affected feature unavailable for the configured 120-second validity window, also producing zero.

This is a fixed exponential-kernel state inspired by Hawkes models, rather than a fitted point-process intensity. A 10-second decay constant does not mean that trades older than 10 seconds are dropped abruptly. Zero from unavailable inputs is a fallback, not evidence that trading activity was absent.

