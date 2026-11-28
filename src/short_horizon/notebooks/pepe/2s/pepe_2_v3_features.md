# PEPE 2 s v3: features from most to least important

39 active features from [pepe_2_v3.ipynb](pepe_2_v3.ipynb), ordered by its saved validation SHAP table. Commented-out features are not included. Values match the adjacent [research results](pepe_2_v3_research.json).

## What the model predicts

Every 500 ms, the model predicts PEPE’s price change over the next **2 seconds**, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_2s(t) = ln(mid(t + 2010 ms) / mid(t + 10 ms))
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

The measured mean daily validation correlation is **0.224504**, compared with **0.201501** for the original three-feature model under matched sampling. Selection screened 192 candidates and ran 20 Optuna trials (11 complete, nine pruned). All 90 full-validation days improved against the baseline. These development days informed selection and tuning; the July 15–September 14 holdout was not evaluated.

## Feature explanations

### 1. `depth_imbalance_1`

Importance: **0.114431 bps** (14.213251% of total).

Whether there is more money waiting to buy or sell in the closest price band.

**Calculation:** `B1 = bid_v01`

`A1 = ask_v01`

`D1 = (B1 - A1) / (B1 + A1)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. This measures the closest price band, rather than just the best quote.

### 2. `imbalance`

Importance: **0.067884 bps** (8.431769% of total).

Whether more PEPE is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 quantity units waiting at the best buy price and 2 units at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 3. `depth_divergence_1_11`

Importance: **0.066469 bps** (8.255912% of total).

How the balance of orders nearest the PEPE mid differs from the balance across all 11 price bands.

**Calculation:** `D1 = (bid_v01 - ask_v01) / (bid_v01 + ask_v01)`

`B11 = sum(bid_v01 … bid_v11)`

`A11 = sum(ask_v01 … ask_v11)`

`D11 = (B11 - A11) / (B11 + A11)`

`feature = D1 - D11`.

**Meaning:** Positive means the closest band is more tilted toward buying than the wider book; negative means it is more tilted toward selling. For `D1 = 0.6` and `D11 = 0.2`, the value is `0.4`. The wide-book imbalance includes bucket 1; this compares two nested areas, rather than two disjoint rings. `depth_imbalance_11` is calculated internally but is not a separate active input.

### 4. `microprice_offset_bps`

Importance: **0.066085 bps** (8.208306% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More PEPE waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider bid–ask spread makes the effect larger. This is a relative price difference, rather than the log-return formula used for the return and VWAP features.

### 5. `imbalance_residual`

Importance: **0.050103 bps** (6.223157% of total).

How far the current PEPE imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`. The smoother uses `q = 0.003`, `r = 1`, and initial variance `P = 1`. Start each day with `smoothed = I` and `P = 1`. For each following observation:

```text
P = previous_P + 0.003 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
imbalance_residual = I - smoothed
```

**Meaning:** Positive means the current order balance is more tilted toward buying than its smoothed value; negative means more tilted toward selling. A longer gap gives the next observation more weight. The filter restarts each day. `imbalance_kalman` is calculated internally but is not a separate active input.

### 6. `depth_ring_2_4`

Importance: **0.032094 bps** (3.986295% of total).

Whether there is more money waiting to buy or sell in price bands 2 through 4.

**Calculation:** `B = bid_v02 + bid_v03 + bid_v04`

`A = ask_v02 + ask_v03 + ask_v04`

`feature = (B - A) / (B + A)`.

**Meaning:** Looks just outside the closest price band: bucket 1 is excluded. Positive means more buy orders by USDT value; negative means more sell orders. It separates this outer area from the closest-band imbalance.

### 7. `deviation_5s__microprice_offset_bps`

Importance: **0.023825 bps** (2.959225% of total).

How the current microprice offset differs from its average over the last 5 seconds.

**Calculation:** `microprice_offset_bps_now - mean(microprice_offset_bps over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the size-weighted price offset is more positive, or less negative, than its recent average. Units are bps. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 8. `imbalance_ETHUSDT_PERP`

Importance: **0.023771 bps** (2.952492% of total).

Whether more ETH is waiting to buy or sell at its best prices.

**Calculation:** `(ETHUSDT_PERP_bid_qty - ETHUSDT_PERP_ask_qty) / (ETHUSDT_PERP_bid_qty + ETHUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `ETHUSDT_PERP` book at exactly the PEPE prediction timestamp. It gives the PEPE model information about another perpetual market’s order balance. Quantities are compared within that market, rather than combining quantities from different assets.

### 9. `imbalance_change_500ms_ETHUSDT_PERP`

Importance: **0.022499 bps** (2.794578% of total).

How ETH’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `ETH_imbalance_now - ETH_imbalance_500ms_ago`.

**Meaning:** Positive means ETH’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available. This is a cross-market input for the PEPE model.

### 10. `venue_return_500ms_bps_1000PEPEUSDC_PERP`

Importance: **0.020445 bps** (2.539469% of total).

How the 1,000-PEPE/USDC perpetual mid changed over the last 500 ms.

**Calculation:** `10,000 × ln(1000PEPEUSDC_perpetual_mid(t) / 1000PEPEUSDC_perpetual_mid(t - 500 ms))`.

**Meaning:** Positive means the perpetual price rose against USDC; negative means it fell. Uses exact book observations at the PEPE prediction time and 500 ms earlier, with previous-day history where available. No USDC-to-USDT conversion is applied: this is a return within one USDC-quoted market, not a cross-currency price-level comparison. USDC movements can affect that return. Both price observations use the same 1,000-PEPE convention, so no 1,000 multiplier is needed. Unavailable or invalid prices give zero.

### 11. `imbalance_SOLUSDT_PERP`

Importance: **0.019156 bps** (2.379376% of total).

Whether more SOL is waiting to buy or sell at its best prices.

**Calculation:** `(SOLUSDT_PERP_bid_qty - SOLUSDT_PERP_ask_qty) / (SOLUSDT_PERP_bid_qty + SOLUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `SOLUSDT_PERP` book at exactly the PEPE prediction timestamp. It gives the PEPE model information about another perpetual market’s order balance.

### 12. `return_500ms_bps`

Importance: **0.018640 bps** (2.315175% of total).

How PEPE’s quoted mid price changed over the last 500 ms.

**Calculation:** `10,000 × ln(mid_quote_at_or_before_t / mid_quote_at_or_before_(t - 500 ms))`.

**Meaning:** Positive means the price rose; negative means it fell. Quotes combine book snapshots and best-bid/ask updates, carrying past observations forward only. This differs from research volatility returns, which require exact 500 ms book observations. Unavailable or invalid price inputs give zero.

### 13. `imbalance_change_500ms_BTCUSDT_PERP`

Importance: **0.018437 bps** (2.290034% of total).

How BTC’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `BTC_imbalance_now - BTC_imbalance_500ms_ago`.

**Meaning:** Positive means BTC’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available. This is a cross-market input for the PEPE model.

### 14. `imbalance_change_500ms_SOLUSDT_PERP`

Importance: **0.018338 bps** (2.277759% of total).

How SOL’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `SOL_imbalance_now - SOL_imbalance_500ms_ago`.

**Meaning:** Positive means SOL’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available.

### 15. `trade_flow_100ms`

Importance: **0.017746 bps** (2.204219% of total).

Whether more PEPE was traded by aggressive buyers or aggressive sellers over the last 100 ms.

**Calculation:** `B = buy_qty over (t - 100 ms, t]`

`S = sell_qty over (t - 100 ms, t]`

`feature = (B - S) / (B + S)`.

**Meaning:** Positive means more buyer-initiated traded quantity; negative means more seller-initiated quantity. For 3 quantity units bought aggressively and 1 unit sold aggressively, the value is `0.5`. Measures executed trades, unlike book imbalance, which measures waiting orders. No traded quantity gives zero.

### 16. `depth_imbalance_2`

Importance: **0.016662 bps** (2.069494% of total).

Whether there is more money waiting to buy or sell across the 2 closest price bands.

**Calculation:** `B2 = sum(bid_v01 … bid_v02)`

`A2 = sum(ask_v01 … ask_v02)`

`D2 = (B2 - A2) / (B2 + A2)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_1`. The bands are added together before calculating the ratio.

### 17. `depth_imbalance_4`

Importance: **0.016151 bps** (2.006019% of total).

Whether there is more money waiting to buy or sell across the 4 closest price bands.

**Calculation:** `B4 = sum(bid_v01 … bid_v04)`

`A4 = sum(ask_v01 … ask_v04)`

`D4 = (B4 - A4) / (B4 + A4)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_3`. The bands are added together before calculating the ratio.

### 18. `depth_change_500ms`

Importance: **0.016070 bps** (1.995993% of total).

How the balance of nearby PEPE buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the nearby order-value balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. This compares two exact timestamps, rather than subtracting an average.

### 19. `depth_imbalance_3`

Importance: **0.015621 bps** (1.940218% of total).

Whether there is more money waiting to buy or sell across the 3 closest price bands.

**Calculation:** `B3 = sum(bid_v01 … bid_v03)`

`A3 = sum(ask_v01 … ask_v03)`

`D3 = (B3 - A3) / (B3 + A3)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_2`. The bands are added together before calculating the ratio.

### 20. `deviation_5s__imbalance`

Importance: **0.015265 bps** (1.896034% of total).

How the current PEPE imbalance at the best prices differs from its average over the last 5 seconds.

**Calculation:** `imbalance_now - mean(imbalance over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the current order balance is more tilted toward buying than its recent average; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 21. `vwap_gap_100ms_bps`

Importance: **0.014057 bps** (1.745955% of total).

How the average PEPE trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded PEPE quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 22. `venue_imbalance_1000PEPEUSDC_PERP`

Importance: **0.013450 bps** (1.670639% of total).

Whether more quantity is waiting to buy or sell at the best prices in the 1,000-PEPE/USDC perpetual market.

**Calculation:** `(1000PEPEUSDC_PERP_bid_qty - 1000PEPEUSDC_PERP_ask_qty) / (1000PEPEUSDC_PERP_bid_qty + 1000PEPEUSDC_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the USDC perpetual book at exactly the PEPE prediction timestamp. Quantities are compared within that venue, so neither a stablecoin conversion nor a spot/perpetual quantity conversion is needed. This is a separate input from the own-market `1000PEPEUSDT_PERP` imbalance. A zero total gives zero; unavailable auxiliary observations use the neutral-zero fallback.

### 23. `deviation_5s__depth_imbalance_1`

Importance: **0.012332 bps** (1.531708% of total).

How the current PEPE order-value imbalance in the closest price band differs from its average over the last 5 seconds.

**Calculation:** `depth_imbalance_1_now - mean(depth_imbalance_1 over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 24. `deviation_5s__trade_vwap_gap_500ms_bps`

Importance: **0.011455 bps** (1.422794% of total).

How the current 500 ms trade VWAP gap differs from its average over the last 5 seconds.

**Calculation:** `trade_vwap_gap_500ms_bps_now - mean(trade_vwap_gap_500ms_bps over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means recent execution prices are further above the current mid, or less far below it, than usual over these 5 seconds. Units are bps. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 25. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.010267 bps** (1.275265% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOLUSDT_SPOT_bid_qty - SOLUSDT_SPOT_ask_qty) / (SOLUSDT_SPOT_bid_qty + SOLUSDT_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the PEPE prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from SOL perpetual imbalance.

### 26. `trade_vwap_gap_500ms_bps`

Importance: **0.009564 bps** (1.187972% of total).

How the average PEPE trade price over the last 500 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_500_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded PEPE quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 27. `depth_x_vol_ratio`

Importance: **0.009318 bps** (1.157421% of total).

The nearby PEPE order-value imbalance, scaled by whether recent volatility is high or low relative to the last minute.

**Calculation:** `D1 × (sample_std(r over the last 5 seconds) / sample_std(r over the last 60 seconds))`, where `r(t) = 10,000 × ln(mid(t) / mid(t - 500 ms))`.

**Meaning:** The sign follows nearby order imbalance. Its magnitude is larger when 5-second volatility exceeds 60-second volatility. Requires at least 5 finite returns for the short estimate and 30 for the long estimate. A zero denominator gives zero. This interaction’s 60-second estimate uses a different minimum count from `volatility_60s_bps`.

### 28. `imbalance_BTCUSDT_PERP`

Importance: **0.009262 bps** (1.150352% of total).

Whether more BTC is waiting to buy or sell at its best prices.

**Calculation:** `(BTCUSDT_PERP_bid_qty - BTCUSDT_PERP_ask_qty) / (BTCUSDT_PERP_bid_qty + BTCUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `BTCUSDT_PERP` book at exactly the PEPE prediction timestamp. It gives the PEPE model information about another perpetual market’s order balance. Quantities are compared within that market, rather than combining quantities from different assets.

### 29. `venue_imbalance_SOLUSDC_SPOT`

Importance: **0.007581 bps** (0.941634% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDC spot market.

**Calculation:** `(SOLUSDC_SPOT_bid_qty - SOLUSDC_SPOT_ask_qty) / (SOLUSDC_SPOT_bid_qty + SOLUSDC_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the PEPE prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from SOL perpetual imbalance.

### 30. `mid_change_rate_60s`

Importance: **0.006042 bps** (0.750428% of total).

How often PEPE’s mid price changed between consecutive 500 ms observations over the last minute.

**Calculation:** `number of valid 500 ms price pairs with different mids / number of valid 500 ms price pairs` in `(t - 60 seconds, t]`. Requires at least 100 valid pairs.

**Meaning:** A value of `0.7` means the mid changed in 70% of eligible pairs. It measures price activity, without measuring the direction or size of the changes. Pairs spanning missing grid observations are excluded.

### 31. `hawkes_log_trade_rate_2000ms_BTCUSDT_PERP`

Importance: **0.005705 bps** (0.708568% of total).

How active BTC perpetual trading has been, using an exponentially decayed trade-count rate with a 2-second time scale.

**Calculation:** `ln(1 + C_BTC_buy_2000 + C_BTC_sell_2000)`.

**Meaning:** Higher values mean more recent BTC trades from both sides. The states use `BTCUSDT_PERP` completed trade bars, evaluated at PEPE prediction timestamps. The explicit suffix identifies the source market; unsuffixed Hawkes features use 1000PEPE perpetual trades. The feature measures activity, without distinguishing buy from sell pressure. The logarithm compresses large activity spikes, and the time scale is a decay constant rather than a hard rolling-window cutoff.

### 32. `hawkes_log_volume_rate_100ms`

Importance: **0.005292 bps** (0.657303% of total).

How active PEPE trading has been by traded quantity, using an exponentially decayed quantity rate with a 100 ms time scale.

**Calculation:** `ln(1 + V_buy_100 + V_sell_100)`, using the volume states defined below.

**Meaning:** Higher values mean more recent traded quantity across both sides of `1000PEPEUSDT_PERP`. Large trades matter more than small trades, unlike a trade-count rate. It measures activity without distinguishing buying from selling. The logarithm compresses large quantity spikes. Uses the supplied perpetual quantity units per second; the code does not multiply these quantities by 1,000 or combine them with quantities from another market.

### 33. `volatility_60s_bps`

Importance: **0.004999 bps** (0.620948% of total).

How variable PEPE’s 500 ms price changes have been during the last minute.

**Calculation:** `sample_std(10,000 × ln(mid(t) / mid(t - 500 ms)))` over `(t - 60 seconds, t]`, with sample standard deviation (`ddof = 1`) and at least 100 finite returns.

**Meaning:** Higher values mean larger typical short price changes, without specifying their direction. This is the standard deviation of individual 500 ms returns, rather than the total return or a square-root-scaled volatility for an entire minute. Returns across missing grid observations are excluded.

### 34. `hawkes_log_trade_rate_500ms_ETHUSDT_PERP`

Importance: **0.004745 bps** (0.589305% of total).

How active ETH perpetual trading has been, using an exponentially decayed trade-count rate with a 500 ms time scale.

**Calculation:** `ln(1 + C_ETH_buy_500 + C_ETH_sell_500)`.

**Meaning:** Higher values mean more recent ETH trades from both sides. The states use `ETHUSDT_PERP` completed trade bars, evaluated at PEPE prediction timestamps. The explicit suffix identifies the source market; unsuffixed Hawkes features use 1000PEPE perpetual trades. The feature measures activity, without distinguishing buy from sell pressure. The logarithm compresses large activity spikes, and the time scale is a decay constant rather than a hard rolling-window cutoff.

### 35. `hawkes_log_trade_rate_2000ms_ETHUSDT_PERP`

Importance: **0.004429 bps** (0.550086% of total).

How active ETH perpetual trading has been, using an exponentially decayed trade-count rate with a 2-second time scale.

**Calculation:** `ln(1 + C_ETH_buy_2000 + C_ETH_sell_2000)`.

**Meaning:** Higher values mean more recent ETH trades from both sides. The states use `ETHUSDT_PERP` completed trade bars, evaluated at PEPE prediction timestamps. The explicit suffix identifies the source market; unsuffixed Hawkes features use 1000PEPE perpetual trades. The feature measures activity, without distinguishing buy from sell pressure. The logarithm compresses large activity spikes, and the time scale is a decay constant rather than a hard rolling-window cutoff.

### 36. `hawkes_log_trade_rate_500ms`

Importance: **0.004392 bps** (0.545555% of total).

How active PEPE trading has been, using an exponentially decayed trade-count rate with a 500 ms time scale.

**Calculation:** `ln(1 + C_buy_500 + C_sell_500)`, using `τ = 500 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It smooths activity over a longer time scale than the 100 ms feature. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 37. `hawkes_log_trade_rate_500ms_SOLUSDT_PERP`

Importance: **0.004334 bps** (0.538311% of total).

How active SOL perpetual trading has been, using an exponentially decayed trade-count rate with a 500 ms time scale.

**Calculation:** `ln(1 + C_SOL_buy_500 + C_SOL_sell_500)`.

**Meaning:** Higher values mean more recent SOL trades from both sides. The states use `SOLUSDT_PERP` completed trade bars, evaluated at PEPE prediction timestamps. The explicit suffix identifies the source market; unsuffixed Hawkes features use 1000PEPE perpetual trades. The feature measures activity, without distinguishing buy from sell pressure. The logarithm compresses large activity spikes, and the time scale is a decay constant rather than a hard rolling-window cutoff.

### 38. `hawkes_log_trade_rate_100ms`

Importance: **0.004164 bps** (0.517211% of total).

How active PEPE trading has been, using an exponentially decayed trade-count rate with a 100 ms time scale.

**Calculation:** `ln(1 + C_buy_100 + C_sell_100)`, using `τ = 100 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It responds sharply to the latest completed trade bars. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 39. `hawkes_log_trade_rate_10000ms`

Importance: **0.004024 bps** (0.499770% of total).

How active PEPE trading has been, using an exponentially decayed trade-count rate with a 10-second time scale.

**Calculation:** `ln(1 + C_buy_10000 + C_sell_10000)`, using `τ = 10000 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It smooths activity over a longer time scale than the 100 ms feature. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

