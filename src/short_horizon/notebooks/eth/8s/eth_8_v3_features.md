# ETH 8 s v3: features from most to least important

30 active features from [eth_8_v3.ipynb](eth_8_v3.ipynb), ordered by its saved validation SHAP table. Commented-out features are not included. Values match the adjacent [research results](eth_8_v3_research.json).

## What the model predicts

Every 500 ms, the model predicts ETH’s price change over the next **8 seconds**, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_8s(t) = ln(mid(t + 8,010 ms) / mid(t + 10 ms))
```

`mid` is the price halfway between the best buy and sell prices. `ln` means natural logarithm. A **basis point (bp)** is 0.01%; return and price-gap features below use bps. The prediction target itself is a decimal log return.

## Terms used below

- **Bid:** an order waiting to buy. **Ask:** an order waiting to sell.
- **Best bid / best ask:** the highest buy price and lowest sell price.
- **Bucket:** a price band near the mid. Bucket 1 is closest; buckets 1–2 cover a wider band. Each bucket stores the value of waiting orders in USDT. Exact band widths can vary by day.
- **Imbalance:** `(buy amount - sell amount) / (buy amount + sell amount)`. Positive means more on the buy side; negative means more on the sell side. A zero total gives zero.
- **VWAP:** average trade price, weighting by traded quantity. A 2 ETH trade has twice the weight of a 1 ETH trade.
- **Buyer-/seller-initiated trade:** an execution classified on the aggressive buy/sell side of the supplied trade summaries, rather than a waiting book order.
- **Spot versus perpetual:** spot is the asset market; a perpetual is a derivative with no expiry. USDT and USDC are quote currencies.
- **Exponential decay:** older observations gradually lose weight. The decay time `τ` is the time after which weight falls to `exp(-1)`, about 37%.

In the formulas, `I` is ETH’s imbalance at the best prices, `D1` is its imbalance in bucket 1, and `m` means the current mid. Unless another market is named, the source is `ETHUSDT_PERP`.

**Importance** means average absolute SHAP contribution to the predicted return, converted to bps. The percentage is its share of the total mean absolute importance. These are not raw feature units or guaranteed forecasting gains. The sign explanations below describe feature values; they do not guarantee that the model’s response is monotonic. Correlated inputs can share attribution.

The saved importance table explains **900 later validation observations**: 300 from each of three chronological folds, with 32 training-only background rows per fold and 16 paired forward/reverse random feature orders. SHAP contributions were checked to reconstruct each model prediction. These development folds also informed feature selection and parameter tuning.

## Feature explanations

### 1. `imbalance`

Importance: **0.067172 bps** (11.349009% of total).

Whether more ETH is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 ETH waiting at the best buy price and 2 ETH at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 2. `microprice_offset_bps`

Importance: **0.063962 bps** (10.806717% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More ETH waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider bid–ask spread makes the effect larger. This is a relative price difference, rather than the log-return formula used for the return and VWAP features.

### 3. `depth_imbalance_1`

Importance: **0.040035 bps** (6.764151% of total).

Whether there is more money waiting to buy or sell in the closest price band.

**Calculation:** `B1 = bid_v01`

`A1 = ask_v01`

`D1 = (B1 - A1) / (B1 + A1)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. This measures the closest price band, rather than just the best quote.

### 4. `venue_imbalance_ETHUSDC_SPOT`

Importance: **0.033892 bps** (5.726244% of total).

Whether more ETH is waiting to buy or sell at the best prices in the ETH/USDC spot market.

**Calculation:** `(ETHUSDC_SPOT_bid_qty - ETHUSDC_SPOT_ask_qty) / (ETHUSDC_SPOT_bid_qty + ETHUSDC_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the ETH prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from ETH’s perpetual imbalance.

### 5. `deviation_5s__microprice_offset_bps`

Importance: **0.026628 bps** (4.498957% of total).

How the current microprice offset differs from its average over the last 5 seconds.

**Calculation:** `microprice_offset_bps_now - mean(microprice_offset_bps over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the size-weighted price offset is more positive, or less negative, than its recent average. Units are bps. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 6. `depth_imbalance_2`

Importance: **0.024640 bps** (4.163073% of total).

Whether there is more money waiting to buy or sell across the 2 closest price bands.

**Calculation:** `B2 = sum(bid_v01 … bid_v02)`

`A2 = sum(ask_v01 … ask_v02)`

`D2 = (B2 - A2) / (B2 + A2)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_1`. The bands are added together before calculating the ratio.

### 7. `depth_change_500ms`

Importance: **0.023874 bps** (4.033547% of total).

How the balance of nearby ETH buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the nearby order-value balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. This compares two exact timestamps, rather than subtracting an average.

### 8. `imbalance_residual`

Importance: **0.023836 bps** (4.027151% of total).

How far the current ETH imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`. The smoother uses `q = 0.01`, `r = 1`, and initial variance `P = 1`. Start each day with `smoothed = I` and `P = 1`. For each following observation:

```text
P = previous_P + 0.01 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
imbalance_residual = I - smoothed
```

**Meaning:** Positive means the current order balance is more tilted toward buying than its smoothed value; negative means more tilted toward selling. A longer gap gives the next observation more weight. The filter restarts each day. `imbalance_kalman` is calculated internally but is not a separate active input.

### 9. `depth_ring_2_4`

Importance: **0.022323 bps** (3.771555% of total).

Whether there is more money waiting to buy or sell in price bands 2 through 4.

**Calculation:** `B = bid_v02 + bid_v03 + bid_v04`

`A = ask_v02 + ask_v03 + ask_v04`

`feature = (B - A) / (B + A)`.

**Meaning:** Looks just outside the closest price band: bucket 1 is excluded. Positive means more buy orders by USDT value; negative means more sell orders. It separates this outer area from the closest-band imbalance.

### 10. `imbalance_1000PEPEUSDT_PERP`

Importance: **0.021851 bps** (3.691906% of total).

Whether more 1000PEPE contracts is waiting to buy or sell at its best prices.

**Calculation:** `(1000PEPEUSDT_PERP_bid_qty - 1000PEPEUSDT_PERP_ask_qty) / (1000PEPEUSDT_PERP_bid_qty + 1000PEPEUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `1000PEPEUSDT_PERP` book at exactly the ETH prediction timestamp. It gives the ETH model information about another perpetual market’s order balance.

### 11. `spot_basis_bps_ETHFDUSD_SPOT`

Importance: **0.021333 bps** (3.604338% of total).

How the ETH/FDUSD spot price compares with the ETH/USDT perpetual price after converting FDUSD to USDT.

**Calculation:** `10,000 × ln((ETHFDUSD_spot_mid × FDUSDUSDT_mid) / ETH_perpetual_mid)`.

**Meaning:** Positive means the converted ETH spot price is above the ETH perpetual price; negative means below. A value near `+1 bp` means spot is about `0.01%` higher. Uses ETH prices on both sides of the comparison. The conversion uses an allowed FDUSD/USDT quote from at or before the prediction time. Unavailable or invalid conversion inputs give zero.

### 12. `imbalance_BTCUSDT_PERP`

Importance: **0.019555 bps** (3.303935% of total).

Whether more BTC is waiting to buy or sell at its best prices.

**Calculation:** `(BTCUSDT_PERP_bid_qty - BTCUSDT_PERP_ask_qty) / (BTCUSDT_PERP_bid_qty + BTCUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `BTCUSDT_PERP` book at exactly the ETH prediction timestamp. It gives the ETH model information about another perpetual market’s order balance.

### 13. `trade_flow_100ms`

Importance: **0.015579 bps** (2.632173% of total).

Whether more ETH was traded by aggressive buyers or aggressive sellers over the last 100 ms.

**Calculation:** `B = buy_qty over (t - 100 ms, t]`

`S = sell_qty over (t - 100 ms, t]`

`feature = (B - S) / (B + S)`.

**Meaning:** Positive means more buyer-initiated traded quantity; negative means more seller-initiated quantity. For 3 ETH bought aggressively and 1 ETH sold aggressively, the value is `0.5`. Measures executed trades, unlike book imbalance, which measures waiting orders. No traded quantity gives zero.

### 14. `deviation_5s__depth_imbalance_1`

Importance: **0.015490 bps** (2.617105% of total).

How the current ETH order-value imbalance in the closest price band differs from its average over the last 5 seconds.

**Calculation:** `depth_imbalance_1_now - mean(depth_imbalance_1 over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 15. `depth_imbalance_3`

Importance: **0.015181 bps** (2.564822% of total).

Whether there is more money waiting to buy or sell across the 3 closest price bands.

**Calculation:** `B3 = sum(bid_v01 … bid_v03)`

`A3 = sum(ask_v01 … ask_v03)`

`D3 = (B3 - A3) / (B3 + A3)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_2`. The bands are added together before calculating the ratio.

### 16. `spot_basis_bps_ETHUSDC_SPOT`

Importance: **0.015164 bps** (2.562071% of total).

How the ETH/USDC spot price compares with the ETH/USDT perpetual price after converting USDC to USDT.

**Calculation:** `10,000 × ln((ETHUSDC_spot_mid × USDCUSDT_mid) / ETH_perpetual_mid)`.

**Meaning:** Positive means the converted ETH spot price is above the ETH perpetual price; negative means below. A value near `+1 bp` means spot is about `0.01%` higher. Uses ETH prices on both sides of the comparison. The conversion uses an allowed USDC/USDT quote from at or before the prediction time.

### 17. `sampled_ofi_1s`

Importance: **0.015015 bps** (2.536777% of total).

The net change in buying versus selling pressure visible in sampled ETH best quotes over the last second.

**Calculation:** For consecutive quote observations `j-1` and `j`, let `b` and `a` be best bid/ask prices, and `qb` and `qa` their waiting ETH quantities. `[condition]` equals 1 when true and 0 otherwise:

```text
e(j) = [b(j) >= b(j-1)] × qb(j)
     - [b(j) <= b(j-1)] × qb(j-1)
     - [a(j) <= a(j-1)] × qa(j)
     + [a(j) >= a(j-1)] × qa(j-1)

feature = sum(e(j) over (t - 1 second, t])
          / mean(qb(j) + qa(j) over valid quotes in that window)
```

**Meaning:** At unchanged prices, added bid quantity contributes positively, while added ask quantity contributes negatively. Price improvements and retreats also change the contribution according to the formula. Positive means net bid-side pressure; negative means net ask-side pressure. Book snapshots, previous history and best-bid/ask updates supply the quote sequence. This is sampled quote order flow, not executed trade flow or a complete reconstruction of order submissions and cancellations. The denominator is an observation average, not a time-weighted average. Invalid quote pairs contribute zero flow; a zero or unavailable denominator gives zero.

### 18. `imbalance_SOLUSDT_PERP`

Importance: **0.014098 bps** (2.382002% of total).

Whether more SOL is waiting to buy or sell at its best prices.

**Calculation:** `(SOLUSDT_PERP_bid_qty - SOLUSDT_PERP_ask_qty) / (SOLUSDT_PERP_bid_qty + SOLUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `SOLUSDT_PERP` book at exactly the ETH prediction timestamp. It gives the ETH model information about another perpetual market’s order balance.

### 19. `vwap_gap_100ms_bps`

Importance: **0.012571 bps** (2.123968% of total).

How the average ETH trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded ETH quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 20. `venue_imbalance_SOLUSDC_SPOT`

Importance: **0.012388 bps** (2.093011% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDC spot market.

**Calculation:** `(SOLUSDC_SPOT_bid_qty - SOLUSDC_SPOT_ask_qty) / (SOLUSDC_SPOT_bid_qty + SOLUSDC_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the ETH prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from the SOL perpetual imbalance.

### 21. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.011886 bps** (2.008157% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOLUSDT_SPOT_bid_qty - SOLUSDT_SPOT_ask_qty) / (SOLUSDT_SPOT_bid_qty + SOLUSDT_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the ETH prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from the SOL perpetual imbalance.

### 22. `depth_divergence_1_11`

Importance: **0.011287 bps** (1.907045% of total).

How the balance of orders nearest the ETH mid differs from the balance across all 11 price bands.

**Calculation:** `D1 = (bid_v01 - ask_v01) / (bid_v01 + ask_v01)`

`B11 = sum(bid_v01 … bid_v11)`

`A11 = sum(ask_v01 … ask_v11)`

`D11 = (B11 - A11) / (B11 + A11)`

`feature = D1 - D11`.

**Meaning:** Positive means the closest band is more tilted toward buying than the wider book; negative means it is more tilted toward selling. For `D1 = 0.6` and `D11 = 0.2`, the value is `0.4`. The wide-book imbalance includes bucket 1; this compares two nested areas, rather than two disjoint rings. `depth_imbalance_11` is calculated internally but is not a separate active input.

### 23. `imbalance_change_500ms_BTCUSDT_PERP`

Importance: **0.010008 bps** (1.690911% of total).

How BTC’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `BTC_imbalance_now - BTC_imbalance_500ms_ago`.

**Meaning:** Positive means BTC’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available.

### 24. `hawkes_log_trade_rate_10000ms`

Importance: **0.009596 bps** (1.621245% of total).

How active ETH trading has been, using an exponentially decayed trade-count rate with a 10 seconds time scale.

**Calculation:** `ln(1 + C_buy_10000 + C_sell_10000)`, using `τ = 10000 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It smooths activity over a longer time scale than the 100 ms feature. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 25. `deviation_5s__imbalance`

Importance: **0.009403 bps** (1.588767% of total).

How the current ETH imbalance at the best prices differs from its average over the last 5 seconds.

**Calculation:** `imbalance_now - mean(imbalance over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the current order balance is more tilted toward buying than its recent average; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 26. `imbalance_change_500ms_SOLUSDT_PERP`

Importance: **0.009322 bps** (1.574958% of total).

How SOL’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `SOL_imbalance_now - SOL_imbalance_500ms_ago`.

**Meaning:** Positive means SOL’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available.

### 27. `hawkes_log_trade_rate_2000ms`

Importance: **0.007437 bps** (1.256449% of total).

How active ETH trading has been, using an exponentially decayed trade-count rate with a 2 seconds time scale.

**Calculation:** `ln(1 + C_buy_2000 + C_sell_2000)`, using `τ = 2000 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It smooths activity over a longer time scale than the 100 ms feature. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 28. `hawkes_log_volume_rate_100ms`

Importance: **0.006372 bps** (1.076634% of total).

How much ETH has recently traded, using an exponentially decayed quantity rate with a very fast 100 ms time scale.

**Calculation:** `ln(1 + V_buy_100 + V_sell_100)`, using the decayed volume-rate states defined below.

**Meaning:** Higher values mean more recent traded ETH quantity from both sides. A large trade has more weight than a small trade, unlike the trade-count rate. The underlying states have ETH-per-second units; the feature applies `ln(1 + rate)` to their numeric total. It measures activity, not buy/sell direction. Older quantity loses about 63% of its weight after 100 ms.

### 29. `hawkes_log_trade_rate_100ms`

Importance: **0.006246 bps** (1.055221% of total).

How active ETH trading has been, using an exponentially decayed trade-count rate with a 100 ms time scale.

**Calculation:** `ln(1 + C_buy_100 + C_sell_100)`, using `τ = 100 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It responds sharply to the latest completed trade bars. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 30. `hawkes_direction_change_500_10000ms`

Importance: **0.005730 bps** (0.968102% of total).

How the recent buy/sell trade-count balance differs between fast and slow ETH activity states.

**Calculation:**

```text
J_500   = (C_buy_500 - C_sell_500) / (C_buy_500 + C_sell_500)
J_10000 = (C_buy_10000 - C_sell_10000) / (C_buy_10000 + C_sell_10000)
feature = J_500 - J_10000
```

**Meaning:** Positive means the fast trade-count balance is more tilted toward buying than the slower balance; negative means it is more tilted toward selling. For a fast imbalance of `0.5` and slow imbalance of `0.2`, the value is `0.3`. This is a difference between two decay scales at the current timestamp, rather than a change from a fixed past timestamp. Each zero-total imbalance gives zero; the difference can range from `-2` to `2`.

## How the Hawkes features are calculated

Five Hawkes-style features are active: log trade-count rates at 100 ms, 2 seconds and 10 seconds; log volume rate at 100 ms; and trade-count direction change between 500 ms and 10 seconds. **All five use ETH perpetual trades.** An unsuffixed feature does not use BTC trades merely because some shared helper group names contain `btc`.

The data supplies completed 100 ms trade summaries. For each bar ending at time `s`, let `buy_n(s)` and `sell_n(s)` be trade counts. At prediction time `t`, for ETH perpetual trades:

```text
C_buy_τ(t)  = sum[buy_n(s)  × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
C_sell_τ(t) = sum[sell_n(s) × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
```

Only bars with `s <= t` enter the sum. These states have trade-count-per-second units. Volume states `V_buy_τ` and `V_sell_τ` replace counts with traded ETH quantities; their units are ETH per second. The same normalization appears on both sides, so it cancels in imbalance ratios. The direction-change feature subtracts the fast and slow count imbalances; its inputs are normalized buy/sell ratios, not differences in raw counts.

The implementation starts from the previous day’s last 120 seconds of available trade bars, then carries the exponential state through the current day. It includes no future bars. Missing bars contribute no new activity and the state decays; a missing current-day trade file is treated as unavailable data and outputs zero. Invalid trade bars make affected features unavailable for the configured 120-second validity window, also producing zero.

These are fixed exponential-kernel states inspired by Hawkes models, rather than fitted point-process intensities. A 10-second decay constant does not mean that trades older than 10 seconds are dropped abruptly. Zero from unavailable inputs is a fallback, not evidence that trading activity was absent.
