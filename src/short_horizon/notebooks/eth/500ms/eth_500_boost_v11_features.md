# ETH 500 ms v11: features from most to least important

37 active features from [eth_500_boost_v11.ipynb](eth_500_boost_v11.ipynb), ordered by its saved validation SHAP table. Commented-out features are not included. Values match the adjacent [research results](eth_500_boost_v11_research.json).

## What the model predicts

Every 500 ms, the model predicts ETH’s price change over the next **500 milliseconds**, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_500ms(t) = ln(mid(t + 510 ms) / mid(t + 10 ms))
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

## Feature explanations

### 1. `imbalance`

Importance: **0.040948 bps** (15.910669% of total).

Whether more ETH is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 ETH waiting at the best buy price and 2 ETH at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 2. `microprice_offset_bps`

Importance: **0.034127 bps** (13.260206% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More ETH waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider bid–ask spread makes the effect larger. This is a relative price difference, rather than the log-return formula used for the return and VWAP features.

### 3. `depth_imbalance_1`

Importance: **0.013387 bps** (5.201501% of total).

Whether there is more money waiting to buy or sell in the closest price band.

**Calculation:** `B1 = bid_v01`

`A1 = ask_v01`

`D1 = (B1 - A1) / (B1 + A1)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. This measures the closest price band, rather than just the best quote.

### 4. `vwap_gap_100ms_bps`

Importance: **0.011073 bps** (4.302387% of total).

How the average ETH trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded ETH quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 5. `imbalance_residual`

Importance: **0.010484 bps** (4.073659% of total).

How far the current ETH imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`. The smoother uses `q = 0.3`, `r = 1`, and initial variance `P = 1`. Start each day with `smoothed = I` and `P = 1`. For each following observation:

```text
P = previous_P + 0.3 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
imbalance_residual = I - smoothed
```

**Meaning:** Positive means the current order balance is more tilted toward buying than its smoothed value; negative means more tilted toward selling. A longer gap gives the next observation more weight. The filter restarts each day. `imbalance_kalman` is calculated internally but is not a separate active input.

### 6. `trade_flow_100ms`

Importance: **0.008868 bps** (3.445621% of total).

Whether more ETH was traded by aggressive buyers or aggressive sellers over the last 100 ms.

**Calculation:** `B = buy_qty over (t - 100 ms, t]`

`S = sell_qty over (t - 100 ms, t]`

`feature = (B - S) / (B + S)`.

**Meaning:** Positive means more buyer-initiated traded quantity; negative means more seller-initiated quantity. For 3 ETH bought aggressively and 1 ETH sold aggressively, the value is `0.5`. Measures executed trades, unlike book imbalance, which measures waiting orders. No traded quantity gives zero.

### 7. `trade_vwap_gap_500ms_bps`

Importance: **0.007220 bps** (2.805537% of total).

How the average ETH trade price over the last 500 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_500_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded ETH quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 8. `deviation_5s__imbalance`

Importance: **0.006939 bps** (2.696303% of total).

How the current ETH imbalance at the best prices differs from its average over the last 5 seconds.

**Calculation:** `imbalance_now - mean(imbalance over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the current order balance is more tilted toward buying than its recent average; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 9. `imbalance_BTCUSDT_PERP`

Importance: **0.006769 bps** (2.630264% of total).

Whether more BTC is waiting to buy or sell at its best prices.

**Calculation:** `(BTCUSDT_PERP_bid_qty - BTCUSDT_PERP_ask_qty) / (BTCUSDT_PERP_bid_qty + BTCUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `BTCUSDT_PERP` book at exactly the ETH prediction timestamp. It gives the ETH model information about another perpetual market’s order balance.

### 10. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.006687 bps** (2.598434% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOLUSDT_SPOT_bid_qty - SOLUSDT_SPOT_ask_qty) / (SOLUSDT_SPOT_bid_qty + SOLUSDT_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the ETH prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from the SOL perpetual imbalance.

### 11. `imbalance_change_500ms_BTCUSDT_PERP`

Importance: **0.006358 bps** (2.470372% of total).

How BTC’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `BTC_imbalance_now - BTC_imbalance_500ms_ago`.

**Meaning:** Positive means BTC’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available.

### 12. `imbalance_1000PEPEUSDT_PERP`

Importance: **0.006229 bps** (2.420229% of total).

Whether more 1000PEPE contracts is waiting to buy or sell at its best prices.

**Calculation:** `(1000PEPEUSDT_PERP_bid_qty - 1000PEPEUSDT_PERP_ask_qty) / (1000PEPEUSDT_PERP_bid_qty + 1000PEPEUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `1000PEPEUSDT_PERP` book at exactly the ETH prediction timestamp. It gives the ETH model information about another perpetual market’s order balance.

### 13. `depth_imbalance_2`

Importance: **0.005912 bps** (2.297027% of total).

Whether there is more money waiting to buy or sell across the 2 closest price bands.

**Calculation:** `B2 = sum(bid_v01 … bid_v02)`

`A2 = sum(ask_v01 … ask_v02)`

`D2 = (B2 - A2) / (B2 + A2)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_1`. The bands are added together before calculating the ratio.

### 14. `venue_imbalance_ETHUSDC_SPOT`

Importance: **0.005797 bps** (2.252414% of total).

Whether more ETH is waiting to buy or sell at the best prices in the ETH/USDC spot market.

**Calculation:** `(ETHUSDC_SPOT_bid_qty - ETHUSDC_SPOT_ask_qty) / (ETHUSDC_SPOT_bid_qty + ETHUSDC_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the ETH prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from ETH’s perpetual imbalance.

### 15. `deviation_5s__depth_imbalance_1`

Importance: **0.005769 bps** (2.241638% of total).

How the current ETH order-value imbalance in the closest price band differs from its average over the last 5 seconds.

**Calculation:** `depth_imbalance_1_now - mean(depth_imbalance_1 over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 16. `depth_ring_2_4`

Importance: **0.005392 bps** (2.095080% of total).

Whether there is more money waiting to buy or sell in price bands 2 through 4.

**Calculation:** `B = bid_v02 + bid_v03 + bid_v04`

`A = ask_v02 + ask_v03 + ask_v04`

`feature = (B - A) / (B + A)`.

**Meaning:** Looks just outside the closest price band: bucket 1 is excluded. Positive means more buy orders by USDT value; negative means more sell orders. It separates this outer area from the closest-band imbalance.

### 17. `depth_change_500ms`

Importance: **0.005348 bps** (2.078115% of total).

How the balance of nearby ETH buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the nearby order-value balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. This compares two exact timestamps, rather than subtracting an average.

### 18. `hawkes_count_imbalance_100ms`

Importance: **0.005298 bps** (2.058432% of total).

Whether recent ETH trades are more tilted toward buying or selling by trade count, with very fast exponential decay.

**Calculation:** `(C_buy_100 - C_sell_100) / (C_buy_100 + C_sell_100)`, using the decayed count states defined below.

**Meaning:** Positive means more recent buyer-initiated trades by count; negative means more seller-initiated trades. A trade counts equally regardless of its quantity, but loses weight exponentially as it gets older. With `τ = 100 ms`, its weight falls to about 37% after 100 ms. No activity gives zero.

### 19. `hawkes_log_trade_rate_100ms`

Importance: **0.005042 bps** (1.958921% of total).

How active ETH trading has been, using an exponentially decayed trade-count rate with a 100 ms time scale.

**Calculation:** `ln(1 + C_buy_100 + C_sell_100)`, using `τ = 100 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It responds sharply to the latest completed trade bars. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 20. `imbalance_SOLUSDT_PERP`

Importance: **0.004954 bps** (1.924969% of total).

Whether more SOL is waiting to buy or sell at its best prices.

**Calculation:** `(SOLUSDT_PERP_bid_qty - SOLUSDT_PERP_ask_qty) / (SOLUSDT_PERP_bid_qty + SOLUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `SOLUSDT_PERP` book at exactly the ETH prediction timestamp. It gives the ETH model information about another perpetual market’s order balance.

### 21. `mid_change_rate_60s`

Importance: **0.004491 bps** (1.745112% of total).

How often ETH’s mid price changed between consecutive 500 ms observations over the last minute.

**Calculation:** `number of valid 500 ms price pairs with different mids / number of valid 500 ms price pairs` in `(t - 60 seconds, t]`. Requires at least 100 valid pairs.

**Meaning:** A value of `0.7` means the mid changed in 70% of eligible pairs. It measures price activity, without measuring the direction or size of the changes. Pairs spanning missing grid observations are excluded.

### 22. `depth_x_vol_ratio`

Importance: **0.004006 bps** (1.556693% of total).

The nearby ETH order-value imbalance, scaled by whether recent volatility is high or low relative to the last minute.

**Calculation:** `D1 × (sample_std(r over the last 5 seconds) / sample_std(r over the last 60 seconds))`, where `r(t) = 10,000 × ln(mid(t) / mid(t - 500 ms))`.

**Meaning:** The sign follows nearby order imbalance. Its magnitude is larger when 5-second volatility exceeds 60-second volatility. Requires at least 5 finite returns for the short estimate and 30 for the long estimate. A zero denominator gives zero. This interaction’s 60-second estimate uses a different minimum count from `volatility_60s_bps`.

### 23. `vwap_gap_2s_bps`

Importance: **0.003986 bps** (1.548764% of total).

How the average ETH trade price over the last 2 seconds compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_2_seconds / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded ETH quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 24. `imbalance_change_500ms_SOLUSDT_PERP`

Importance: **0.003957 bps** (1.537394% of total).

How SOL’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `SOL_imbalance_now - SOL_imbalance_500ms_ago`.

**Meaning:** Positive means SOL’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available.

### 25. `hawkes_log_trade_rate_10000ms`

Importance: **0.003867 bps** (1.502476% of total).

How active ETH trading has been, using an exponentially decayed trade-count rate with a 10 seconds time scale.

**Calculation:** `ln(1 + C_buy_10000 + C_sell_10000)`, using `τ = 10000 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It smooths activity over a longer time scale than the 100 ms feature. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 26. `hawkes_volume_imbalance_100ms`

Importance: **0.003730 bps** (1.449229% of total).

Whether recent ETH trading is more tilted toward buying or selling by traded quantity, with very fast exponential decay.

**Calculation:** `(V_buy_100 - V_sell_100) / (V_buy_100 + V_sell_100)`, using decayed ETH quantities instead of trade counts.

**Meaning:** Positive means more recent buyer-initiated ETH quantity; negative means more seller-initiated quantity. Large trades matter more than small trades. With `τ = 100 ms`, quantity loses about 63% of its weight after 100 ms. No activity gives zero.

### 27. `volatility_60s_bps`

Importance: **0.003637 bps** (1.413061% of total).

How variable ETH’s 500 ms price changes have been during the last minute.

**Calculation:** `sample_std(10,000 × ln(mid(t) / mid(t - 500 ms)))` over `(t - 60 seconds, t]`, with sample standard deviation (`ddof = 1`) and at least 100 finite returns.

**Meaning:** Higher values mean larger typical short price changes, without specifying their direction. This is the standard deviation of individual 500 ms returns, rather than the total return or a square-root-scaled volatility for an entire minute. Returns across missing grid observations are excluded.

### 28. `spot_basis_bps_ETHUSDC_SPOT`

Importance: **0.003416 bps** (1.327350% of total).

How the ETH/USDC spot price compares with the ETH/USDT perpetual price after converting USDC to USDT.

**Calculation:** `10,000 × ln((ETHUSDC_spot_mid × USDCUSDT_mid) / ETH_perpetual_mid)`.

**Meaning:** Positive means the converted ETH spot price is above the ETH perpetual price; negative means below. A value near `+1 bp` means spot is about `0.01%` higher. Uses ETH prices on both sides of the comparison. The conversion uses an allowed USDC/USDT quote from at or before the prediction time.

### 29. `return_500ms_bps`

Importance: **0.003399 bps** (1.320754% of total).

How ETH’s quoted mid price changed over the last 500 ms.

**Calculation:** `10,000 × ln(mid_quote_at_or_before_t / mid_quote_at_or_before_(t - 500 ms))`.

**Meaning:** Positive means the price rose; negative means it fell. Quotes combine book snapshots and best-bid/ask updates, carrying past observations forward only. This differs from research volatility returns, which require exact 500 ms book observations. Unavailable or invalid price inputs give zero.

### 30. `realized_vol_30s_bps`

Importance: **0.003078 bps** (1.195790% of total).

How variable ETH’s 500 ms book-mid returns have been during the last 30 seconds.

**Calculation:** `sample_std(r over (t - 30 seconds, t])`, with `r(t) = 10,000 × ln(mid(t) / mid(t - 500 ms))`, `ddof = 1`, and at least 20 finite returns.

**Meaning:** Higher values mean more variable recent short returns, without specifying direction. Despite its name, the implementation uses sample standard deviation, rather than the square root of the sum of squared returns. Missing exact past book prices do not form returns; an unavailable final feature becomes zero.

### 31. `deviation_5s__trade_vwap_gap_500ms_bps`

Importance: **0.002865 bps** (1.113017% of total).

How the current 500 ms trade VWAP gap differs from its average over the last 5 seconds.

**Calculation:** `trade_vwap_gap_500ms_bps_now - mean(trade_vwap_gap_500ms_bps over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means recent execution prices are further above the current mid, or less far below it, than usual over these 5 seconds. Units are bps. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 32. `hawkes_log_trade_rate_2000ms`

Importance: **0.002811 bps** (1.092205% of total).

How active ETH trading has been, using an exponentially decayed trade-count rate with a 2 seconds time scale.

**Calculation:** `ln(1 + C_buy_2000 + C_sell_2000)`, using `τ = 2000 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It smooths activity over a longer time scale than the 100 ms feature. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 33. `deviation_5s__microprice_offset_bps`

Importance: **0.002706 bps** (1.051346% of total).

How the current microprice offset differs from its average over the last 5 seconds.

**Calculation:** `microprice_offset_bps_now - mean(microprice_offset_bps over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the size-weighted price offset is more positive, or less negative, than its recent average. Units are bps. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 34. `venue_imbalance_SOLUSDC_SPOT`

Importance: **0.002555 bps** (0.992945% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDC spot market.

**Calculation:** `(SOLUSDC_SPOT_bid_qty - SOLUSDC_SPOT_ask_qty) / (SOLUSDC_SPOT_bid_qty + SOLUSDC_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the ETH prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from the SOL perpetual imbalance.

### 35. `depth_imbalance_3`

Importance: **0.002554 bps** (0.992441% of total).

Whether there is more money waiting to buy or sell across the 3 closest price bands.

**Calculation:** `B3 = sum(bid_v01 … bid_v03)`

`A3 = sum(ask_v01 … ask_v03)`

`D3 = (B3 - A3) / (B3 + A3)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_2`. The bands are added together before calculating the ratio.

### 36. `hawkes_log_trade_rate_500ms`

Importance: **0.002268 bps** (0.881211% of total).

How active ETH trading has been, using an exponentially decayed trade-count rate with a 500 ms time scale.

**Calculation:** `ln(1 + C_buy_500 + C_sell_500)`, using `τ = 500 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It smooths activity over a longer time scale than the 100 ms feature. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 37. `depth_imbalance_4`

Importance: **0.001437 bps** (0.558433% of total).

Whether there is more money waiting to buy or sell across the 4 closest price bands.

**Calculation:** `B4 = sum(bid_v01 … bid_v04)`

`A4 = sum(ask_v01 … ask_v04)`

`D4 = (B4 - A4) / (B4 + A4)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_3`. The bands are added together before calculating the ratio.

## How the Hawkes features are calculated

Six Hawkes-style features are active: count imbalance and volume imbalance at 100 ms, plus log trade-count rates at 100 ms, 500 ms, 2 seconds and 10 seconds. All six use **ETH perpetual trades**. An unsuffixed feature does not use BTC trades merely because some shared helper group names contain `btc`.

The data supplies completed 100 ms trade summaries. For each bar ending at time `s`, let `buy_n(s)` and `sell_n(s)` be trade counts. At prediction time `t`:

```text
C_buy_τ(t)  = sum[buy_n(s)  × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
C_sell_τ(t) = sum[sell_n(s) × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
```

Only bars with `s <= t` enter the sum. These states have trade-count-per-second units. Volume states `V_buy_τ` and `V_sell_τ` replace counts with traded ETH quantities; their units are ETH per second. The same normalization appears on both sides, so it cancels in imbalance ratios.

The implementation starts from the previous day’s last 120 seconds of available trade bars, then carries the exponential state through the current day. It includes no future bars. Missing bars contribute no new activity and the state decays; a missing current-day trade file is treated as unavailable data and outputs zero. Invalid trade bars make affected features unavailable for the configured 120-second validity window, also producing zero.

These are fixed exponential-kernel states inspired by Hawkes models, rather than fitted point-process intensities. A 10-second decay constant does not mean that trades older than 10 seconds are dropped abruptly.
