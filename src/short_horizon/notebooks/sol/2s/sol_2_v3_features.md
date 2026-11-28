# SOL 2 s v3: features from most to least important

34 active features from [sol_2_v3.ipynb](sol_2_v3.ipynb), ordered by its saved validation SHAP table. Commented-out features are not included. Values match the adjacent [research results](sol_2_v3_research.json).

## What the model predicts

Every 500 ms, the model predicts SOL’s price change over the next **2 seconds**, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_2s(t) = ln(mid(t + 2010 ms) / mid(t + 10 ms))
```

`mid` is the price halfway between the best buy and sell prices. `ln` means natural logarithm. A **basis point (bp)** is 0.01%; return and price-gap features below use bps. The prediction target itself is a decimal log return.

## Terms used below

- **Bid:** an order waiting to buy. **Ask:** an order waiting to sell.
- **Best bid / best ask:** the highest buy price and lowest sell price.
- **Bucket:** a price band near the mid. Bucket 1 is closest; buckets 1–2 cover a wider band. Each bucket stores the value of waiting orders in USDT. Exact band widths can vary by day.
- **Imbalance:** `(buy amount - sell amount) / (buy amount + sell amount)`. Positive means more on the buy side; negative means more on the sell side. A zero total gives zero.
- **VWAP:** average trade price, weighting by traded quantity. A 2 SOL trade has twice the weight of a 1 SOL trade.
- **Buyer-/seller-initiated trade:** an execution classified on the aggressive buy/sell side of the supplied trade summaries, rather than a waiting book order.
- **Spot versus perpetual:** spot is the asset market; a perpetual is a derivative with no expiry. USDT and USDC are quote currencies.
- **Exponential decay:** older observations gradually lose weight. The decay time `τ` is the time after which weight falls to `exp(-1)`, about 37%.

In the formulas, `I` is SOL’s imbalance at the best prices, `D1` is its imbalance in bucket 1, and `m` means the current mid. Unless another market is named, the source is `SOLUSDT_PERP`.

**Importance** means average absolute SHAP contribution to the predicted return, converted to bps. The percentage is its share of the total mean absolute importance. These are not raw feature units or guaranteed forecasting gains. The sign explanations below describe feature values; they do not guarantee that the model’s response is monotonic. Correlated inputs can share attribution.

The saved importance table explains **900 later validation observations**: 300 from each of three chronological folds, with 32 training-only background rows per fold and 16 paired forward/reverse random feature orders. SHAP contributions were checked to reconstruct each model prediction. These development folds also informed feature selection and parameter tuning.

## Feature explanations

### 1. `microprice_offset_bps`

Importance: **0.136146 bps** (16.620614% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More SOL waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider bid–ask spread makes the effect larger. This is a relative price difference, rather than the log-return formula used for the return and VWAP features.

### 2. `imbalance`

Importance: **0.118765 bps** (14.498770% of total).

Whether more SOL is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 SOL waiting at the best buy price and 2 SOL at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 3. `deviation_5s__microprice_offset_bps`

Importance: **0.066313 bps** (8.095396% of total).

How the current microprice offset differs from its average over the last 5 seconds.

**Calculation:** `microprice_offset_bps_now - mean(microprice_offset_bps over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the size-weighted price offset is more positive, or less negative, than its recent average. Units are bps. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 4. `deviation_5s__depth_imbalance_1`

Importance: **0.060703 bps** (7.410587% of total).

How the current SOL order-value imbalance in the closest price band differs from its average over the last 5 seconds.

**Calculation:** `depth_imbalance_1_now - mean(depth_imbalance_1 over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 5. `imbalance_residual`

Importance: **0.058431 bps** (7.133254% of total).

How far the current SOL imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`. The smoother uses `q = 0.1`, `r = 1`, and initial variance `P = 1`. Start each day with `smoothed = I` and `P = 1`. For each following observation:

```text
P = previous_P + 0.1 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
imbalance_residual = I - smoothed
```

**Meaning:** Positive means the current order balance is more tilted toward buying than its smoothed value; negative means more tilted toward selling. A longer gap gives the next observation more weight. The filter restarts each day. `imbalance_kalman` is calculated internally but is not a separate active input.

### 6. `deviation_5s__imbalance`

Importance: **0.057866 bps** (7.064277% of total).

How the current SOL imbalance at the best prices differs from its average over the last 5 seconds.

**Calculation:** `imbalance_now - mean(imbalance over (t - 5 seconds, t])`. The average includes the current observation and requires at least 5 finite observations.

**Meaning:** Positive means the current order balance is more tilted toward buying than its recent average; negative means more tilted toward selling. This is a difference from a recent average, rather than a change from exactly 5 seconds ago.

### 7. `depth_imbalance_1`

Importance: **0.034450 bps** (4.205667% of total).

Whether there is more money waiting to buy or sell in the closest price band.

**Calculation:** `B1 = bid_v01`

`A1 = ask_v01`

`D1 = (B1 - A1) / (B1 + A1)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. This measures the closest price band, rather than just the best quote.

### 8. `imbalance_ETHUSDT_PERP`

Importance: **0.027639 bps** (3.374154% of total).

Whether more ETH is waiting to buy or sell at its best prices.

**Calculation:** `(ETHUSDT_PERP_bid_qty - ETHUSDT_PERP_ask_qty) / (ETHUSDT_PERP_bid_qty + ETHUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `ETHUSDT_PERP` book at exactly the SOL prediction timestamp. It gives the SOL model information about another perpetual market’s order balance. Quantities are compared within that market, rather than adding BTC, ETH and SOL quantities together.

### 9. `imbalance_1000PEPEUSDT_PERP`

Importance: **0.024555 bps** (2.997632% of total).

Whether more 1000PEPE is waiting to buy or sell at its best prices.

**Calculation:** `(1000PEPEUSDT_PERP_bid_qty - 1000PEPEUSDT_PERP_ask_qty) / (1000PEPEUSDT_PERP_bid_qty + 1000PEPEUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `1000PEPEUSDT_PERP` book at exactly the SOL prediction timestamp. It gives the SOL model information about another perpetual market’s order balance. Quantities are compared within that market, rather than adding BTC, ETH and SOL quantities together.

### 10. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.019983 bps** (2.439561% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOLUSDT_SPOT_bid_qty - SOLUSDT_SPOT_ask_qty) / (SOLUSDT_SPOT_bid_qty + SOLUSDT_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the SOL prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from SOL perpetual imbalance.

### 11. `imbalance_change_500ms_ETHUSDT_PERP`

Importance: **0.019085 bps** (2.329903% of total).

How ETH’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `ETH_imbalance_now - ETH_imbalance_500ms_ago`.

**Meaning:** Positive means ETH’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available. This is a cross-market input for the SOL model.

### 12. `venue_imbalance_SOLUSDC_SPOT`

Importance: **0.016475 bps** (2.011318% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDC spot market.

**Calculation:** `(SOLUSDC_SPOT_bid_qty - SOLUSDC_SPOT_ask_qty) / (SOLUSDC_SPOT_bid_qty + SOLUSDC_SPOT_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the SOL prediction time. The ratio compares quantities within one market and does not require a stablecoin conversion. This is separate from SOL perpetual imbalance.

### 13. `imbalance_change_500ms_BTCUSDT_PERP`

Importance: **0.015509 bps** (1.893290% of total).

How BTC’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `BTC_imbalance_now - BTC_imbalance_500ms_ago`.

**Meaning:** Positive means BTC’s order balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. Both the current book and the book exactly 500 ms earlier must be available. This is a cross-market input for the SOL model.

### 14. `spot_basis_bps_SOLUSDT_SPOT`

Importance: **0.015103 bps** (1.843777% of total).

How the SOL/USDT spot price compares with the SOL/USDT perpetual price.

**Calculation:** `10,000 × ln(SOLUSDT_spot_mid / SOLUSDT_perpetual_mid)`.

**Meaning:** Positive means SOL spot is above the SOL perpetual price; negative means below. A value near `+1 bp` means spot is about `0.01%` higher. Both prices describe SOL and are quoted in USDT, so no quote-currency conversion is needed. Uses the spot book at the prediction timestamp; unavailable or invalid prices give zero.

### 15. `relative_return_eth_sol_2s_bps`

Importance: **0.014416 bps** (1.759934% of total).

How ETH’s price change over the past 2 seconds compares with SOL’s price change over the same interval.

**Calculation:**

```text
r_ETH = 10,000 × ln(ETH_mid(t) / ETH_mid(t - 2 seconds))
r_SOL = 10,000 × ln(SOL_mid(t) / SOL_mid(t - 2 seconds))
feature = r_ETH - r_SOL
```

**Meaning:** Positive means ETH outperformed SOL over the past 2 seconds; negative means SOL outperformed ETH. If ETH rose by approximately 3 bps and SOL rose by approximately 1 bp, the value is approximately `+2 bps`. Uses `ETHUSDT_PERP` and `SOLUSDT_PERP` book mids aligned to the SOL observation grid, with exact past timestamp lookups and previous-day history where available. This compares past returns, not the nominal ETH and SOL price levels or future target returns. Unavailable inputs give zero.

### 16. `imbalance_BTCUSDT_PERP`

Importance: **0.014126 bps** (1.724495% of total).

Whether more BTC is waiting to buy or sell at its best prices.

**Calculation:** `(BTCUSDT_PERP_bid_qty - BTCUSDT_PERP_ask_qty) / (BTCUSDT_PERP_bid_qty + BTCUSDT_PERP_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `BTCUSDT_PERP` book at exactly the SOL prediction timestamp. It gives the SOL model information about another perpetual market’s order balance. Quantities are compared within that market, rather than adding BTC, ETH and SOL quantities together.

### 17. `spot_basis_bps_SOLUSDC_SPOT`

Importance: **0.013466 bps** (1.643929% of total).

How the SOL/USDC spot price compares with the SOL/USDT perpetual price after converting USDC to USDT.

**Calculation:** `10,000 × ln((SOLUSDC_spot_mid × USDCUSDT_mid) / SOL_perpetual_mid)`.

**Meaning:** Positive means the converted SOL spot price is above the SOL perpetual price; negative means below. A value near `+1 bp` means spot is about `0.01%` higher. Uses SOL prices on both sides of the comparison. The conversion uses an allowed USDC/USDT quote from at or before the prediction time.

### 18. `vwap_gap_2s_bps`

Importance: **0.012274 bps** (1.498406% of total).

How the average SOL trade price over the last 2 seconds compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_2_seconds / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded SOL quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 19. `trade_vwap_gap_500ms_bps`

Importance: **0.012145 bps** (1.482634% of total).

How the average SOL trade price over the last 500 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_500_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded SOL quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 20. `depth_change_500ms`

Importance: **0.011509 bps** (1.405037% of total).

How the balance of nearby SOL buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the nearby order-value balance moved toward buying; negative means toward selling. A move from `-0.2` to `0.3` gives `+0.5`. This compares two exact timestamps, rather than subtracting an average.

### 21. `trade_flow_100ms`

Importance: **0.008944 bps** (1.091864% of total).

Whether more SOL was traded by aggressive buyers or aggressive sellers over the last 100 ms.

**Calculation:** `B = buy_qty over (t - 100 ms, t]`

`S = sell_qty over (t - 100 ms, t]`

`feature = (B - S) / (B + S)`.

**Meaning:** Positive means more buyer-initiated traded quantity; negative means more seller-initiated quantity. For 3 SOL bought aggressively and 1 SOL sold aggressively, the value is `0.5`. Measures executed trades, unlike book imbalance, which measures waiting orders. No traded quantity gives zero.

### 22. `vwap_gap_100ms_bps`

Importance: **0.008037 bps** (0.981101% of total).

How the average SOL trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100_ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. VWAP combines buy and sell trades, weighting by traded SOL quantity. No trades gives zero. Completed trade bars ending at the prediction time are included.

### 23. `return_500ms_bps`

Importance: **0.006318 bps** (0.771301% of total).

How SOL’s quoted mid price changed over the last 500 ms.

**Calculation:** `10,000 × ln(mid_quote_at_or_before_t / mid_quote_at_or_before_(t - 500 ms))`.

**Meaning:** Positive means the price rose; negative means it fell. Quotes combine book snapshots and best-bid/ask updates, carrying past observations forward only. This differs from research volatility returns, which require exact 500 ms book observations. Unavailable or invalid price inputs give zero.

### 24. `volatility_60s_bps`

Importance: **0.006045 bps** (0.737924% of total).

How variable SOL’s 500 ms price changes have been during the last minute.

**Calculation:** `sample_std(10,000 × ln(mid(t) / mid(t - 500 ms)))` over `(t - 60 seconds, t]`, with sample standard deviation (`ddof = 1`) and at least 100 finite returns.

**Meaning:** Higher values mean larger typical short price changes, without specifying their direction. This is the standard deviation of individual 500 ms returns, rather than the total return or a square-root-scaled volatility for an entire minute. Returns across missing grid observations are excluded.

### 25. `hawkes_log_trade_rate_500ms_ETHUSDT_PERP`

Importance: **0.004881 bps** (0.595916% of total).

How active ETH perpetual trading has been, using an exponentially decayed trade-count rate with a 500 ms time scale.

**Calculation:** `ln(1 + C_ETH_buy_500 + C_ETH_sell_500)`.

**Meaning:** Higher values mean more recent ETH trades from both sides. The states use `ETHUSDT_PERP` completed trade bars, evaluated at SOL prediction timestamps. The explicit suffix identifies the source market; unsuffixed Hawkes features use SOL trades. The feature measures activity, without distinguishing buy from sell pressure. The logarithm compresses large activity spikes, and the time scale is a decay constant rather than a hard rolling-window cutoff.

### 26. `hawkes_log_trade_rate_2000ms_ETHUSDT_PERP`

Importance: **0.004799 bps** (0.585869% of total).

How active ETH perpetual trading has been, using an exponentially decayed trade-count rate with a 2-second time scale.

**Calculation:** `ln(1 + C_ETH_buy_2000 + C_ETH_sell_2000)`.

**Meaning:** Higher values mean more recent ETH trades from both sides. The states use `ETHUSDT_PERP` completed trade bars, evaluated at SOL prediction timestamps. The explicit suffix identifies the source market; unsuffixed Hawkes features use SOL trades. The feature measures activity, without distinguishing buy from sell pressure. The logarithm compresses large activity spikes, and the time scale is a decay constant rather than a hard rolling-window cutoff.

### 27. `hawkes_log_trade_rate_10000ms`

Importance: **0.004266 bps** (0.520834% of total).

How active SOL trading has been, using an exponentially decayed trade-count rate with a 10 seconds time scale.

**Calculation:** `ln(1 + C_buy_10000 + C_sell_10000)`, using `τ = 10000 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It smooths activity over a longer time scale than the 100 ms feature. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 28. `mid_change_rate_60s`

Importance: **0.004246 bps** (0.518335% of total).

How often SOL’s mid price changed between consecutive 500 ms observations over the last minute.

**Calculation:** `number of valid 500 ms price pairs with different mids / number of valid 500 ms price pairs` in `(t - 60 seconds, t]`. Requires at least 100 valid pairs.

**Meaning:** A value of `0.7` means the mid changed in 70% of eligible pairs. It measures price activity, without measuring the direction or size of the changes. Pairs spanning missing grid observations are excluded.

### 29. `hawkes_log_trade_rate_100ms`

Importance: **0.004189 bps** (0.511369% of total).

How active SOL trading has been, using an exponentially decayed trade-count rate with a 100 ms time scale.

**Calculation:** `ln(1 + C_buy_100 + C_sell_100)`, using `τ = 100 ms` in the count-state formula below.

**Meaning:** Higher values mean more recent trades from both sides; this feature does not itself distinguish buying from selling. It responds sharply to the latest completed trade bars. The time scale is a decay constant, not a hard rolling-window cutoff. The logarithm compresses large activity spikes.

### 30. `hawkes_log_volume_rate_100ms`

Importance: **0.003961 bps** (0.483569% of total).

How much SOL has recently traded, using an exponentially decayed quantity rate with a very fast 100 ms time scale.

**Calculation:** `ln(1 + V_buy_100 + V_sell_100)`, using the decayed volume-rate states defined below.

**Meaning:** Higher values mean more recent traded SOL quantity from both sides. A large trade has more weight than a small trade, unlike the trade-count rate. The underlying states have SOL-per-second units; the feature applies `ln(1 + rate)` to their numeric total. It measures activity, not buy/sell direction. Older quantity loses about 63% of its weight after 100 ms.

### 31. `realized_vol_30s_bps`

Importance: **0.003933 bps** (0.480121% of total).

How variable SOL’s 500 ms book-mid returns have been during the last 30 seconds.

**Calculation:** `sample_std(r over (t - 30 seconds, t])`, with `r(t) = 10,000 × ln(mid(t) / mid(t - 500 ms))`, `ddof = 1`, and at least 20 finite returns.

**Meaning:** Higher values mean more variable recent short returns, without specifying direction. Despite its name, the implementation uses sample standard deviation, rather than the square root of the sum of squared returns. Missing exact past book prices do not form returns; an unavailable final feature becomes zero.

### 32. `hawkes_log_trade_rate_500ms_BTCUSDT_PERP`

Importance: **0.003579 bps** (0.436980% of total).

How active BTC perpetual trading has been, using an exponentially decayed trade-count rate with a 500 ms time scale.

**Calculation:** `ln(1 + C_BTC_buy_500 + C_BTC_sell_500)`.

**Meaning:** Higher values mean more recent BTC trades from both sides. The states use `BTCUSDT_PERP` completed trade bars, evaluated at SOL prediction timestamps. The explicit suffix identifies the source market; unsuffixed Hawkes features use SOL trades. The feature measures activity, without distinguishing buy from sell pressure. The logarithm compresses large activity spikes, and the time scale is a decay constant rather than a hard rolling-window cutoff.

### 33. `hawkes_log_volume_rate_10000ms`

Importance: **0.003575 bps** (0.436450% of total).

How much SOL has recently traded, using an exponentially decayed quantity rate with a 10-second time scale.

**Calculation:** `ln(1 + V_buy_10000 + V_sell_10000)`, using `τ = 10000 ms` in the volume-rate states defined below.

**Meaning:** Higher values mean more recent traded SOL quantity from both sides. A large trade has more weight than a small trade, unlike the trade-count rate. The underlying states have SOL-per-second units; the feature applies `ln(1 + rate)` to their numeric total. It measures activity, not buy/sell direction. This slower state retains activity longer than the 100 ms volume-rate feature; it does not discard trades abruptly after 10 seconds.

### 34. `hawkes_log_trade_rate_2000ms_BTCUSDT_PERP`

Importance: **0.003405 bps** (0.415732% of total).

How active BTC perpetual trading has been, using an exponentially decayed trade-count rate with a 2-second time scale.

**Calculation:** `ln(1 + C_BTC_buy_2000 + C_BTC_sell_2000)`.

**Meaning:** Higher values mean more recent BTC trades from both sides. The states use `BTCUSDT_PERP` completed trade bars, evaluated at SOL prediction timestamps. The explicit suffix identifies the source market; unsuffixed Hawkes features use SOL trades. The feature measures activity, without distinguishing buy from sell pressure. The logarithm compresses large activity spikes, and the time scale is a decay constant rather than a hard rolling-window cutoff.

## How the Hawkes features are calculated

Eight Hawkes-style features are active. **Four use SOL perpetual trades:** log trade-count rates at 100 ms and 10 seconds, and log volume rates at 100 ms and 10 seconds. **Four use other perpetual markets:** ETH and BTC log trade-count rates at 500 ms and 2 seconds. An unsuffixed feature uses SOL trades, regardless of shared helper names containing `btc`.

The data supplies completed 100 ms trade summaries. For each bar ending at time `s`, let `buy_n(s)` and `sell_n(s)` be trade counts. At SOL prediction time `t`, for the market named by the feature:

```text
C_buy_τ(t)  = sum[buy_n(s)  × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
C_sell_τ(t) = sum[sell_n(s) × exp(-(t - s) / τ_ms)] / (τ_ms / 1000)
```

Only bars with `s <= t` enter the sum. These states have trade-count-per-second units. Volume states `V_buy_τ` and `V_sell_τ` replace counts with traded SOL quantities; their units are SOL per second. Each active log-rate feature uses this per-second normalization before applying `ln(1 + rate)`.

The implementation starts from the previous day’s last 120 seconds of available trade bars, then carries the exponential state through the current day. It includes no future bars. Missing bars contribute no new activity and the state decays; a missing current-day trade file is treated as unavailable data and outputs zero. Invalid trade bars make affected features unavailable for the configured 120-second validity window, also producing zero.

These are fixed exponential-kernel states inspired by Hawkes models, rather than fitted point-process intensities. A 10-second decay constant does not mean that trades older than 10 seconds are dropped abruptly. Zero from unavailable inputs is a fallback, not evidence that trading activity was absent.
