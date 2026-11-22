# BTC 2 s v12: features from most to least important

41 active features from [btc_2_boost_v12.ipynb](btc_2_boost_v12.ipynb), ordered by its saved SHAP table. Commented-out features are not included.

## What the model predicts

Every 500 ms, the model predicts BTC's price change over the next **2 seconds**, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_2s(t) = ln(mid(t + 2010 ms) / mid(t + 10 ms))
```

`mid` is the price halfway between the best buy and sell prices. `ln` means natural logarithm. Price changes are shown in **basis points (bps)**: 1 bp = 0.01%.

## What importance means

The order and numbers below come from the notebook's saved validation SHAP results: 300 examples per fold, 900 in total. Importance is the average size of a feature's contribution to the predicted return, in bps. The percentage is its share of total absolute contributions.

A larger value means the model used the feature more in these examples. It does not say whether increasing the feature raises or lowers the prediction, or how much removing it would change validation quality.

## Terms used below

- **Bid:** an order waiting to buy. **Ask:** an order waiting to sell.
- **Best bid / best ask:** the highest buy price and lowest sell price.
- **Bucket:** a price band near the mid. Bucket 1 is the closest band; buckets 1–2 cover a wider band. Each bucket stores the value of waiting orders in USDT. The exact band widths can vary by day.
- **Imbalance:** `(buy amount - sell amount) / (buy amount + sell amount)`. Positive means more on the buy side; negative means more on the sell side. Zero means equal amounts or no amount to compare.
- **VWAP:** average trade price, giving larger trades more weight. For example, a 2 BTC trade has twice the weight of a 1 BTC trade.
- **Trade count versus volume:** count is the number of trades; volume is how much BTC, ETH, etc. was traded.

For trade features, “buy trades” means trades started by buyers accepting the sell price; “sell trades” means trades started by sellers accepting the buy price. This tells us which side acted first—every trade still has both a buyer and a seller.

In the formulas, `I` is BTC's imbalance at the best prices, `D1` is its imbalance in bucket 1, and `D11` is its imbalance across all 11 buckets. `m` means the current mid.

## How the Hawkes features work

These features give recent trades more weight and older trades less weight. Their names contain a time scale: `100ms` forgets old trades quickly, while `10000ms` (10 seconds) keeps their influence longer. Older trades fade gradually rather than disappearing at a fixed cutoff.

For each buy or sell side:

```text
weight of a trade bar = exp(-age_ms / tau_ms)
weighted rate = sum(trade count × weight) × 1000 / tau_ms
```

`tau_ms` is the time scale in the name. After that much time, a bar keeps about 37% of its original weight. Data comes in 100 ms trade summaries, so trades in the same summary get the same age.

The descriptions use two short names:

```text
H_tau = (weighted buy count - weighted sell count)
        / (weighted buy count + weighted sell count)
L_tau = ln(1 + weighted buy rate + weighted sell rate)
```

`H` measures direction by number of trades; `L` measures how busy trading is. These use fixed weights; the code does not fit a separate Hawkes model.

## Feature explanations

### 1. `imbalance`

Importance: **0.040484 bps** (10.90645% of total).

Whether more BTC is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 BTC waiting at the best buy price and 2 BTC at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 2. `microprice_offset_bps`

Importance: **0.038142 bps** (10.275709% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More BTC waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider gap between the best prices makes the effect larger.

### 3. `depth_imbalance_1`

Importance: **0.022139 bps** (5.964427% of total).

Whether there is more money waiting to buy or sell very close to the current price.

**Calculation:** `D1 = (bid_v01 - ask_v01) / (bid_v01 + ask_v01)`.

**Meaning:** Compare the USDT value of buy and sell orders in the closest price band. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. Positive means more buy orders; negative means more sell orders.

### 4. `imbalance_residual`

Importance: **0.018558 bps** (4.999556% of total).

How far the current BTC imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`.

**Meaning:** Positive means the current buy/sell balance is more tilted toward buying than its smoothed value. Negative means more tilted toward selling. See `imbalance_kalman` for the smoothing calculation.

### 5. `depth_imbalance_2`

Importance: **0.017904 bps** (4.823456% of total).

Whether there is more money waiting to buy or sell across the two closest price bands.

**Calculation:** `(bid_v01 + bid_v02 - ask_v01 - ask_v02) / (bid_v01 + bid_v02 + ask_v01 + ask_v02)`.

**Meaning:** Like `depth_imbalance_1`, but covers a wider area around the current price. Positive means more buy orders by USDT value; negative means more sell orders.

### 6. `imbalance_ETHUSDT_PERP`

Importance: **0.017444 bps** (4.699555% of total).

Whether more ETH is waiting to buy or sell at ETH’s best prices.

**Calculation:** `(ETH_bid_qty - ETH_ask_qty) / (ETH_bid_qty + ETH_ask_qty)`.

**Meaning:** Positive means more ETH waiting to buy; negative means more waiting to sell. Uses ETH’s book at the same time as the BTC prediction.

### 7. `vwap_gap_100ms_bps`

Importance: **0.013518 bps** (3.641808% of total).

How the average BTC trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. Larger trades count more in the average. No trades gives zero.

### 8. `venue_imbalance_BTCUSDC_SPOT`

Importance: **0.01217 bps** (3.278739% of total).

Whether more BTC is waiting to buy or sell at the best prices in the BTC/USDC spot market.

**Calculation:** `(BTCUSDC_bid_qty - BTCUSDC_ask_qty) / (BTCUSDC_bid_qty + BTCUSDC_ask_qty)`.

**Meaning:** Positive means more BTC waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the BTC prediction time. The ratio does not need a USDC-to-USDT conversion.

### 9. `deviation_5s__depth_imbalance_1`

Importance: **0.010611 bps** (2.858701% of total).

How the current balance of nearby BTC buy/sell orders differs from its average over the last 5 seconds.

**Calculation:** `D1_now - mean(D1 over the last 5 seconds)`. The average includes the current observation and requires at least 5 observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds. For a current balance of `0.6` and a recent average of `0.2`, the value is `0.4`.

### 10. `depth_change_500ms`

Importance: **0.010208 bps** (2.749975% of total).

How the balance of nearby BTC buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the balance moved toward buying; negative means toward selling. For example, moving from `-0.2` to `0.3` gives `+0.5`.

### 11. `imbalance_1000PEPEUSDT_PERP`

Importance: **0.008953 bps** (2.411918% of total).

Whether more 1000PEPE contracts are waiting to buy or sell at the best prices.

**Calculation:** `(PEPE_bid_qty - PEPE_ask_qty) / (PEPE_bid_qty + PEPE_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `1000PEPEUSDT_PERP` book at the same time as the BTC prediction.

### 12. `trade_flow_100ms`

Importance: **0.00887 bps** (2.389636% of total).

Whether buyer-started or seller-started BTC trades had more volume in the last 100 ms.

**Calculation:** `(buy_volume - sell_volume) / (buy_volume + sell_volume)` over the last 100 ms.

**Meaning:** For 3 BTC of buy trades and 1 BTC of sell trades, the value is `0.5`. Positive means more buy volume; negative means more sell volume. No trades gives zero.

### 13. `depth_ring_2_4`

Importance: **0.008603 bps** (2.317659% of total).

Whether there is more money waiting to buy or sell in price bands 2 through 4.

**Calculation:** `B = bid_v02 + bid_v03 + bid_v04`

`A = ask_v02 + ask_v03 + ask_v04`

`feature = (B - A) / (B + A)`.

**Meaning:** Looks just outside the closest price band: bucket 1 is excluded. Positive means more buy orders by USDT value; negative means more sell orders.

### 14. `depth_divergence_1_11`

Importance: **0.008474 bps** (2.283005% of total).

How the balance of nearby buy/sell orders differs from the balance across all stored price bands.

**Calculation:** `D1 - D11`.

**Meaning:** Positive means orders closest to the price are more tilted toward buying than orders across all 11 bands. For `D1 = 0.6` and `D11 = -0.2`, the difference is `0.8`.

### 15. `imbalance_SOLUSDT_PERP`

Importance: **0.007999 bps** (2.15501% of total).

Whether more SOL is waiting to buy or sell at SOL’s best prices.

**Calculation:** `(SOL_bid_qty - SOL_ask_qty) / (SOL_bid_qty + SOL_ask_qty)`.

**Meaning:** Positive means more SOL waiting to buy; negative means more waiting to sell. Uses SOL’s book at the same time as the BTC prediction.

### 16. `sampled_ofi_1s`

Importance: **0.007665 bps** (2.064988% of total).

Whether changes in the best buy/sell prices and their order sizes suggest buying or selling pressure during the last second.

**Calculation:** For each pair of consecutive observed quotes, calculate:

```text
flow = (new_bid_qty if new_bid_price >= old_bid_price else 0)
     - (old_bid_qty if new_bid_price <= old_bid_price else 0)
     - (new_ask_qty if new_ask_price <= old_ask_price else 0)
     + (old_ask_qty if new_ask_price >= old_ask_price else 0)

feature = sum(flow over the last second)
          / average(bid_qty + ask_qty over observed quotes in that second)
```

**Meaning:** Positive suggests pressure toward higher prices; negative suggests pressure toward lower prices. At unchanged prices, it measures changes in waiting order sizes. It uses snapshots, so it cannot tell exactly which individual orders were added, cancelled or filled.

### 17. `venue_return_500ms_bps_BTCUSD1_SPOT`

Importance: **0.006944 bps** (1.870793% of total).

The price change over the last 500 ms in the BTC/USD1 spot market.

**Calculation:** `10,000 × ln(BTCUSD1_mid_now / BTCUSD1_mid_500ms_ago)`.

**Meaning:** Positive means BTC rose against USD1; negative means it fell. Both book observations must exist at exactly the requested times. This is a return within the same market, so no conversion to USDT is made.

### 18. `return_500ms_bps`

Importance: **0.006671 bps** (1.797091% of total).

BTC’s price change over the last 500 ms.

**Calculation:** `10,000 × ln(mid_now / mid_500ms_ago)`.

**Meaning:** Positive means BTC rose; negative means it fell. Uses the latest available quote at or before each time.

### 19. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.006457 bps** (1.73952% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOL_spot_bid_qty - SOL_spot_ask_qty) / (SOL_spot_bid_qty + SOL_spot_ask_qty)`.

**Meaning:** Positive means more SOL waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the BTC prediction time. This is separate from the SOL perpetual imbalance.

### 20. `deviation_5s__trade_vwap_gap_500ms_bps`

Importance: **0.006384 bps** (1.719945% of total).

How the current 500 ms VWAP gap differs from its own recent average.

**Calculation:** `trade_vwap_gap_500ms_bps_now - mean(trade_vwap_gap_500ms_bps over the last 5 seconds)`, requiring at least 5 observations.

**Meaning:** Positive means recent trades are priced higher relative to the current mid than this gap usually was over the last 5 seconds. For a current gap of `0.7 bps` and a recent average of `0.2 bps`, the value is `0.5 bps`.

### 21. `hawkes_count_imbalance_500ms`

Importance: **0.006343 bps** (1.7089% of total).

Whether recent BTC trades are mostly buy trades or sell trades, giving newer trades more weight.

**Calculation:** BTC `H_500` from the Hawkes formulas above.

**Meaning:** Positive means more buy trades; negative means more sell trades. It counts trades rather than their size. The 500 ms time scale reacts more slowly than a 100 ms version; older trades fade gradually.

### 22. `spot_basis_bps_BTCFDUSD_SPOT`

Importance: **0.006292 bps** (1.694993% of total).

How the BTC/FDUSD spot price compares with the BTC/USDT perpetual price after converting FDUSD to USDT.

**Calculation:** `10,000 × ln((BTCFDUSD_spot_mid × FDUSDUSDT_mid) / BTC_perpetual_mid)`.

**Meaning:** Positive means the converted spot price is above the perpetual price; negative means below. The conversion uses the latest allowed FDUSD/USDT quote available at or before the prediction time.

### 23. `mid_change_rate_60s`

Importance: **0.005668 bps** (1.526884% of total).

How often BTC’s mid changed during the last minute.

**Calculation:** `number of 500 ms intervals with a price change / number of valid 500 ms intervals` over the last 60 seconds.

**Meaning:** `0.8` means the price changed in 80% of the checked intervals. It measures how often the price moves, regardless of the size or direction. Requires at least 100 valid intervals.

### 24. `relative_return_eth_btc_2s_bps`

Importance: **0.005629 bps** (1.516373% of total).

How much ETH outperformed or underperformed BTC over the last 2 seconds.

**Calculation:** `ETH_return_last_2s_bps - BTC_return_last_2s_bps`, where each return is `10,000 × ln(mid_now / mid_2s_ago)`.

**Meaning:** Positive means ETH rose more, or fell less, than BTC. If ETH gained `3 bps` and BTC gained `1 bp`, the feature is `+2 bps`. Uses perpetual book prices at exact current and past timestamps.

### 25. `trade_vwap_gap_500ms_bps`

Importance: **0.005352 bps** (1.441925% of total).

How the average BTC trade price over the last 500 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_500ms / mid)`.

**Meaning:** Positive means recent trades averaged above the current mid; negative means below. Larger trades have more weight. A VWAP about 0.01% above mid gives roughly +1 bp. No trades gives zero.

### 26. `imbalance_change_500ms_ETHUSDT_PERP`

Importance: **0.005152 bps** (1.387928% of total).

How ETH’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `ETH_imbalance_now - ETH_imbalance_500ms_ago`.

**Meaning:** Positive means ETH’s order balance moved toward buying; negative means toward selling. For a change from `-0.2` to `0.3`, the value is `+0.5`. Uses exact book timestamps.

### 27. `deviation_5s__imbalance`

Importance: **0.005083 bps** (1.369433% of total).

How BTC’s current balance of waiting orders at the best prices differs from its recent average.

**Calculation:** `I_now - mean(I over the last 5 seconds)`, requiring at least 5 valid observations.

**Meaning:** Positive means the balance is more tilted toward buying than its recent average; negative means more tilted toward selling. This uses an ordinary 5-second average. `imbalance_residual` instead compares with a Kalman-smoothed value.

### 28. `hawkes_log_trade_rate_2000ms_ETHUSDT_PERP`

Importance: **0.005081 bps** (1.368957% of total).

How busy ETH trading has been recently.

**Calculation:** ETH `L_2000 = ln(1 + weighted buy rate + weighted sell rate)`.

**Meaning:** Higher means more ETH trades, whether buys or sells. It uses a 2-second time scale: older trades lose weight gradually. It counts trades rather than traded ETH quantity.

### 29. `volatility_60s_bps`

Importance: **0.005064 bps** (1.364327% of total).

How much BTC’s half-second price moves varied during the last minute.

**Calculation:** `r = 10,000 × ln(mid_now / mid_500ms_ago)`

`feature = sample standard deviation of r over the last 60 seconds`.

**Meaning:** Like `realized_vol_30s_bps`, but uses a longer history. Higher means more variable price moves. Requires at least 100 valid half-second returns; a complete window has 120.

### 30. `depth_imbalance_3`

Importance: **0.005004 bps** (1.348055% of total).

Whether there is more money waiting to buy or sell across the three closest price bands.

**Calculation:** `B3 = bid_v01 + bid_v02 + bid_v03`

`A3 = ask_v01 + ask_v02 + ask_v03`

`D3 = (B3 - A3) / (B3 + A3)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_1` or `depth_imbalance_2`.

### 31. `hawkes_log_trade_rate_10000ms`

Importance: **0.004867 bps** (1.311071% of total).

How busy BTC trading has been on a slower time scale.

**Calculation:** BTC `L_10000` (10 seconds).

**Meaning:** Higher means more trading activity. Older trades fade gradually, so this changes more slowly than the 100 ms activity feature. Trades older than 10 seconds can still contribute.

### 32. `venue_return_500ms_bps_ETHUSD1_SPOT`

Importance: **0.004307 bps** (1.16037% of total).

The price change over the last 500 ms in the ETH/USD1 spot market.

**Calculation:** `10,000 × ln(ETHUSD1_mid_now / ETHUSD1_mid_500ms_ago)`.

**Meaning:** Positive means ETH rose against USD1; negative means it fell. Uses exact book timestamps, within that market’s own quote currency. It gives the BTC model information about another market’s recent movement.

### 33. `venue_imbalance_BTCUSD1_SPOT`

Importance: **0.004264 bps** (1.148652% of total).

Whether more BTC is waiting to buy or sell at the best prices in the BTC/USD1 spot market.

**Calculation:** `(BTCUSD1_bid_qty - BTCUSD1_ask_qty) / (BTCUSD1_bid_qty + BTCUSD1_ask_qty)`.

**Meaning:** Positive means more BTC waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the BTC prediction time. USD1 is the currency used to quote this market.

### 34. `hawkes_signed_burst_100_2000ms`

Importance: **0.003999 bps** (1.077461% of total).

Combines the direction of recent BTC trades with whether trading has become busier.

**Calculation:** `H_100 × (L_100 - L_2000)`.

**Meaning:** During a burst of activity, buy-heavy trading gives a positive value and sell-heavy trading a negative value. When activity is slowing, those signs reverse. If buy and sell counts are balanced, the value is near zero.

### 35. `imbalance_change_500ms_SOLUSDT_PERP`

Importance: **0.003878 bps** (1.044686% of total).

How SOL’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `SOL_imbalance_now - SOL_imbalance_500ms_ago`.

**Meaning:** Positive means SOL’s order balance moved toward buying; negative means toward selling. Uses the perpetual book at exactly the current time and 500 ms earlier.

### 36. `vwap_gap_2s_bps`

Importance: **0.003579 bps** (0.964172% of total).

How the average BTC trade price over the last 2 seconds compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_2s / mid)`.

**Meaning:** Positive means trades averaged above the current mid; negative means below. Larger trades count more. Like the 100 ms and 500 ms VWAP gaps, but uses a longer period. No trades gives zero.

### 37. `spot_basis_bps_BTCUSDC_SPOT`

Importance: **0.003489 bps** (0.939844% of total).

How the BTC/USDC spot price compares with the BTC/USDT perpetual price after converting USDC to USDT.

**Calculation:** `10,000 × ln((BTCUSDC_spot_mid × USDCUSDT_mid) / BTC_perpetual_mid)`.

**Meaning:** Positive means the converted spot price is above the perpetual price; negative means below. A gap of roughly `+1 bp` means spot is about `0.01%` higher. The conversion uses an allowed past-or-current USDC/USDT quote.

### 38. `realized_vol_30s_bps`

Importance: **0.003397 bps** (0.915057% of total).

How much BTC’s half-second price moves varied during the last 30 seconds.

**Calculation:** `r = 10,000 × ln(mid_now / mid_500ms_ago)`

`feature = sample standard deviation of r over the last 30 seconds`.

**Meaning:** Higher means price moves have been more variable. It measures the size of fluctuations, regardless of direction. Values are in bps. Requires at least 20 valid half-second returns; a complete window has 60.

### 39. `spot_imbalance_BTCUSDT_SPOT`

Importance: **0.002989 bps** (0.805128% of total).

Whether more BTC is waiting to buy or sell at the best prices in the BTC/USDT spot market.

**Calculation:** `(BTC_spot_bid_qty - BTC_spot_ask_qty) / (BTC_spot_bid_qty + BTC_spot_ask_qty)`.

**Meaning:** Positive means more BTC waiting to buy; negative means more waiting to sell. Unlike `imbalance`, this uses the spot market rather than the perpetual market. The book must match the BTC prediction time exactly.

### 40. `imbalance_kalman`

Importance: **0.001901 bps** (0.512113% of total).

A smoother version of BTC’s best-price imbalance.

**Calculation:** Start each day with `smoothed = I` and `P = 1`. Then update each following row:

```text
P = previous_P + 0.1 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
```

**Meaning:** Each update moves partway from the previous smoothed value toward the current imbalance. This reduces sudden fluctuations. `P` tracks uncertainty: after a longer gap, the filter gives the new observation more weight. It uses only current and past observations and restarts each day.

### 41. `vwap_gap_5s_bps`

Importance: **0.001655 bps** (0.445732% of total).

How the average BTC trade price over the last 5 seconds compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_5s / mid)`.

**Meaning:** Positive means trades averaged above the current mid; negative means below. Larger trades have more weight. It looks further back than the 100 ms, 500 ms and 2-second VWAP gaps. No trades gives zero.

## Small data details

All inputs use information available at the prediction time. The features are calculated every 500 ms, even when their names contain 100 ms, 2 seconds or 5 seconds. A “last 5 seconds” window includes now and excludes the observation exactly 5 seconds earlier. Trade data comes in completed 100 ms summaries.

Most missing trade, depth, spot, cross-market, history and Hawkes inputs become zero. The original 60-second volatility and price-change-frequency features remain missing when there is too little valid history; those rows are skipped.

The three `deviation_5s__...` features subtract a 5-second average that includes the current observation. The gap and depth inputs are already zero-filled before their averages are calculated. `deviation_5s__imbalance` averages valid raw imbalance observations instead.

For the USDC and FDUSD spot basis features, the spot book must match the prediction time. Conversion quotes must be available at or before that time, sampled no more than 1.5 seconds earlier, with an underlying quote age of at most 5 seconds. A rate more than 50 bps from parity is rejected; the unavailable feature then becomes zero. The `venue_...` returns stay in their own quote currency and do not use this conversion step.
