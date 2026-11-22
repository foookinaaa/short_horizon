# BTC 500 ms v12: features from most to least important

37 active features from [btc_500_boost_v12.ipynb](btc_500_boost_v12.ipynb), ordered by its saved SHAP table. Commented-out candidates are not included.

## What the model predicts

Every 500 ms, the model predicts BTC's price change over the next half-second, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_500ms(t) = ln(mid(t + 510 ms) / mid(t + 10 ms))
```

`mid` is the price halfway between the best buy and sell prices. Price changes are often shown in **basis points (bps)**: 1 bp = 0.01%.

## What importance means

The order and numbers below come from the notebook's saved validation permutation SHAP results: 300 examples per fold, 900 in total. Each fold uses 32 background examples drawn only from its training sample and 16 random feature orders paired with their reverses. Importance is the mean absolute contribution to the predicted return in bps; the percentage is its share of total absolute contributions.

Importance measures model use, not the gain from adding a feature. Correlated inputs can share attribution. The notebook's beeswarm and dependence plots show contribution direction and shape, and reconstruction is checked for every explained row.

## Terms used below

- **Bid:** an order waiting to buy. **Ask:** an order waiting to sell.
- **Best bid / best ask:** the highest buy price and lowest sell price.
- **Bucket:** a price band near the mid. Bucket 1 is the closest band; buckets 1–2 cover a wider band. Each bucket stores the value of waiting orders in USDT. The exact band widths can vary by day.
- **Imbalance:** `(buy amount - sell amount) / (buy amount + sell amount)`. Positive means more on the buy side; negative means more on the sell side. Zero means equal amounts or no amount to compare.
- **VWAP:** average trade price, giving larger trades more weight. For example, a 2 BTC trade has twice the weight of a 1 BTC trade.
- **Trade count versus volume:** count is the number of trades; volume is how much BTC, ETH, etc. was traded.

For trade features, “buy trades” means trades started by buyers accepting the sell price; “sell trades” means trades started by sellers accepting the buy price. This tells us which side acted first—every trade still has both a buyer and a seller.

In the formulas, `I` is BTC's imbalance at the best prices and `D1` is its imbalance in bucket 1. `m` means the current mid.

## How the Hawkes features work

These features give recent trades more weight and older trades less weight. Their names contain a time scale: `100ms` forgets old trades quickly, while `10000ms` (10 seconds) keeps their influence longer. Older trades fade gradually rather than disappearing at a fixed cutoff.

For each buy or sell side:

```text
weight of a trade bar = exp(-age_ms / tau_ms)
weighted rate = sum(trade count × weight) × 1000 / tau_ms
```

`tau_ms` is the time scale in the name. After that much time, a bar keeps about 37% of its original weight. Data comes in 100 ms trade summaries, so trades in the same summary get the same age.

The descriptions use three short names:

```text
H_tau = (weighted buy count - weighted sell count)
        / (weighted buy count + weighted sell count)
L_tau = ln(1 + weighted buy rate + weighted sell rate)
U_tau = (weighted buy volume - weighted sell volume)
        / (weighted buy volume + weighted sell volume)
```

`H` measures direction by number of trades, `L` measures how busy trading is, and `U` measures direction by traded amount. These use fixed weights; the code does not fit a separate Hawkes model.

## Feature explanations

### 1. `microprice_offset_bps`

Importance: **0.034001 bps** (15.140686% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More BTC waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider gap between the best prices makes the effect larger.

### 2. `imbalance`

Importance: **0.018734 bps** (8.342258% of total).

Whether more BTC is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 BTC waiting at the best buy price and 2 BTC at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 3. `vwap_gap_100ms_bps`

Importance: **0.012659 bps** (5.636877% of total).

How the average BTC trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. Larger trades count more in the average. No trades gives zero.

### 4. `depth_imbalance_1`

Importance: **0.01009 bps** (4.493173% of total).

Whether there is more money waiting to buy or sell very close to the current price.

**Calculation:** `D1 = (bid_v01 - ask_v01) / (bid_v01 + ask_v01)`.

**Meaning:** Compare the USDT value of buy and sell orders in the closest price band. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. Positive means more buy orders; negative means more sell orders.

### 5. `imbalance_ETHUSDT_PERP`

Importance: **0.008891 bps** (3.959133% of total).

Whether more ETH is waiting to buy or sell at ETH’s best prices.

**Calculation:** `(ETH_bid_qty - ETH_ask_qty) / (ETH_bid_qty + ETH_ask_qty)`.

**Meaning:** Positive means more ETH waiting to buy; negative means more waiting to sell. Uses ETH’s book at the same time as the BTC prediction.

### 6. `trade_vwap_gap_500ms_bps`

Importance: **0.008214 bps** (3.657511% of total).

How the average BTC trade price over the last 500 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_500ms / mid)`.

**Meaning:** Positive means recent trades averaged above the current mid; negative means below. Larger trades have more weight. A VWAP about 0.01% above mid gives roughly +1 bp. No trades gives zero.

### 7. `trade_flow_100ms`

Importance: **0.006831 bps** (3.042025% of total).

Whether buyer-started or seller-started BTC trades had more volume in the last 100 ms.

**Calculation:** `(buy_volume - sell_volume) / (buy_volume + sell_volume)` over the last 100 ms.

**Meaning:** For 3 BTC of buy trades and 1 BTC of sell trades, the value is `0.5`. Positive means more buy volume; negative means more sell volume. No trades gives zero.

### 8. `deviation_5s__depth_imbalance_1`

Importance: **0.006332 bps** (2.819734% of total).

How the current balance of nearby BTC buy/sell orders differs from its average over the last 5 seconds.

**Calculation:** `D1_now - mean(D1 over the last 5 seconds)`. The average includes the current observation and requires at least 5 observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds. For a current balance of `0.6` and a recent average of `0.2`, the value is `0.4`.

### 9. `depth_imbalance_2`

Importance: **0.006215 bps** (2.767723% of total).

Whether there is more money waiting to buy or sell across the two closest price bands.

**Calculation:** `(bid_v01 + bid_v02 - ask_v01 - ask_v02) / (bid_v01 + bid_v02 + ask_v01 + ask_v02)`.

**Meaning:** Like feature 1, but covers a wider area around the current price. Positive means more buy orders by USDT value; negative means more sell orders.

### 10. `venue_imbalance_BTCUSDC_SPOT`

Importance: **0.005899 bps** (2.627033% of total).

Whether more BTC is waiting to buy or sell at the best prices in the BTC/USDC spot market.

**Calculation:** `(BTCUSDC_bid_qty - BTCUSDC_ask_qty) / (BTCUSDC_bid_qty + BTCUSDC_ask_qty)`.

**Meaning:** Positive means more BTC waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the BTC prediction time. The ratio does not need a USDC-to-USDT conversion.

### 11. `imbalance_residual`

Importance: **0.005809 bps** (2.586602% of total).

How far the current BTC imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`. The smoother uses the 500 ms notebook's fixed parameters: `q = 0.3`, `r = 1`, and initial variance `P = 1`.

Start each day with `smoothed = I` and `P = 1`. For each following observation:

```text
P = previous_P + 0.3 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
imbalance_residual = I - smoothed
```

**Meaning:** Positive means the current buy/sell balance is more tilted toward buying than its smoothed value. Negative means more tilted toward selling. A longer gap increases the weight given to the next observation. The smoother uses only current and past observations and restarts each day. `imbalance_kalman` is calculated to form this residual but is not a separate active model input.

### 12. `hawkes_count_imbalance_100ms`

Importance: **0.005453 bps** (2.428243% of total).

Whether very recent BTC trades are mostly buy trades or sell trades.

**Calculation:** BTC `H_100`.

**Meaning:** Positive means more buy trades; negative means more sell trades. Counts trades equally by size, but gives newer trades more weight. The 100 ms time scale makes it react quickly.

### 13. `mid_change_rate_60s`

Importance: **0.005434 bps** (2.41994% of total).

How often BTC’s mid changed during the last minute.

**Calculation:** `number of 500 ms intervals with a price change / number of valid 500 ms intervals` over the last 60 seconds.

**Meaning:** `0.8` means the price changed in 80% of the checked intervals. It measures how often the price moves, regardless of the size or direction. Requires at least 100 valid intervals.

### 14. `depth_ring_2_4`

Importance: **0.005165 bps** (2.30013% of total).

Whether there is more money waiting to buy or sell in price bands 2 through 4.

**Calculation:** `B = bid_v02 + bid_v03 + bid_v04`

`A = ask_v02 + ask_v03 + ask_v04`

`feature = (B - A) / (B + A)`.

**Meaning:** Looks just outside the closest price band: bucket 1 is excluded. Positive means more buy orders by USDT value; negative means more sell orders.

### 15. `deviation_5s__imbalance`

Importance: **0.004992 bps** (2.223041% of total).

How BTC’s current balance of waiting orders at the best prices differs from its recent average.

**Calculation:** `I_now - mean(I over the last 5 seconds)`, requiring at least 5 valid observations.

**Meaning:** Positive means the balance is more tilted toward buying than its recent average; negative means more tilted toward selling. This uses an ordinary 5-second average. `imbalance_residual` instead compares with a Kalman-smoothed value.

### 16. `venue_return_500ms_bps_BTCUSD1_SPOT`

Importance: **0.004951 bps** (2.204614% of total).

The price change over the last 500 ms in the BTC/USD1 spot market.

**Calculation:** `10,000 × ln(BTCUSD1_mid_now / BTCUSD1_mid_500ms_ago)`.

**Meaning:** Positive means BTC rose against USD1; negative means it fell. Both book observations must exist at exactly the requested times. This is a return within the same market, so no conversion to USDT is made.

### 17. `hawkes_volume_imbalance_100ms`

Importance: **0.004889 bps** (2.176868% of total).

Whether very recent BTC buy trades or sell trades had more volume, with newer trades counting more.

**Calculation:** BTC `U_100`.

**Meaning:** Positive means more buy volume; negative means more sell volume. Large trades matter more than small trades. Uses the same fading weights as the other Hawkes features, with a 100 ms time scale.

### 18. `imbalance_1000PEPEUSDT_PERP`

Importance: **0.004761 bps** (2.120262% of total).

Whether more 1000PEPE contracts are waiting to buy or sell at the best prices.

**Calculation:** `(PEPE_bid_qty - PEPE_ask_qty) / (PEPE_bid_qty + PEPE_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `1000PEPEUSDT_PERP` book at the same time as the BTC prediction.

### 19. `depth_change_500ms`

Importance: **0.004635 bps** (2.064171% of total).

How the balance of nearby BTC buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the balance moved toward buying; negative means toward selling. For example, moving from `-0.2` to `0.3` gives `+0.5`.

### 20. `return_500ms_bps`

Importance: **0.004609 bps** (2.052549% of total).

BTC’s price change over the last 500 ms.

**Calculation:** `10,000 × ln(mid_now / mid_500ms_ago)`.

**Meaning:** Positive means BTC rose; negative means it fell. Uses the latest available quote at or before each time.

### 21. `deviation_5s__trade_vwap_gap_500ms_bps`

Importance: **0.004148 bps** (1.847105% of total).

How the current 500 ms VWAP gap differs from its own recent average.

**Calculation:** `trade_vwap_gap_500ms_bps_now - mean(trade_vwap_gap_500ms_bps over the last 5 seconds)`, requiring at least 5 observations.

**Meaning:** Positive means recent trades are priced higher relative to the current mid than this gap usually was over the last 5 seconds. For a current gap of `0.7 bps` and a recent average of `0.2 bps`, the value is `0.5 bps`.

### 22. `hawkes_log_trade_rate_100ms`

Importance: **0.004016 bps** (1.788204% of total).

How busy BTC trading is right now.

**Calculation:** BTC `L_100 = ln(1 + weighted buy rate + weighted sell rate)`.

**Meaning:** Higher means more recent trades, whether buys or sells. The 100 ms time scale reacts quickly. The logarithm reduces the effect of very large bursts.

### 23. `depth_imbalance_3`

Importance: **0.003932 bps** (1.750825% of total).

Whether there is more money waiting to buy or sell across the three closest price bands.

**Calculation:** `B3 = bid_v01 + bid_v02 + bid_v03`

`A3 = ask_v01 + ask_v02 + ask_v03`

`D3 = (B3 - A3) / (B3 + A3)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_1` or `depth_imbalance_2`.

### 24. `imbalance_change_500ms_ETHUSDT_PERP`

Importance: **0.003845 bps** (1.71204% of total).

How ETH’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `ETH_imbalance_now - ETH_imbalance_500ms_ago`.

**Meaning:** Positive means ETH’s order balance moved toward buying; negative means toward selling. For a change from `-0.2` to `0.3`, the value is `+0.5`. Uses exact book timestamps.

### 25. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.003814 bps** (1.698213% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOL_spot_bid_qty - SOL_spot_ask_qty) / (SOL_spot_bid_qty + SOL_spot_ask_qty)`.

**Meaning:** Positive means more SOL waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the BTC prediction time. This is separate from the SOL perpetual imbalance.

### 26. `hawkes_log_trade_rate_10000ms`

Importance: **0.00367 bps** (1.634422% of total).

How busy BTC trading has been on a slower time scale.

**Calculation:** BTC `L_10000` (10 seconds).

**Meaning:** Higher means more trading activity. Older trades fade gradually, so this changes more slowly than the 100 ms activity feature. Trades older than 10 seconds can still contribute.

### 27. `hawkes_log_trade_rate_2000ms_ETHUSDT_PERP`

Importance: **0.003612 bps** (1.608473% of total).

How busy ETH trading has been recently.

**Calculation:** ETH `L_2000 = ln(1 + weighted buy rate + weighted sell rate)`.

**Meaning:** Higher means more ETH trades, whether buys or sells. It uses a 2-second time scale: older trades lose weight gradually. It counts trades rather than traded ETH quantity.

### 28. `imbalance_SOLUSDT_PERP`

Importance: **0.003612 bps** (1.608213% of total).

Whether more SOL is waiting to buy or sell at SOL’s best prices.

**Calculation:** `(SOL_bid_qty - SOL_ask_qty) / (SOL_bid_qty + SOL_ask_qty)`.

**Meaning:** Positive means more SOL waiting to buy; negative means more waiting to sell. Uses SOL’s book at the same time as the BTC prediction.

### 29. `hawkes_log_trade_rate_500ms_ETHUSDT_PERP`

Importance: **0.003509 bps** (1.562413% of total).

How busy ETH trading is recently.

**Calculation:** ETH `L_500`.

**Meaning:** Higher means more ETH trades, whether buys or sells. Uses a 500 ms time scale, giving recent trades more weight. Counts trades rather than their size.

### 30. `realized_vol_30s_bps`

Importance: **0.003411 bps** (1.518876% of total).

How much BTC’s half-second price moves varied during the last 30 seconds.

**Calculation:** `r = 10,000 × ln(mid_now / mid_500ms_ago)`

`feature = sample standard deviation of r over the last 30 seconds`.

**Meaning:** Higher means price moves have been more variable. It measures the size of fluctuations, regardless of direction. Values are in bps. Requires at least 20 valid half-second returns; a complete window has 60.

### 31. `volatility_60s_bps`

Importance: **0.003322 bps** (1.479458% of total).

How much BTC’s half-second price moves varied during the last minute.

**Calculation:** `r = 10,000 × ln(mid_now / mid_500ms_ago)`

`feature = sample standard deviation of r over the last 60 seconds`.

**Meaning:** Like feature 31, but uses a longer history. Higher means more variable price moves. Requires at least 100 valid half-second returns; a complete window has 120.

### 32. `depth_x_vol_ratio`

Importance: **0.003136 bps** (1.396608% of total).

Nearby book imbalance scaled by how volatile recent price moves are relative to the last minute.

**Calculation:** `D1 × (vol_5s / vol_60s)`, where each volatility is the sample standard deviation of past 500 ms mid-price returns in bps. These research windows require at least 5 valid returns over 5 seconds and 30 over 60 seconds.

**Meaning:** Positive means nearby orders lean toward buying; negative means they lean toward selling. The magnitude grows when recent volatility is high relative to the minute-long window. For `D1 = 0.4` and a volatility ratio of `2`, the feature is `0.8`. Unlike an imbalance ratio, its magnitude can exceed 1. Unavailable or zero-denominator ratios become zero. The 60-second window here has a different minimum-observation requirement from the separate `volatility_60s_bps` feature.

### 33. `relative_return_eth_btc_2s_bps`

Importance: **0.003074 bps** (1.368723% of total).

How much ETH outperformed or underperformed BTC over the last 2 seconds.

**Calculation:** `ETH_return_last_2s_bps - BTC_return_last_2s_bps`, where each return is `10,000 × ln(mid_now / mid_2s_ago)`.

**Meaning:** Positive means ETH rose more, or fell less, than BTC. If ETH gained `3 bps` and BTC gained `1 bp`, the feature is `+2 bps`. Uses perpetual book prices at exact current and past timestamps.

### 34. `venue_return_500ms_bps_ETHUSD1_SPOT`

Importance: **0.002741 bps** (1.220554% of total).

The price change over the last 500 ms in the ETH/USD1 spot market.

**Calculation:** `10,000 × ln(ETHUSD1_mid_now / ETHUSD1_mid_500ms_ago)`.

**Meaning:** Positive means ETH rose against USD1; negative means it fell. Uses exact book timestamps, within that market’s own quote currency. It gives the BTC model information about another market’s recent movement.

### 35. `hawkes_signed_burst_100_2000ms`

Importance: **0.002677 bps** (1.192032% of total).

Combines the direction of recent BTC trades with whether trading has become busier.

**Calculation:** `H_100 × (L_100 - L_2000)`.

**Meaning:** During a burst of activity, buy-heavy trading gives a positive value and sell-heavy trading a negative value. When activity is slowing, those signs reverse. If buy and sell counts are balanced, the value is near zero.

### 36. `hawkes_log_volume_rate_100ms`

Importance: **0.002198 bps** (0.978585% of total).

How much BTC has traded recently, giving newer trade bars more weight.

**Calculation:** `ln(1 + weighted_buy_volume_rate + weighted_sell_volume_rate)`, with each side's rate equal to `sum(BTC_volume × exp(-age_ms / 100)) × 1000 / 100`.

**Meaning:** Higher means more BTC volume is trading on the 100 ms time scale, whether buyers or sellers started the trades. It measures traded amount rather than the number of trades. A few large trades can make it high even when trade count is modest.

### 37. `log_depth_4`

Importance: **0.001286 bps** (0.572685% of total).

How much money is waiting on both sides of BTC's book across its four closest price bands.

**Calculation:** `ln(1 + sum(bid_v01 through bid_v04) + sum(ask_v01 through ask_v04))`.

**Meaning:** Higher means more displayed liquidity in these four bands, regardless of whether it is on the buy or sell side. The logarithm compresses very large depths so that relative changes remain visible. Depth values are in USDT; this is not a count of orders.

## Small data details

All inputs use information available at prediction time. They are calculated every 500 ms, including features with 100 ms, 2 s or 5 s names. Rolling windows include the current observation and exclude the observation exactly one window length earlier. Trade data comes in completed 100 ms summaries. Previous-day market observations warm rolling features.

Most missing auxiliary trade, depth, cross-market, history and Hawkes inputs become zero. Exact lags require an observation at the requested timestamp. The original 60-second volatility and price-change-frequency features remain missing when history is insufficient; rows requiring those active inputs are skipped during full validation. Deviation features subtract a recent mean that includes the current observation; their depth and VWAP-gap inputs are zero-filled before that mean is calculated. Imbalance deviations average valid raw imbalance observations.

Venue book imbalances use quantities from the same market at exactly the BTC prediction timestamp. Venue returns compare that market's own mid-price quotes at exact current and past timestamps. The Kalman parameters stay fixed at `q=0.3`, `r=1`, initial variance 1 and a 500 ms reference step.

## Selection and validation context

Research screened 191 candidates, including the 8s feature set, then ran 15 Optuna trials. The three best completed parameter trials were checked on all eligible validation rows. Weak trials could be pruned after two folds; only completed trials can supply parameters. The chosen model uses **37 features**, **650 trees**, **depth 7** and learning rate approximately **0.02454**.

Mean daily Pearson correlation on all eligible rows of the three 30-day validation blocks is **0.323877**, compared with **0.320985** for the original 31-feature configuration rescored under the same protocol. The smallest confirmed set within 0.0003 of the best confirmed correlation is preferred. This tolerance expresses a complexity preference, not a confidence interval.

Feature and parameter comparisons use a fixed common training pool capped at 500,000 rows per fold; screening uses 10,000 validation rows per day, while final confirmation uses every eligible validation row. Target clipping uses training labels only. Labels whose 500 ms horizon plus 10 ms delay reaches the next phase are purged.

The development folds informed both feature selection and tuning, so these scores are tuning results. The July–September test was previously observed in the earlier notebook; it was excluded from this research and remains disabled by default. Detailed comparisons are saved in [btc_500_boost_v12_research.json](btc_500_boost_v12_research.json).
