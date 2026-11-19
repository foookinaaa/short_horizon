# BTC 500 ms v12: features from most to least important

31 features

## What the model predicts

Every 500 ms, the model predicts BTC's price change over the next half-second, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_500ms(t) = ln(mid(t + 510 ms) / mid(t + 10 ms))
```

`mid` is the price halfway between the best buy and sell prices. Price changes are often shown in **basis points (bps)**: 1 bp = 0.01%.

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

### 1. `imbalance`

Importance: **0.00699 bps** (2.487908% of total).

Whether more BTC is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 BTC waiting at the best buy price and 2 BTC at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 2. `depth_imbalance_1`

Whether there is more money waiting to buy or sell very close to the current price.

**Calculation:** `D1 = (bid_v01 - ask_v01) / (bid_v01 + ask_v01)`.

**Meaning:** Compare the USDT value of buy and sell orders in the closest price band. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. Positive means more buy orders; negative means more sell orders.

### 3. `microprice_offset_bps`

Importance: **0.016851 bps** (5.997241% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More BTC waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider gap between the best prices makes the effect larger.

### 4. `imbalance_residual`

Importance: **0.012038 bps** (4.284477% of total).

How far the current BTC imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`.

**Meaning:** Positive means the current buy/sell balance is more tilted toward buying than its smoothed value. Negative means more tilted toward selling. See feature 26 for the smoothing calculation.

### 5. `depth_divergence_1_11`

Importance: **0.014191 bps** (5.05049% of total).

How the balance of nearby buy/sell orders differs from the balance across all stored price bands.

**Calculation:** `D1 - D11`.

**Meaning:** Positive means orders closest to the price are more tilted toward buying than orders across all 11 bands. For `D1 = 0.6` and `D11 = -0.2`, the difference is `0.8`.

### 6. `vwap_gap_100ms_bps`

Importance: **0.012369 bps** (4.402071% of total).

How the average BTC trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. Larger trades count more in the average. No trades gives zero.

### 7. `imbalance_ETHUSDT_PERP`

Importance: **0.011109 bps** (3.953812% of total).

Whether more ETH is waiting to buy or sell at ETH’s best prices.

**Calculation:** `(ETH_bid_qty - ETH_ask_qty) / (ETH_bid_qty + ETH_ask_qty)`.

**Meaning:** Positive means more ETH waiting to buy; negative means more waiting to sell. Uses ETH’s book at the same time as the BTC prediction.

### 8. `trade_flow_100ms`

Importance: **0.010831 bps** (3.854799% of total).

Whether buyer-started or seller-started BTC trades had more volume in the last 100 ms.

**Calculation:** `(buy_volume - sell_volume) / (buy_volume + sell_volume)` over the last 100 ms.

**Meaning:** For 3 BTC of buy trades and 1 BTC of sell trades, the value is `0.5`. Positive means more buy volume; negative means more sell volume. No trades gives zero.

### 9. `return_500ms_bps`

Importance: **0.010463 bps** (3.723757% of total).

BTC’s price change over the last 500 ms.

**Calculation:** `10,000 × ln(mid_now / mid_500ms_ago)`.

**Meaning:** Positive means BTC rose; negative means it fell. Uses the latest available quote at or before each time.

### 10. `depth_imbalance_2`

Importance: **0.00946 bps** (3.366929% of total).

Whether there is more money waiting to buy or sell across the two closest price bands.

**Calculation:** `(bid_v01 + bid_v02 - ask_v01 - ask_v02) / (bid_v01 + bid_v02 + ask_v01 + ask_v02)`.

**Meaning:** Like feature 1, but covers a wider area around the current price. Positive means more buy orders by USDT value; negative means more sell orders.

### 11. `hawkes_count_imbalance_100ms`

Importance: **0.009719 bps** (3.45919% of total).

Whether very recent BTC trades are mostly buy trades or sell trades.

**Calculation:** BTC `H_100`.

**Meaning:** Positive means more buy trades; negative means more sell trades. Counts trades equally by size, but gives newer trades more weight. The 100 ms time scale makes it react quickly.

### 12. `hawkes_count_imbalance_500ms_ETHUSDT_PERP`

Importance: **0.010047 bps** (3.57586% of total).

Whether recent ETH trades are mostly buy trades or sell trades, counting each trade equally.

**Calculation:** ETH `H_500` from the Hawkes formulas above.

**Meaning:** Positive means more buy trades; negative means more sell trades. Recent trades matter more than older ones, using a 500 ms time scale. Many small trades can outweigh a few large trades because this feature counts trades.

### 13. `trade_vwap_gap_500ms_bps`

Importance: **0.00599 bps** (2.131927% of total).

How the average BTC trade price over the last 500 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_500ms / mid)`.

**Meaning:** Positive means recent trades averaged above the current mid; negative means below. Larger trades have more weight. A VWAP about 0.01% above mid gives roughly +1 bp. No trades gives zero.

### 14. `hawkes_count_burst_100_2000ms`

Importance: **0.008237 bps** (2.931567% of total).

Whether BTC trading has suddenly become busier or quieter.

**Calculation:** `L_100 - L_2000`.

**Meaning:** Compares a quickly reacting activity measure (100 ms) with a slower one (2 seconds). Positive means a burst of activity; negative means activity has slowed. It does not say whether the trades are buys or sells.

### 15. `mid_change_rate_60s`

Importance: **0.00658 bps** (2.341846% of total).

How often BTC’s mid changed during the last minute.

**Calculation:** `number of 500 ms intervals with a price change / number of valid 500 ms intervals` over the last 60 seconds.

**Meaning:** `0.8` means the price changed in 80% of the checked intervals. It measures how often the price moves, regardless of the size or direction. Requires at least 100 valid intervals.

### 16. `depth_change_500ms`

Importance: **0.007993 bps** (2.844826% of total).

How the balance of nearby BTC buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the balance moved toward buying; negative means toward selling. For example, moving from `-0.2` to `0.3` gives `+0.5`.

### 17. `hawkes_log_trade_rate_100ms`

Importance: **0.007036 bps** (2.504088% of total).

How busy BTC trading is right now.

**Calculation:** BTC `L_100 = ln(1 + weighted buy rate + weighted sell rate)`.

**Meaning:** Higher means more recent trades, whether buys or sells. The 100 ms time scale reacts quickly. The logarithm reduces the effect of very large bursts.

### 18. `return_100ms_bps`

Importance: **0.005415 bps** (1.927055% of total).

BTC’s price change over the last 100 ms.

**Calculation:** `10,000 × ln(mid_now / mid_100ms_ago)`.

**Meaning:** Positive means BTC rose; negative means it fell. Like feature 10, but looks at a shorter period. Uses the latest available quote at or before each time.

### 19. `hawkes_volume_imbalance_100ms`

Importance: **0.007088 bps** (2.522806% of total).

Whether very recent BTC buy trades or sell trades had more volume, with newer trades counting more.

**Calculation:** BTC `U_100`.

**Meaning:** Positive means more buy volume; negative means more sell volume. Large trades matter more than small trades. Uses the same fading weights as the other Hawkes features, with a 100 ms time scale.

### 20. `imbalance_SOLUSDT_PERP`

Importance: **0.005565 bps** (1.980457% of total).

Whether more SOL is waiting to buy or sell at SOL’s best prices.

**Calculation:** `(SOL_bid_qty - SOL_ask_qty) / (SOL_bid_qty + SOL_ask_qty)`.

**Meaning:** Positive means more SOL waiting to buy; negative means more waiting to sell. Uses SOL’s book at the same time as the BTC prediction.

### 21. `imbalance_kalman`

Importance: **0.005026 bps** (1.788629% of total).

A smoother version of BTC’s best-price imbalance.

**Calculation:** Start each day with `smoothed = I` and `P = 1`. Then update each row:

```text
P = previous_P + 0.3 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
```

**Meaning:** Each update moves partway from the previous smoothed value toward the current imbalance. This reduces sudden fluctuations. `P` tracks uncertainty: after a longer gap, the filter gives the new observation more weight. It uses only current and past observations and restarts each day.

### 22. `imbalance_1000PEPEUSDT_PERP`

Importance: **0.005399 bps** (1.921542% of total).

Whether more 1000PEPE contracts are waiting to buy or sell at the best prices.

**Calculation:** `(PEPE_bid_qty - PEPE_ask_qty) / (PEPE_bid_qty + PEPE_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `1000PEPEUSDT_PERP` book at the same time as the BTC prediction.

### 23. `return_500ms_bps_ETHUSDT_PERP`

Importance: **0.005449 bps** (1.939407% of total).

ETH’s price change over the last 500 ms.

**Calculation:** `10,000 × ln(ETH_mid_now / ETH_mid_500ms_ago)`.

**Meaning:** Positive means ETH rose; negative means it fell. Uses ETH book prices at exactly those two times. Gives the BTC model information about a related market.

### 24. `hawkes_count_burst_500_10000ms`

Importance: **0.004618 bps** (1.643405% of total).

Whether BTC trading has become busier compared with its slower recent pace.

**Calculation:** `L_500 - L_10000`.

**Meaning:** Compares activity on a 500 ms time scale with activity on a 10-second time scale. Positive means busier; negative means quieter. Similar to feature 14, but reacts over longer periods.

### 25. `hawkes_signed_burst_100_2000ms`

Importance: **0.004892 bps** (1.74104% of total).

Combines the direction of recent BTC trades with whether trading has become busier.

**Calculation:** `H_100 × (L_100 - L_2000)`.

**Meaning:** During a burst of activity, buy-heavy trading gives a positive value and sell-heavy trading a negative value. When activity is slowing, those signs reverse. If buy and sell counts are balanced, the value is near zero.

### 26. `hawkes_log_trade_rate_10000ms`

Importance: **0.004839 bps** (1.722403% of total).

How busy BTC trading has been on a slower time scale.

**Calculation:** BTC `L_10000` (10 seconds).

**Meaning:** Higher means more trading activity. Older trades fade gradually, so this changes more slowly than the 100 ms activity feature. Trades older than 10 seconds can still contribute.

### 27. `hawkes_log_trade_rate_500ms_ETHUSDT_PERP`

Importance: **0.004706 bps** (1.674966% of total).

How busy ETH trading is recently.

**Calculation:** ETH `L_500`.

**Meaning:** Higher means more ETH trades, whether buys or sells. Uses a 500 ms time scale, giving recent trades more weight. Counts trades rather than their size.

### 28. `log_trade_count_500ms`

Importance: **0.006356 bps** (2.262105% of total).

How many BTC trades happened in the last 500 ms, on a logarithmic scale.

**Calculation:** `ln(1 + buy_trade_count + sell_trade_count)` over the last 500 ms.

**Meaning:** More trades gives a higher value. For 9 trades, the value is `ln(10) ≈ 2.30`. Buy and sell trades both count; trade size does not matter. No trades gives zero.

### 29. `vwap_gap_2s_bps`

Importance: **0.003506 bps** (1.247742% of total).

How the average BTC trade price over the last 2 seconds compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_2s / mid)`.

**Meaning:** Positive means trades averaged above the current mid; negative means below. Larger trades count more. Like features 6 and 21, but uses a longer period. No trades gives zero.

### 30. `volatility_60s_bps`

Importance: **0.003683 bps** (1.310682% of total).

How much BTC’s half-second price moves varied during the last minute.

**Calculation:** `r = 10,000 × ln(mid_now / mid_500ms_ago)`

`feature = sample standard deviation of r over the last 60 seconds`.

**Meaning:** Like feature 31, but uses a longer history. Higher means more variable price moves. Requires at least 100 valid half-second returns; a complete window has 120.

### 31. `realized_vol_30s_bps`

Importance: **0.004241 bps** (1.509312% of total).

How much BTC’s half-second price moves varied during the last 30 seconds.

**Calculation:** `r = 10,000 × ln(mid_now / mid_500ms_ago)`

`feature = sample standard deviation of r over the last 30 seconds`.

**Meaning:** Higher means price moves have been more variable. It measures the size of fluctuations, regardless of direction. Values are in bps. Requires at least 20 valid half-second returns; a complete window has 60.

## Small data details

All features use information available at the prediction time. “Last 500 ms” includes data through now, and excludes data exactly 500 ms earlier. Trades are stored as 100 ms summaries; the features are calculated every 500 ms.

For the three other-market book imbalances and ETH return, missing data becomes zero. Missing trade, depth, quote-return, and Hawkes values also become zero. The original 60 s volatility and price-change-frequency features instead stay missing when there is too little valid history; those rows are skipped.
