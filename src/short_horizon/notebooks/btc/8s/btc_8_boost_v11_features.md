# BTC 8 s v11: features from most to least important

21 active features from [btc_8_boost_v11.ipynb](btc_8_boost_v11.ipynb), ordered by its saved SHAP table. Commented-out features are not included.

## What the model predicts

Every 500 ms, the model predicts BTC's price change over the next **8 seconds**, starting after a 10 ms delay.

```text
mid = (best buy price + best sell price) / 2
y_8s(t) = ln(mid(t + 8010 ms) / mid(t + 10 ms))
```

`mid` is the price halfway between the best buy and sell prices. `ln` means natural logarithm. Price changes are shown in **basis points (bps)**: 1 bp = 0.01%.

## Terms used below

- **Bid:** an order waiting to buy. **Ask:** an order waiting to sell.
- **Best bid / best ask:** the highest buy price and lowest sell price.
- **Bucket:** a price band near the mid. Bucket 1 is the closest band; buckets 1–2 cover a wider band. Each bucket stores the value of waiting orders in USDT. The exact band widths can vary by day.
- **Imbalance:** `(buy amount - sell amount) / (buy amount + sell amount)`. Positive means more on the buy side; negative means more on the sell side. Zero means equal amounts or no amount to compare.
- **VWAP:** average trade price, giving larger trades more weight. For example, a 2 BTC trade has twice the weight of a 1 BTC trade.
- **Spot versus perpetual:** spot is the market for the asset itself; a perpetual is a derivative with no expiry. USDT, USDC and FDUSD are the currencies used to quote the markets named below.

In the formulas, `I` is BTC's imbalance at the best prices, `D1` is its imbalance in bucket 1, and `m` means the current mid. Unless another market is named, the source is `BTCUSDT_PERP`.

## Feature explanations

### 1. `imbalance`

Importance: **0.075297 bps** (14.600447% of total).

Whether more BTC is waiting to buy or sell at the best prices.

**Calculation:** `I = (bid_qty - ask_qty) / (bid_qty + ask_qty)`.

**Meaning:** For 6 BTC waiting at the best buy price and 2 BTC at the best sell price, `I = 0.5`. Positive means more waiting to buy; negative means more waiting to sell. Uses only the best prices, rather than a whole price band.

### 2. `microprice_offset_bps`

Importance: **0.052515 bps** (10.18287% of total).

How the amounts waiting at the best buy and sell prices shift a weighted price away from the mid.

**Calculation:** `microprice = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`

`feature = 10,000 × (microprice - mid) / mid`.

**Meaning:** More BTC waiting at the best buy price makes the value positive. More waiting at the best sell price makes it negative. A wider gap between the best prices makes the effect larger.

### 3. `depth_imbalance_1`

Importance: **0.04601 bps** (8.921513% of total).

Whether there is more money waiting to buy or sell very close to the current price.

**Calculation:** `D1 = (bid_v01 - ask_v01) / (bid_v01 + ask_v01)`.

**Meaning:** Compare the USDT value of buy and sell orders in the closest price band. For 300,000 USDT of buy orders and 100,000 USDT of sell orders, the value is `0.5`. Positive means more buy orders; negative means more sell orders.

### 4. `venue_imbalance_BTCUSDC_SPOT`

Importance: **0.032665 bps** (6.333922% of total).

Whether more BTC is waiting to buy or sell at the best prices in the BTC/USDC spot market.

**Calculation:** `(BTCUSDC_bid_qty - BTCUSDC_ask_qty) / (BTCUSDC_bid_qty + BTCUSDC_ask_qty)`.

**Meaning:** Positive means more BTC waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the BTC prediction time. The ratio does not need a USDC-to-USDT conversion.

### 5. `imbalance_residual`

Importance: **0.030873 bps** (5.986486% of total).

How far the current BTC imbalance is from its smoothed value.

**Calculation:** `I - imbalance_kalman`. The smoother uses the 8 s notebook's fixed parameters: `q = 0.01`, `r = 1`, and initial variance `P = 1`.

Start each day with `smoothed = I` and `P = 1`. For each following observation:

```text
P = previous_P + 0.01 × elapsed_ms / 500
weight = P / (P + 1)
smoothed = previous_smoothed + weight × (I - previous_smoothed)
P = (1 - weight) × P
imbalance_residual = I - smoothed
```

**Meaning:** Positive means the current buy/sell balance is more tilted toward buying than its smoothed value. Negative means more tilted toward selling. A longer gap increases the weight given to the next observation. The smoother uses only current and past observations and restarts each day. `imbalance_kalman` is calculated to form this residual but is not a separate active model input.

### 6. `depth_imbalance_2`

Importance: **0.029685 bps** (5.756056% of total).

Whether there is more money waiting to buy or sell across the two closest price bands.

**Calculation:** `(bid_v01 + bid_v02 - ask_v01 - ask_v02) / (bid_v01 + bid_v02 + ask_v01 + ask_v02)`.

**Meaning:** Like `depth_imbalance_1`, but covers a wider area around the current price. Positive means more buy orders by USDT value; negative means more sell orders.

### 7. `imbalance_ETHUSDT_PERP`

Importance: **0.025711 bps** (4.985545% of total).

Whether more ETH is waiting to buy or sell at ETH’s best prices.

**Calculation:** `(ETH_bid_qty - ETH_ask_qty) / (ETH_bid_qty + ETH_ask_qty)`.

**Meaning:** Positive means more ETH waiting to buy; negative means more waiting to sell. Uses ETH’s book at the same time as the BTC prediction.

### 8. `depth_ring_2_4`

Importance: **0.023397 bps** (4.536716% of total).

Whether there is more money waiting to buy or sell in price bands 2 through 4.

**Calculation:** `B = bid_v02 + bid_v03 + bid_v04`

`A = ask_v02 + ask_v03 + ask_v04`

`feature = (B - A) / (B + A)`.

**Meaning:** Looks just outside the closest price band: bucket 1 is excluded. Positive means more buy orders by USDT value; negative means more sell orders.

### 9. `vwap_gap_100ms_bps`

Importance: **0.023221 bps** (4.502716% of total).

How the average BTC trade price over the last 100 ms compares with the current mid.

**Calculation:** `10,000 × ln(VWAP_last_100ms / mid)`.

**Meaning:** Positive means recent trades happened above the current mid on average; negative means below. Larger trades count more in the average. No trades gives zero.

### 10. `sampled_ofi_1s`

Importance: **0.018322 bps** (3.552665% of total).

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

### 11. `depth_change_500ms`

Importance: **0.017609 bps** (3.414565% of total).

How the balance of nearby BTC buy/sell orders changed over the last 500 ms.

**Calculation:** `D1_now - D1_500ms_ago`.

**Meaning:** Positive means the balance moved toward buying; negative means toward selling. For example, moving from `-0.2` to `0.3` gives `+0.5`.

### 12. `venue_imbalance_SOLUSDT_SPOT`

Importance: **0.01742 bps** (3.377826% of total).

Whether more SOL is waiting to buy or sell at the best prices in the SOL/USDT spot market.

**Calculation:** `(SOL_spot_bid_qty - SOL_spot_ask_qty) / (SOL_spot_bid_qty + SOL_spot_ask_qty)`.

**Meaning:** Positive means more SOL waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the BTC prediction time. This is separate from the SOL perpetual imbalance.

### 13. `spot_basis_bps_BTCFDUSD_SPOT`

Importance: **0.017316 bps** (3.357707% of total).

How the BTC/FDUSD spot price compares with the BTC/USDT perpetual price after converting FDUSD to USDT.

**Calculation:** `10,000 × ln((BTCFDUSD_spot_mid × FDUSDUSDT_mid) / BTC_perpetual_mid)`.

**Meaning:** Positive means the converted spot price is above the perpetual price; negative means below. The conversion uses the latest allowed FDUSD/USDT quote available at or before the prediction time.

### 14. `deviation_5s__depth_imbalance_1`

Importance: **0.017243 bps** (3.343425% of total).

How the current balance of nearby BTC buy/sell orders differs from its average over the last 5 seconds.

**Calculation:** `D1_now - mean(D1 over the last 5 seconds)`. The average includes the current observation and requires at least 5 observations.

**Meaning:** Positive means the nearby order balance is more tilted toward buying than usual over these 5 seconds. For a current balance of `0.6` and a recent average of `0.2`, the value is `0.4`.

### 15. `venue_imbalance_ETHUSDC_SPOT`

Importance: **0.015998 bps** (3.102085% of total).

Whether more ETH is waiting to buy or sell at the best prices in the ETH/USDC spot market.

**Calculation:** `(ETHUSDC_bid_qty - ETHUSDC_ask_qty) / (ETHUSDC_bid_qty + ETHUSDC_ask_qty)`.

**Meaning:** Positive means more ETH waiting to buy; negative means more waiting to sell. Uses the spot book at exactly the BTC prediction time. It gives the BTC model information about another market's order balance. The ratio does not need a USDC-to-USDT conversion.

### 16. `relative_return_eth_btc_2s_bps`

Importance: **0.015389 bps** (2.984105% of total).

How much ETH outperformed or underperformed BTC over the last 2 seconds.

**Calculation:** `ETH_return_last_2s_bps - BTC_return_last_2s_bps`, where each return is `10,000 × ln(mid_now / mid_2s_ago)`.

**Meaning:** Positive means ETH rose more, or fell less, than BTC. If ETH gained `3 bps` and BTC gained `1 bp`, the feature is `+2 bps`. Uses perpetual book prices at exact current and past timestamps.

### 17. `imbalance_1000PEPEUSDT_PERP`

Importance: **0.015368 bps** (2.979855% of total).

Whether more 1000PEPE contracts are waiting to buy or sell at the best prices.

**Calculation:** `(PEPE_bid_qty - PEPE_ask_qty) / (PEPE_bid_qty + PEPE_ask_qty)`.

**Meaning:** Positive means more waiting to buy; negative means more waiting to sell. Uses the `1000PEPEUSDT_PERP` book at the same time as the BTC prediction.

### 18. `imbalance_change_500ms_ETHUSDT_PERP`

Importance: **0.012766 bps** (2.475353% of total).

How ETH’s balance of waiting buy/sell orders at its best prices changed over the last 500 ms.

**Calculation:** `ETH_imbalance_now - ETH_imbalance_500ms_ago`.

**Meaning:** Positive means ETH’s order balance moved toward buying; negative means toward selling. For a change from `-0.2` to `0.3`, the value is `+0.5`. Uses exact book timestamps.

### 19. `depth_imbalance_3`

Importance: **0.011417 bps** (2.213788% of total).

Whether there is more money waiting to buy or sell across the three closest price bands.

**Calculation:** `B3 = bid_v01 + bid_v02 + bid_v03`

`A3 = ask_v01 + ask_v02 + ask_v03`

`D3 = (B3 - A3) / (B3 + A3)`.

**Meaning:** Positive means more buy orders by USDT value; negative means more sell orders. Covers a wider area around the mid than `depth_imbalance_1` or `depth_imbalance_2`.

### 20. `spot_basis_bps_BTCUSDC_SPOT`

Importance: **0.009561 bps** (1.853921% of total).

How the BTC/USDC spot price compares with the BTC/USDT perpetual price after converting USDC to USDT.

**Calculation:** `10,000 × ln((BTCUSDC_spot_mid × USDCUSDT_mid) / BTC_perpetual_mid)`.

**Meaning:** Positive means the converted spot price is above the perpetual price; negative means below. A gap of roughly `+1 bp` means spot is about `0.01%` higher. The conversion uses an allowed past-or-current USDC/USDT quote.

### 21. `depth_change_2s`

Importance: **0.007934 bps** (1.53843% of total).

How the balance of nearby BTC buy/sell orders changed over the last 2 seconds.

**Calculation:** `D1_now - D1_2s_ago`.

**Meaning:** Positive means the nearby order balance moved toward buying; negative means toward selling. For example, moving from `-0.2` to `0.3` gives `+0.5`. Like `depth_change_500ms`, but compares with the observation exactly 2 seconds earlier. This is a past change, even though the model predicts an 8-second future return.

## Why no Hawkes features are active

Hawkes-style exponentially weighted trade-count, volume and burst signals were included in the 191-candidate research catalogue. They remain available as commented-out candidates in the notebook. They did not improve the confirmed compact model enough to retain them: adding the strongest ETH Hawkes candidate gave mean daily validation correlation **0.200256** with 24 features, versus **0.200315** with the selected 21 features.

## Small data details

All inputs use information available at the prediction time. The features are calculated every 500 ms, even when their names contain 100 ms or 2 seconds. A “last 5 seconds” window includes now and excludes the observation exactly 5 seconds earlier. Trade data comes in completed 100 ms summaries. Previous-day market observations warm rolling windows; future targets are not used to build features.

Most missing trade, depth, spot, cross-market and history inputs become zero. Exact depth changes require an observation at the requested past timestamp. The `deviation_5s__depth_imbalance_1` feature subtracts a 5-second average that includes the current observation and requires at least 5 observations. Its depth inputs are already zero-filled before that average is calculated.

Sampled OFI combines sparse best-quote updates with 500 ms book snapshots and carries observations forward only. It approximates order flow from observed price and queue changes; it is not a count of individual exchange order events.

For the USDC and FDUSD spot basis features, the spot book must match the prediction time. Conversion quotes must be available at or before that time, sampled no more than 1.5 seconds earlier, with an underlying quote age of at most 5 seconds. A rate more than 50 bps from parity is rejected; the unavailable feature then becomes zero. Venue imbalance ratios compare quantities within one market and do not need this conversion.

The residual's Kalman process variance is **0.01**, compared with **0.1** in the 2 s feature guide. The smoothed value is used internally; only the residual is selected as a separate input.

## Validation context

The research compared 191 candidates and ran 15 Optuna trials. The selected model uses 21 features, 600 trees, depth 5 and learning rate approximately 0.01593. Mean daily Pearson correlation over the three 30-day development validation blocks is **0.200315**, versus **0.198655** for the original 96-feature model. It improves all three fold means and 77 of 90 daily scores.

Feature and parameter comparisons use a fixed common training sample capped at 500,000 rows per fold. That pool requires finite values across the candidate catalogue; this eligibility rule does not make inactive columns model inputs. Final validation scores use all eligible rows for each selected feature set. Target clipping is estimated from training labels only, and labels whose 8-second horizon plus 10 ms delay reaches the next phase are purged.

These development folds informed feature selection and tuning, so their scores are tuning results. The final test period was not read during this research. The notebook contains the saved validation comparisons and SHAP outputs.
