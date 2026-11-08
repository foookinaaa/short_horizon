# Competition: Predicting Short-Term Returns on Crypto Perpetual Futures

## Task

Every 500 ms, predict the log returns of four Binance perpetual futures over horizons of **500 ms, 2 s, and 8 s**. Each horizon starts 10 ms after the prediction time to model order submission latency.

```
mid(τ) = (bid + ask) / 2  using the latest quotes available as of time τ
y_H(t) = ln( mid(t + 10 ms + H) / mid(t + 10 ms) ),   H ∈ {500 ms, 2 s, 8 s}
```

Performance is measured by the **Pearson correlation** between predicted and realized returns. Final evaluation uses data that will become available **after** solutions have been submitted.

## Instruments

**Targets — 4 perpetual futures:** `BTCUSDT_PERP`, `ETHUSDT_PERP`, `SOLUSDT_PERP`, `1000PEPEUSDT_PERP`.

**Features — 20 instruments:** the target instruments themselves, the `1000PEPEUSDC_PERP` perpetual, 12 spot pairs, and 3 stablecoin exchange rates.

| Spot | USDT | USDC | FDUSD | USD1 |
|---|---|---|---|---|
| BTC | ✅ | ✅ | ✅ | from 2025-12-08 |
| ETH | ✅ | ✅ | ✅ | from 2025-12-15 |
| SOL | ✅ | ✅ | ✅ | — |
| PEPE | ✅ | — | — | — |

Stablecoin exchange rates: `USDCUSDT`, `FDUSDUSDT`, `USD1USDT`.

The spot price of PEPE is 1/1,000 of the price of `1000PEPEUSDT_PERP`.

## Time

`ts` — **int64, UTC milliseconds**, the time at which the data collector receives the data. Days are defined in UTC.

**Prediction grid:** all `t` that are multiples of 500 ms — 172,800 points per day per instrument.

## Data

```
data/
  meta/            instruments, daily (tick/lot size, bucket boundaries), target_clip
  book/<instrument>/<YYYY-MM-DD>.parquet     order book, every 500 ms
  bbo/<instrument>/<YYYY-MM-DD>.parquet      quotes,     every 100 ms
  trades/<instrument>/<YYYY-MM-DD>.parquet   trades,     100 ms bars
  stable/<YYYY-MM-DD>.parquet                stablecoins, every second
  targets/<instrument>/<YYYY-MM-DD>.parquet  perpetuals only, training and validation
```

Format: Parquet + zstd.

### `book` — order book, every 500 ms

One row for each grid point `t`.

| Column | Description |
|---|---|
| `ts` | time `t` |
| `bid_px`, `ask_px`, `bid_qty`, `ask_qty` | best bid and ask prices and the quantities available at those prices |
| `bid_v01`…`bid_v11`, `ask_v01`…`ask_v11` | resting order volume in each bucket defined by distance from the mid-price, **denominated in the quote currency** |

Bucket boundaries in basis points from the mid-price:

| k | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (lo, hi] | 0–0.5 | 0.5–1 | 1–1.5 | 1.5–2 | 2–10 | 10–20 | 20–30 | 30–40 | 40–50 | 50–75 | 75–100 |

A bucket cannot be narrower than one tick. For instruments with a large tick size (spot PEPE: approximately 10 bps), all buckets are widened to one tick, and the upper boundary extends beyond 100 bps. There are always 11 buckets per side; the actual daily boundaries are provided in `meta/daily.parquet`.

### `bbo` — quotes, every 100 ms

Columns: `ts`, `bid_px`, `ask_px`, `bid_qty`, `ask_qty` at timestamps satisfying `ts % 100 == 0`. Timestamps that are multiples of 500 ms are not duplicated here — they are already in `book`.

**Only changes are recorded.** Reconstruct the full grid as follows:

```python
import polars as pl

book = pl.read_parquet(f"data/book/{inst}/{day}.parquet",
                       columns=["ts", "bid_px", "ask_px", "bid_qty", "ask_qty"])
bbo  = pl.read_parquet(f"data/bbo/{inst}/{day}.parquet")

grid = pl.DataFrame({"ts": pl.int_range(book["ts"].min(), book["ts"].max() + 1, 100, eager=True)})
full = (grid.join(pl.concat([book, bbo]).sort("ts"), on="ts", how="left")
            .with_columns(pl.exclude("ts").forward_fill()))
```

### `trades` — trades, 100 ms bars

A bar labeled `ts` covers trades in the interval `(ts − 100, ts]`. **Bars with no trades are not recorded.** The `buy_` prefix denotes buyer-initiated trades; `sell_` denotes seller-initiated trades.

| Column | Description |
|---|---|
| `ts` | bar end time |
| `buy_qty`, `sell_qty` | total traded quantity in units of the base asset |
| `buy_vwap`, `sell_vwap` | volume-weighted average price |
| `buy_n`, `sell_n` | number of trades |
| `buy_max_qty`, `sell_max_qty` | size of the largest trade |
| `buy_last_ms`, `sell_last_ms` | milliseconds elapsed from the last trade on that side to `ts` |

If there were no trades on one side: `qty = 0`, `n = 0`, and all other fields for that side are null.

### `stable` — stablecoin exchange rates, every second

Columns: `ts`, `pair`, `bid_px`, `ask_px`, `bid_qty`, `ask_qty`, `buy_qty`, `sell_qty`, `stale_ms`. The grid is dense, values are forward-filled, and `stale_ms` indicates the age of the quote.

These rates are used to express prices in a common denomination: `BTCUSDC_SPOT · mid(USDCUSDT)`. Do not infer the exchange rate from the ratio of the BTC prices themselves — that is precisely the quantity you are trying to use as a signal.

If a stablecoin deviates from 1 by more than 50 bps, all pairs quoted in that stablecoin are set to null at that time. The `stable` table itself is not masked.

### `targets`

Columns: `ts`, `y_500ms`, `y_2s`, `y_8s` for every grid point. Perpetuals only; training and validation only.

## Metric

1. The target is clipped at the 0.1st and 99.9th percentiles estimated from the training set (`meta/target_clip.parquet`).
2. Pearson correlation is computed for each (perpetual, horizon) pair on each day. A missing prediction is treated as zero.
3. The correlations are averaged across days, then across all 12 combinations (4 perpetuals × 3 horizons).

## Baseline

The experimental `baseline.py` fits a regression with linear, cubic, and fifth-power terms
of the perpetual's own best bid/ask queue imbalance:

```
imb(t) = (bid_qty − ask_qty) / (bid_qty + ask_qty)
ŷ_H(t) = a + b · imb(t) + c · imb(t)³ + d · imb(t)⁵
```

Coefficients are estimated by ordinary least squares (OLS) on the training set, separately for each (perpetual, horizon) pair.

Training accumulates feature and target products one day at a time. Validation
correlations use the fitted predictions. `--degree 5` is the default;
`--degree 3` omits the fifth-power term and reproduces the cubic experiment.
Compare both on the same training and validation dates; see
[baseline_degree_comparison.md](baseline_degree_comparison.md) for measured results.
`predict.py` still implements
the linear model `a + b · imb(t)` with its existing coefficients fitted on the
full train-plus-validation period; it is separate from this experiment.

## Periods

| Split | Period | Data provided |
|---|---|---|
| Training | 2025-09-15 — 2026-07-14 | all data, including targets |
| Validation | 2026-07-15 — 2026-09-14 | all data, including targets |
| **Test** | **2026-09-15 onward** | none |

Only the supplied training and validation data may be used, i.e., the entire period for which targets are available. Any external sources, including public exchange archives, are prohibited.

The validation data may be used to train the final model.

## Submission

A repository containing `predict.py`, model weights, `pyproject.toml` + `uv.lock`, and a brief description of the approach in the README.

```
python predict.py --data-dir <DIR> --date <YYYY-MM-DD> --out <PATH>.parquet
```

- `<DIR>` — the same directory structure without `targets/`: the requested day plus the preceding day for warm-up.
- The model is invoked separately for each day; state is not preserved between invocations.
- Output: `ts`, `instrument`, `pred_500ms`, `pred_2s`, `pred_8s` — one row per grid point for each of the 4 perpetuals (4 × 172,800 rows).

### Causality Check

A prediction at time `t` may use only data with `ts ≤ t`. This is checked automatically: the solution is run on a full day, then several more times on the same day with the data truncated at a randomly chosen time T. Predictions for all `t ≤ T` must match those from the first run.

Any mismatch results in disqualification. Typical causes include `shift(-k)`, centered windows, normalization using the entire day, and `bfill`.

## Files

| File | Description |
|---|---|
| `common.py` | constants and helper functions: instrument universe, grids, reconstruction of the full quote grid, and alignment of trade bars |
| `baseline.py` | complete baseline: training on the training set and evaluation using the metric on the validation set |
| `predict.py` | working submission template implementing the required interface — replace the coefficients and the body of `predict_day` |
| `experiments.py` | chronological split, streaming OLS, estimator fitting, and daily scoring helpers for notebook experiments |
| `model_v1.py` | v2 notebook's CatBoost + Kalman model for all four instruments and three horizons |

Requires `numpy` and `pyarrow`. Run:

```
python baseline.py --data-dir ./data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14
python predict.py  --data-dir ./data --date 2026-09-20 --out preds.parquet

python src/short_horizon/model_v1.py --data-dir ./data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14
```
