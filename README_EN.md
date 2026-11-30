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
The previous linear model `a + b · imb(t)` remains available through
`predict.py --profile legacy`. The default submission uses the finalized
best completed `model_v1` profile described below.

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

### Final model_v1 profile

`model_v1.py` and the repository-root `predict.py` now default to the best
completed 12-model bundle. Its measured validation mean daily Pearson is
**0.241599212** on **2026-07-15–2026-09-14**, compared with **0.230056** for
the original model. This is a full-grid research diagnostic, below the 0.25
target; it is not a new three-fold/three-seed confirmation claim.

The exact fitted weights are in `data/model_v1_best/models/` (about 56 MB),
with the frozen manifest in `data/model_v1_best/manifest.json` and
`src/short_horizon/model_v1_best_config.json`. Keep the bundle with the code
when copying this solution. Source and model checksums prevent silent use of
changed preprocessing or mismatched weights.

```bash
.venv/bin/python src/short_horizon/model_v1.py --data-dir data --summary
.venv/bin/python predict.py --data-dir data --date 2026-07-15 --out preds.parquet
```

The original evaluation command still works and prints the original columns
`instrument horizon fit_rows corr SE days`, followed by the overall score:

```bash
python src/short_horizon/model_v1.py --data-dir ./data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14
```

It loads the finalized weights for those training dates and evaluates the
requested validation days. `SE` is the sample standard deviation of daily
correlations divided by the square root of the number of days. Training-row
counts are recovered from the fitted trees, rather than approximated by caps.

Inference needs only the requested and preceding day's observations and daily
metadata. It does not read targets or target clipping. The selected profile
uses CatBoost, LightGBM, two neural/tree blends, and the useful peer/adaptive
features selected for each target. Unsuccessful experimental blocks are not
enabled. Separate daily-normalized cells optimize correlation and are not
calibrated return forecasts.

The supplied local data ends on **2026-09-14**. A prediction request for
2026-09-20 needs that day's supplied market data and the preceding day's
warm-up observations. The CLI reports a clear error if all requested-day
books are absent, rather than writing a zero-only submission. Individual
missing instruments retain the required fixed-grid zero fallback.

All 12 models reproduce the original full-day predictions exactly from a
physical two-day directory with labels removed. All 62 saved evaluation days
were rescored with the competition metric and reproduce the reported mean.
See `data/model_v1_best/verification.json`.

The Python API exposes `model_v1.load_best()` and `model_v1.predict_day()`.
The importable submission interface is
`predict.predict_day(data_dir, instrument, date, bundle_dir=None)`; it uses the
same frozen models as the command-line runner.
`model_v1.fit(..., profile='best')` retrains the best recipe; the existing
`fit()` default and `--profile legacy` retain notebook compatibility.
To refit and evaluate a new complete bundle:

```bash
.venv/bin/python src/short_horizon/model_v1.py --data-dir data --refit \
  --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14 \
  --bundle-dir data/model_v1_refit
```

Refitted weights are marked unevaluated until scored. The frozen default
weights use training data through 2026-07-14, preserving their measured score.
LightGBM is now a normal project dependency; the `research` extra remains
available for compatibility.

### Quality research

`run_quality_research.py` compares feature removals, new causal microstructure
blocks, larger training samples, and alternative objectives across all 12
targets. The target is a 12-cell validation score above 0.25; adding these
experiments does not establish that score. The research runner's gated export
still requires full development verification and confirmation above 0.25.
The finalized profile separately packages the best completed diagnostic,
preserving its below-target and unconfirmed status.

Install dependencies with `poetry install`; the `research` extra is retained
for compatibility with earlier commands.
Run with bounded preprocessing threads:

```bash
POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/run_complete_quality_research.py
```

This driver runs the primary sweep, runs the remaining blocks if its aggregate
does not exceed 0.25, and exports the stronger frozen configuration only if it
improves the baseline. `data/quality_research/status.json` records whether the
run is pending, failed, complete above target, or complete below target.
`--attach` monitors a primary sweep that is already running; start only one
driver per data directory. The lower-level `--stage all` runs just one wave.

This is a substantial research run: three expanding development folds,
500,000 / 2,000,000 / 8,000,000 training rows, seven training variants, and
three-seed full-row verification. Use `--stage prepare`, `screen`, `confirm`,
or `summary` separately to inspect progress. Models, observation caches,
sample pools, per-day predictions and `report.json` live under
`data/quality_research/<code-and-environment-hash>/`; rerunning the same
command resumes completed experiments. Keep the same `--blocks` throughout.
Source changes invalidate affected caches; observation caches contain no labels.

The default blocks are `fast_cross`, `timing`, `basis`, and `move_probability`.
To include the second research wave, pass all blocks during preparation and
subsequent stages:

```bash
POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python src/short_horizon/run_quality_research.py --stage all --blocks fast_cross timing basis move_probability slow_flow fill_cost autocov adaptive
```

The adaptive block updates linear coefficients only after observed-price proxy
returns mature. It never reads supplied targets and works with just the current
and previous day. These are 100 ms quote proxies, not exact supplied labels.
Quote/trade inactivity flags describe observed silence, not verified outages.
Fill costs use the actual daily bucket edges and approximate execution costs.

Feature selection uses only dates through July 14. July 15--September 14 is
explicitly recorded as a previously observed confirmation period. Full scoring
uses the complete 500 ms grid, includes valid day-end targets, and zero-fills
missing predictions. Development clipping is estimated within each training
fold; confirmation uses `meta/target_clip.parquet`. Paired uncertainty uses
seven-day bootstrap blocks within folds.

Once all 12 confirmation cells are complete and the frozen choice improves the
aggregate, `--stage export` writes `selected_config.json`. Reproduce it with:

```bash
POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python src/short_horizon/model_v1.py --data-dir data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14 --research-config data/quality_research/<hash>/selected_config.json --official-metric
```

`--stage baseline` saves official-grid predictions for the current configuration
without selecting new features. `model_v1.py` retains its original scoring by
default; `--official-metric` requests the competition-grid scorer explicitly.
`predict.py` remains the separate submission baseline.

For the continued >=0.25 research, `tools/research_quality_target.py` prioritizes
PEPE, ETH and SOL, compares 90/180-day training windows, and reuses feature
caches only after checking their source and feature-code provenance. Its stages
are `pilot`, `scale` (8 million rows by default), `verify`, `confirm`, and
`summary`. Verification uses all three development folds and seeds 42, 2026,
and 7; confirmation requires frozen choices for all 12 targets. Pilot scores
use 10,000 common rows per day. All training-window candidates use the same
expanding-fold bounds for scoring; their training-label bounds may differ.
Confirmation always uses the supplied metric bounds and the complete grid.
Reports and immutable research-policy snapshots live in `data/quality_target/`.
The `diagnostic` stage measures current pilot choices over the full benchmark
period before spending time on all development seeds. It cannot count as final
confirmation or authorize export. `continue_quality_target.py` runs diagnostic,
density scaling, then development verification and confirmation when warranted.
`next_quality_round.py` queues broad adaptive linear inputs, CatBoost with the full candidate features,
daily-standardized regression, peer-flow and binary-move-hurdle candidates after
an unsuccessful density round. It diagnoses between hypotheses. Custom feature
and model source revisions isolate their model caches.
Peer observations can be prepared independently with
`tools/prepare_target_extras.py --features peer`; this reads market inputs only.
Its `--features adaptive` mode prepares joint-horizon recursive linear forecasts
over book, flow and cross-market observations. Fast and slow filters use a fixed
preceding 12h warm-up, causal EW standardization and quote-price proxy returns;
updates wait until the 8s horizon plus 10ms delay has matured. They never read
supplied targets, including during development feature preparation.
Previous-day inputs are rebuilt inside a directory containing only that day's
raw observations, so the warm-up cannot depend on an unavailable older day.
`verify_adaptive_inputs.py` checks exact cached/raw reproduction using only the
requested and preceding day, including the original quantity precision used
for research Kalman residuals.
`tools/prepare_benchmark_observations.py` prepares benchmark market inputs in
parallel using private temporary files and atomic publication; it reads no labels.
`explore_neural_quality.py` and `explore_feature_quality.py` run isolated
development pilots while the main density sweep runs. At stage boundaries the
main runner copies completed compatible model checkpoints and re-scores them;
it does not import claimed scores. Resumed pilots retain their fitted thread
configuration, while new dense fits use the requested thread count.
`reuse_neural_components.py` can reuse the fitted components of an exactly keyed
neural/tree blend as standalone checkpoints. It checks parameters and prediction
identity and never writes scores. Unhelpful neural cohorts are omitted from
density scaling when both neural variants lose to matched CatBoost.
The continuation controller prioritizes density trials within 0.001 of the best
development family and retains free standalone blend-component comparisons.
Run the research CLI without `--density-margin` for an exhaustive family sweep.
`continue_quality_target.py --resume-scale` resumes the saved density stage.
`explore_feature_quality.py --families robust --threads 2` compares inverse-day
variance weighting and Huber loss plus those weights against the existing
`recent_native_fast` CatBoost pilot. Features, sampling, training window and
tree parameters are matched; only the training objective changes. Huber uses
a one-basis-point delta. Completed private results are adopted at the next
main stage boundary and receive density tests only when competitive.
The trained linear stack uses chronological out-of-fold priors with a full
day gap before each prediction block. It retains raw training targets so each
prefix estimates its own clipping and scaling from the past. Its source
revision separates revised warm-up schedules from earlier checkpoints.
`explore_feature_quality.py --families union --horizons y_8s` tests the union
of the three original horizon-specific feature lists, with the existing
quality blocks and optionally adaptive forecasts. These inputs are already
cached; canonical training-row masks and scoring remain unchanged. Isolated
feature runs hold an OS advisory writer lock and reload their report after
acquiring it, so a queued resume cannot overwrite a running sweep's results.
`third_quality_round.py` screens four matched LightGBM variants with explicit
tree geometry: global or daily-standardized targets, each with squared error
or Huber loss. It expands a configuration only after a development gain of
at least 0.0005 against its matched original-geometry control, then runs the
existing full-period diagnostic and verification gates.
`prepare_execution_impact.py` prepares six separate walking-cost candidate
channels from current book buckets and daily metadata. Quote-denominated
bucket volumes are converted to base at conservative edge prices; missing
depth is flagged. These are bounds, not exact executable L2 fills.
`explore_execution_impact.py` tests the channels in a separate
`impact_exploration_*` namespace. It does not automatically import scores or
enable these inputs in `model_v1`; feature routing and validation are required
before promotion.
Only a frozen, full 12-target confirmation mean of at least 0.25 enables
`TargetResearch.export()` and produces `selected_config.json` for
`model_v1.py --research-config`.

| File | Description |
|---|---|
| `common.py` | constants and helper functions: instrument universe, grids, reconstruction of the full quote grid, and alignment of trade bars |
| `baseline.py` | complete baseline: training on the training set and evaluation using the metric on the validation set |
| `predict.py` | frozen best-profile submission runner; previous OLS model remains under `--profile legacy` |
| `experiments.py` | chronological split, streaming OLS, estimator fitting, and daily scoring helpers for notebook experiments |
| `model_v1.py` | best-profile loading, prediction and training entry point, with legacy notebook support |
| `model_v1_best.py` | causal feature routing and frozen model/configuration validation |
| `model_v1_best_config.json` | selected 12-model recipes, weight checksums and measured diagnostic results |

Requires `numpy` and `pyarrow`. Run:

```
python baseline.py --data-dir ./data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14
python predict.py  --data-dir ./data --date 2026-09-20 --out preds.parquet

python src/short_horizon/model_v1.py --data-dir ./data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14
```
