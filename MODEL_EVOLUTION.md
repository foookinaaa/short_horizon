# Results

How to reproduce: \
python = ">=3.13"
```bash
poetry install 
python src/short_horizon/model_v1.py --data-dir ./data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14
python src/short_horizon/predict.py  --data-dir ./data --date {YOUR DATE} --out preds.parquet
```

Training period: **2025-09-15–2026-07-14**. \
Validation period: **2026-07-15–2026-09-14** (62 days). \
The score is the mean daily Pearson correlation across four instruments and three horizons.
`SE` is the standard error of the daily correlations. 

| Stage | Model                                                     | Mean score | Gain over previous stage |
|---|-----------------------------------------------------------|---:|---:|
| Initial baseline | Linear OLS on own queue imbalance                         | 0.1838 | — |
| Second model | CatBoost                                                  | 0.230056 | +0.046256 |
| Final model | Target-specific CatBoost, LightGBM and neural/tree blends | **0.241599** | **+0.011543** |

## 1. Initial baseline

The original model used only the perpetual's best bid/ask quantity imbalance:

```text
imbalance = (bid_qty - ask_qty) / (bid_qty + ask_qty)
prediction = intercept + slope × imbalance
```

OLS fitted a separate intercept and slope for each instrument and horizon.

```text
instrument           horizon         slope     corr       SE  days
BTCUSDT_PERP         y_500ms     1.755e-05   0.1946   0.0059    62
BTCUSDT_PERP         y_2s        3.682e-05   0.2156   0.0049    62
BTCUSDT_PERP         y_8s        5.638e-05   0.1914   0.0043    62
ETHUSDT_PERP         y_500ms     2.420e-05   0.2004   0.0055    62
ETHUSDT_PERP         y_2s        4.363e-05   0.2019   0.0041    62
ETHUSDT_PERP         y_8s        5.837e-05   0.1583   0.0045    62
SOLUSDT_PERP         y_500ms     3.432e-05   0.1958   0.0053    62
SOLUSDT_PERP         y_2s        6.435e-05   0.2212   0.0051    62
SOLUSDT_PERP         y_8s        8.741e-05   0.1912   0.0057    62
1000PEPEUSDT_PERP    y_500ms     2.806e-05   0.1550   0.0035    62
1000PEPEUSDT_PERP    y_2s        5.161e-05   0.1617   0.0037    62
1000PEPEUSDT_PERP    y_8s        6.519e-05   0.1191   0.0037    62

score (mean over 12 cells): 0.1838
```

## 2. Updated CatBoost model

Trained 12 separate CatBoost regressors with target-specific features and parameters.
Its selected inputs included queue imbalance and Kalman residuals, microprice and depth,
trade flow and Hawkes activity, recent returns, volatility, and cross-market prices and imbalances.
Kalman state reset daily; rolling features used causal preceding-day history.

```text
instrument           horizon    fit_rows      corr        SE  days
BTCUSDT_PERP         y_500ms      499950  0.303005  0.004980    62
BTCUSDT_PERP         y_2s         499950  0.268838  0.005113    62
BTCUSDT_PERP         y_8s         499950  0.214623  0.005125    62
ETHUSDT_PERP         y_500ms      499950  0.279068  0.004888    62
ETHUSDT_PERP         y_2s         499950  0.237509  0.004529    62
ETHUSDT_PERP         y_8s         499950  0.173622  0.005221    62
SOLUSDT_PERP         y_500ms      499950  0.269512  0.005002    62
SOLUSDT_PERP         y_2s         499950  0.255672  0.005738    62
SOLUSDT_PERP         y_8s         499950  0.207082  0.006254    62
1000PEPEUSDT_PERP    y_500ms      499950  0.213372  0.003589    62
1000PEPEUSDT_PERP    y_2s         499950  0.199082  0.004615    62
1000PEPEUSDT_PERP    y_8s         499950  0.139285  0.004812    62

score (mean over 12 cells): 0.230056
```

## 3. Final model

Selects a model and feature set separately for each target.
It uses **74–154 features**, recent **90- or 180-day training windows**, and approximately
eight million sampled training rows per target. The 12 models comprise three CatBoost models,
five ordinary LightGBM models, two LightGBM models with training-day-normalized targets,
and two equal-weight CatBoost/MLP blends.

### Key selected feature families

- **Queue and book pressure:** own and peer imbalances, Kalman residuals, microprice offsets, depth buckets and depth changes.
- **Trade flow and activity:** aggressive buy/sell flow, VWAP gaps, Hawkes intensities and bursts, volatility and activity measures.
- **Cross-market signals:** fast peer order flow, short returns and imbalance changes, spot/perpetual basis with stablecoin conversion.
- **Timing and price moves:** quote, trade and move ages, spread in ticks, move direction/run and short-horizon move probabilities.
- **Adaptive forecasts:** fast and slow recursive linear forecasts for all three horizons, updated only after observed quote-return outcomes have matured.


```text
instrument           horizon    fit_rows      corr        SE  days
BTCUSDT_PERP         y_500ms     7999920  0.314627  0.004848    62
BTCUSDT_PERP         y_2s        7999920  0.274624  0.005291    62
BTCUSDT_PERP         y_8s        7999920  0.219937  0.005320    62
ETHUSDT_PERP         y_500ms     7999920  0.291732  0.005015    62
ETHUSDT_PERP         y_2s        7999920  0.244231  0.004607    62
ETHUSDT_PERP         y_8s        7999920  0.179539  0.005341    62
SOLUSDT_PERP         y_500ms     7999920  0.289548  0.004931    62
SOLUSDT_PERP         y_2s        7999920  0.267812  0.005597    62
SOLUSDT_PERP         y_8s        7999920  0.212488  0.006786    62
1000PEPEUSDT_PERP    y_500ms     7999920  0.236876  0.003697    62
1000PEPEUSDT_PERP    y_2s        7999920  0.214945  0.004987    62
1000PEPEUSDT_PERP    y_8s        7999920  0.152831  0.005257    62

score (mean over 12 cells): 0.241599
```
