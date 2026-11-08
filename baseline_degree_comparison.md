# Cubic versus fifth-power baseline

Both models fit clipped targets with ordinary least squares, separately for all four instruments and three horizons. Features are `[1, x, x³]` (degree 3) or `[1, x, x³, x⁵]` (degree 5), where `x` is top-of-book quantity imbalance.

Training reads one day at a time. Scores are mean daily Pearson correlations, then averaged equally across the 12 instrument–horizon combinations. Each comparison uses the same dates, aligned rows, clipping limits, finite-value filters, and 10,000-pair daily cutoff. Actual fitted predictions are scored.

## Overall results

| Split | Training dates | Validation dates | Cubic | Fifth power | Difference (fifth − cubic) |
|---|---|---|---:|---:|---:|
| Original | 2025-09-15–2026-07-14 | 2026-07-15–2026-09-14 | 0.190998 | 0.192205 | +0.001207 |
| Earlier | 2025-09-15–2026-05-14 | 2026-05-15–2026-07-14 | 0.203026 | 0.203791 | +0.000765 |

## Original split: all instrument–horizon results

| Instrument | Horizon | Days | Cubic | Fifth power | Difference |
|---|---|---:|---:|---:|---:|
| BTCUSDT_PERP | y_500ms | 62 | 0.214262 | 0.219998 | +0.005736 |
| BTCUSDT_PERP | y_2s | 62 | 0.225809 | 0.227715 | +0.001906 |
| BTCUSDT_PERP | y_8s | 62 | 0.195519 | 0.195904 | +0.000385 |
| ETHUSDT_PERP | y_500ms | 62 | 0.215476 | 0.218783 | +0.003307 |
| ETHUSDT_PERP | y_2s | 62 | 0.209388 | 0.210298 | +0.000910 |
| ETHUSDT_PERP | y_8s | 62 | 0.161444 | 0.161621 | +0.000177 |
| SOLUSDT_PERP | y_500ms | 62 | 0.208588 | 0.209205 | +0.000617 |
| SOLUSDT_PERP | y_2s | 62 | 0.226092 | 0.226016 | -0.000076 |
| SOLUSDT_PERP | y_8s | 62 | 0.192332 | 0.192349 | +0.000017 |
| 1000PEPEUSDT_PERP | y_500ms | 62 | 0.158689 | 0.159694 | +0.001005 |
| 1000PEPEUSDT_PERP | y_2s | 62 | 0.164056 | 0.164467 | +0.000411 |
| 1000PEPEUSDT_PERP | y_8s | 62 | 0.120327 | 0.120406 | +0.000079 |

## Earlier split: all instrument–horizon results

| Instrument | Horizon | Days | Cubic | Fifth power | Difference |
|---|---|---:|---:|---:|---:|
| BTCUSDT_PERP | y_500ms | 61 | 0.239732 | 0.243145 | +0.003413 |
| BTCUSDT_PERP | y_2s | 61 | 0.232577 | 0.233523 | +0.000946 |
| BTCUSDT_PERP | y_8s | 61 | 0.176721 | 0.176873 | +0.000152 |
| ETHUSDT_PERP | y_500ms | 61 | 0.238147 | 0.239772 | +0.001625 |
| ETHUSDT_PERP | y_2s | 61 | 0.213549 | 0.213799 | +0.000250 |
| ETHUSDT_PERP | y_8s | 61 | 0.148522 | 0.148559 | +0.000037 |
| SOLUSDT_PERP | y_500ms | 61 | 0.238049 | 0.239265 | +0.001216 |
| SOLUSDT_PERP | y_2s | 61 | 0.236918 | 0.237052 | +0.000134 |
| SOLUSDT_PERP | y_8s | 61 | 0.174937 | 0.174937 | +0.000000 |
| 1000PEPEUSDT_PERP | y_500ms | 61 | 0.203713 | 0.204649 | +0.000936 |
| 1000PEPEUSDT_PERP | y_2s | 61 | 0.199031 | 0.199406 | +0.000375 |
| 1000PEPEUSDT_PERP | y_8s | 61 | 0.134418 | 0.134512 | +0.000094 |

## Interpretation

- Original: the fifth-power model improves the overall score by 0.001207; 11/12 cells improve and 1/12 decline at the displayed precision.
- Earlier: the fifth-power model improves the overall score by 0.000765; 11/12 cells improve and 0/12 decline at the displayed precision.
- Degree 3 reproduces the previous original-split score of approximately **0.1910**.
- These are observed differences, not a statistical significance claim. Both periods have been explored in EDA and the original validation period has already informed model choices.
- Both models use the supplied `meta/target_clip.parquet`. Those thresholds were estimated on the original training period, which includes the earlier split’s validation dates. The earlier split checks chronological separation of model fitting while retaining fixed competition preprocessing; it is not an independent check of all preprocessing.
- Correlations and aggregate scores are captured from CLI output at six decimal places; differences use those displayed values.
- `predict.py` and its linear model coefficients are unchanged. No final train-plus-validation refit was performed.

## Reproduce

```bash
python src/short_horizon/baseline.py --data-dir ./data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14 --degree 3
python src/short_horizon/baseline.py --data-dir ./data --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14 --degree 5
python src/short_horizon/baseline.py --data-dir ./data --train 2025-09-15 2026-05-14 --valid 2026-05-15 2026-07-14 --degree 3
python src/short_horizon/baseline.py --data-dir ./data --train 2025-09-15 2026-05-14 --valid 2026-05-15 2026-07-14 --degree 5
```

Degree 5 is now the CLI default; pass `--degree 3` to retain cubic behavior.

Tests: `python -m unittest discover -s tests -v`.
