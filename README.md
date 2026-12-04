# Bitcoin Short-Horizon Return Forecasting

## Executive Summary

Can traditional models predict Binance BTC/USDT spot log returns at 5, 15, 30 and 60 minutes well enough to trade? The study uses **613,440 five-minute UTC grid positions** from January 2021 through October 2026 and three nested sets of **17, 72 and 154 features**. It compares econometric models, linear regressions and tree ensembles against a zero-return forecast, using six expanding monthly validation folds and a six-month holdout.

**The run found no statistically reliable improvement over zero and no convincing evidence of tradable alpha.** The largest locked holdout gain was an R² of **0.000762** at 60 minutes, equivalent to a **0.076% reduction in squared error** versus zero.

## Research Pipeline

```mermaid
flowchart LR
    A["Binance spot candles"] --> B["Archive checks and UTC grid"]
    B --> C["Causal features A, B and C<br/>Four forward-return targets"]
    C --> D["Purged walk-forward validation<br/>Training-only preprocessing"]
    D --> E["Lock model, features and entry threshold"]
    E --> F["Holdout forecast scoring<br/>HAC tests and Holm correction"]
    E --> G["Delayed long/flat backtest<br/>Costs and benchmarks"]
```

## Data and validation

The January 2021–October 2026 Binance archive contains **613,440 five-minute UTC grid positions**, including **218 missing candles**. Five archived records failed close-time validation. Gaps remain missing and invalidate labels whose forward intervals cross them. The target is the log of the ratio of the close at the end of the horizon to the close at the decision candle. Predictors become available when the decision candle closes. [Binance public data](https://github.com/binance/binance-public-data)

| Stage | UTC dates |
| --- | --- |
| Development data start | 2021-01-01 |
| Expanding monthly validation | November 2025–April 2026 |
| Locked final holdout | May–October 2026 |
| Post-legacy sensitivity slice | October 2026 |

The walk-forward protocol uses horizon-specific label purging and a time buffer. Imputation and scaling are fitted on training rows. Where used, booster early stopping uses a separate purged tail of training. Model family, feature set, limited hyperparameter tuning and trading thresholds are selected using development results. The primary tests use squared-loss differentials, Bartlett HAC covariance and Holm adjustment. The original classification experiment already covered dates through September 2026, so most of the final holdout overlaps dates previously examined.

## Feature Engineering & Insights

| Set | Features | Content |
| --- | ---: | --- |
| A | 17 | Recent returns, volatility and activity |
| B | 72 | A plus financial, volatility, liquidity, trade-flow and calendar signals |
| C | 154 | B plus stationarity, fractional differencing, Kalman, spectral, wavelet, ARIMA, GARCH, HAR-RV, Hurst and regime features |

The baseline family includes zero, historical mean and rolling mean. The model grid includes AR, ARIMA and ARX, unregularized and regularized linear regressions, Random Forest, XGBoost, LightGBM and CatBoost. The matched comparison holds model, horizon and fold fixed at base hyperparameters. Across 54 model-fold pairs per horizon, adding B to A changed median R² by **+0.000031, +0.000255, +0.000258 and −0.000019** at 5, 15, 30 and 60 minutes. Adding the econometric features in C to B changed it by **−0.000047, −0.000274, +0.000011 and +0.000144**. The incremental value was small and varied by horizon. [Matched feature-set results](results_summary/feature_set_comparison.csv) · [Comparison chart](figures/feature_set_comparison.png)

- **Predictive association and stability.** The 12-bar SMA distance had a median training-fold rank IC of **−0.0572** at 15 minutes. Its median share of months with positive IC was **0%**, with median monthly IC dispersion of **0.0281** across expanding training folds. At 5 minutes, ATR led the median mutual-information ranking (**0.1619**) but its median rank IC was **+0.0013**. The measures capture different relationships, and overlapping development samples limit what these rankings establish. [IC and mutual-information shortlist](results_summary/feature_diagnostics_shortlist.csv)
- **Redundancy.** In the development shortlist, the ARIMA log-realized-volatility forecast and medium-scale HAR input had Pearson **r = 0.99998**. Parkinson and Rogers–Satchell volatility had **r = 0.99203**. [High-correlation pairs](results_summary/feature_redundancy.csv) · [Correlation chart](figures/feature_redundancy.png)
- **Attribution and ablation.** In the 600-row SHAP sample from the 15-minute development XGBoost fit, upside volatility, the lower-tail return quantile and downside volatility ranked highest by mean absolute SHAP. The largest block permutation MSE increase came from the six-bar log return (**7.92 × 10⁻¹⁰**), followed by Kalman slope (**6.94 × 10⁻¹⁰**). In fixed Ridge C ablations, dropping GARCH raised 60-minute RMSE by **6.84 × 10⁻⁷**, while dropping spectral and wavelet features reduced it by **8.82 × 10⁻⁷**. These are exploratory, fit-specific comparisons. [Attribution shortlist](results_summary/feature_attribution_shortlist.csv) · [Group ablation results](results_summary/feature_group_ablation.csv)

![Saved SHAP attribution, block permutation importance and Ridge feature-group ablation](figures/feature_attribution_and_ablation.png)

## Key Research Findings

R² measures squared error relative to zero return. Values below zero favor the baseline.

| Horizon | Validation-selected model | Set | Validation R² | Holdout R² | October R² | Holdout Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 5 min | XGBoost | C | 0.001069 | -0.000884 | -0.000225 | 1.000 |
| 15 min | CatBoost | B | 0.003713 | 0.000001 | -0.000420 | 1.000 |
| 30 min | Random Forest | B | 0.004808 | 0.000086 | -0.000190 | 1.000 |
| 60 min | LightGBM | C | 0.007047 | 0.000762 | -0.000308 | 1.000 |

No configuration in the 136-row pooled validation comparison had a positive improvement significant at 5% after Holm adjustment. The chosen 5-, 15- and 30-minute configurations posted positive R² in all six development folds. The 60-minute configuration did so in four folds. These counts describe the selected configurations and are subject to model selection on the same folds.

![Validation, holdout and post-legacy forecast skill, with a monthly validation heatmap](figures/forecast_skill_and_stability.png)

## Market Regime Analysis

These holdout results are exploratory and the observable regime subsets overlap. At 60 minutes, R² was **+0.001738** in high volatility and **+0.000213** in low volatility. The 5-minute model moved from **−0.001961** to **+0.000232** across the same groups. At 60 minutes, R² was **+0.002050** in bear periods and **−0.000629** in bull periods. Trending windows favored the 60-minute model (**+0.003528**) while the 5-minute model fell below zero (**−0.003025**). All four horizons had small positive point estimates in mean-reverting windows, ranging from **+0.000497 to +0.000841**. The subgroups do not establish persistent regime-specific skill. [Regime metrics and sample counts](results_summary/market_regimes.csv)

![Holdout skill by observable regime and realized returns by validation-defined forecast bin](figures/regimes_and_forecast_tails.png)

## Economic Evaluation

The long/flat simulation uses locked validation thresholds, delayed entry at the open of candle t+2 and a single concurrent position. The base cost is 12 basis points per side. The target is a close-to-close return, so its forecast score and simulated trade return measure different things.

| Holdout horizon | Model trades | Model net return at base cost |
| --- | ---: | ---: |
| 5 min | 0 | 0.000% |
| 15 min | 0 | 0.000% |
| 30 min | 1 | +1.892% |
| 60 min | 2 | +0.365% |

Buy and hold returned **+1.350%** at base costs. The 60-minute strategy returned **−0.116%** at twice the base cost. No model strategy traded in the October slice. The single 30-minute trade and two 60-minute trades provide too little evidence to infer repeatable alpha.

![Net returns across costs and holdout equity at base costs](figures/trading_costs_and_equity.png)

## Reproducibility

The linked [summary CSVs](results_summary/) are compact extracts from the archived Parquet tables. They contain forecast metrics, fold results, feature diagnostics, regimes and transaction-cost scenarios. The forecast, feature-set and diagnostics summaries use the same aggregation rules as the analysis notebook. The full archive is required only to rerun the analysis or inspect row-level results.

1. Install the analysis environment with `python -m pip install -r requirements.txt`.
2. Place the extracted FULL_MODE archive at `BTC_FULL_MODE/` beside this README. It must contain `manifest.json`, `protocol.json` and `tables/`. To use a different local path, set the `BTC_ARCHIVE_ROOT` environment variable before launching Jupyter. The analysis can also read the nested supplement in the supplied archive layout, or a separately extracted matching supplement selected with `BTC_SUPPLEMENT_ROOT`.
3. Launch `jupyter lab` from the repository root and run [Bitcoin_Return_Forecasting_Analysis.ipynb](Bitcoin_Return_Forecasting_Analysis.ipynb). The analysis reads saved results and regenerates the figures without fitting models. Set `BTC_FIGURE_DIR` to direct regenerated charts elsewhere.
4. To reproduce the expensive original run in Colab, use [Bitcoin_Return_Forecasting_Traditional_Models.ipynb](Bitcoin_Return_Forecasting_Traditional_Models.ipynb). It includes its own model dependencies. For the archived date window, set `AS_OF_UTC` to `2026-12-03`. The archive protocol records the original package versions, seed and split configuration. Binance can revise its historical archives.

The artifact inventory recorded 1,318 files in the main manifest and 502 in the supplement. Their SHA-256 digests matched the extracted files. The three local ZIP containers passed CRC checks. The analysis also checked all 28 saved horizon-by-fold memberships and reproduced the locked holdout R² values from the saved predictions. The supplement retains the existing backtest replay and training-only preprocessing reconstructions. The executed notebook and full research artifacts stay local, including raw data, feature matrices, predictions, checkpoints, archived model objects and ZIP files.

## Limitations

The study is limited to one asset and venue, overlapping returns, dependent validation windows and a short post-legacy slice. Model and threshold selection can favor noise, and the published HAC results depend on the chosen bandwidth. The protocol is designed to control temporal leakage, and the archive checks test split consistency. They do not establish that the wider research process avoided all selection bias. The backtest uses price and cost proxies, with no order-book or fill model. Regime, forecast-tail and attribution analyses are exploratory.

## Next Step

Train an LSTM on basic market data with minimal preprocessing. Compare it with the traditional models and the zero-return baseline using the same four targets, matched evaluation rows and purged fold protocol. Fit transformations on training data and document any sequence warm-up exclusions.
