# Bitcoin Short-Horizon Return Forecasting

A study of whether traditional econometric and machine-learning models can forecast Binance BTC/USDT spot log returns at 5, 15, 30 and 60 minutes. The primary benchmark is a forecast of zero return.

**The completed run finds no statistically reliable improvement over zero and does not establish tradable alpha.** Several locked models achieve small positive holdout point estimates. All four underperform zero in the October 2026 sensitivity slice, and positive simulated trading returns come from very few trades.

## Data and validation

The January 2021–October 2026 Binance archive contains **613,440 five-minute UTC grid positions**, including **218 missing candles**. Five archived records failed close-time validation. Gaps remain missing and invalidate labels whose forward intervals cross them. The target is the log of the ratio of the close at the end of the horizon to the close at the decision candle. Predictors become available when the decision candle closes. [Binance public data](https://github.com/binance/binance-public-data)

| Stage | UTC dates |
| --- | --- |
| Development data start | 2021-01-01 |
| Expanding monthly validation | November 2025–April 2026 |
| Locked final holdout | May–October 2026 |
| Post-legacy sensitivity slice | October 2026 |

The walk-forward protocol uses horizon-specific label purging and a time buffer. Imputation and scaling are fitted on training rows. Where used, booster early stopping uses a separate purged tail of training. Model family, feature set, limited hyperparameter tuning and trading thresholds are selected using development results. The primary tests use squared-loss differentials, Bartlett HAC covariance and Holm adjustment. The original classification experiment already covered dates through September 2026, so most of the final holdout overlaps dates previously examined.

## Features and models

| Set | Features | Content |
| --- | ---: | --- |
| A | 17 | Recent returns, volatility and activity |
| B | 72 | A plus financial, volatility, liquidity, trade-flow and calendar signals |
| C | 154 | B plus stationarity, fractional differencing, Kalman, spectral, wavelet, ARIMA, GARCH, HAR-RV, Hurst and regime features |

The baseline family includes zero, historical mean and rolling mean. The model grid includes AR, ARIMA and ARX, unregularized and regularized linear regressions, Random Forest, XGBoost, LightGBM and CatBoost. The analysis holds models and folds fixed when comparing A, B and C. It also examines rank IC, mutual information, redundancy, block permutation importance, stored SHAP values and feature-group ablation.

## Forecast results

R² measures squared error relative to zero return. Values below zero favor the baseline.

| Horizon | Validation-selected model | Set | Validation R² | Holdout R² | October R² | Holdout Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 5 min | XGBoost | C | 0.001069 | -0.000884 | -0.000225 | 1.000 |
| 15 min | CatBoost | B | 0.003713 | 0.000001 | -0.000420 | 1.000 |
| 30 min | Random Forest | B | 0.004808 | 0.000086 | -0.000190 | 1.000 |
| 60 min | LightGBM | C | 0.007047 | 0.000762 | -0.000308 | 1.000 |

No configuration in the 136-row pooled validation comparison had a positive improvement significant at 5% after Holm adjustment. The chosen 5-, 15- and 30-minute configurations posted positive R² in all six development folds. The 60-minute configuration did so in four folds. These counts describe the selected configurations and are subject to model selection on the same folds.

![Validation, holdout and post-legacy forecast skill, with a monthly validation heatmap](figures/forecast_skill_and_stability.png)

Adding B to A improved the median matched fold R² at 5, 15 and 30 minutes and reduced it at 60 minutes. Adding C to B reversed that pattern at 5 and 15 minutes and improved it at 30 and 60 minutes. This comparison is descriptive. SHAP and block permutation results come from the development XGBoost fit at 15 minutes. Their attribution rankings describe different quantities and do not establish causal feature effects. See the [matched feature comparison](figures/feature_set_comparison.png), [feature attribution and ablation](figures/feature_attribution_and_ablation.png), [redundancy matrix](figures/feature_redundancy.png) and [regime and forecast-tail analysis](figures/regimes_and_forecast_tails.png).

## Backtest results

The long/flat simulation uses locked validation thresholds, delayed entry at the open of candle t+2 and a single concurrent position. The base cost is 12 basis points per side. The target is a close-to-close return, so its forecast score and simulated trade return measure different things.

| Holdout horizon | Model trades | Model net return at base cost |
| --- | ---: | ---: |
| 5 min | 0 | 0.000% |
| 15 min | 0 | 0.000% |
| 30 min | 1 | +1.892% |
| 60 min | 2 | +0.365% |

Buy and hold returned **+1.350%** at base costs. The 60-minute strategy returned **−0.116%** at twice the base cost. No model strategy traded in the October slice. The single 30-minute trade and two 60-minute trades provide too little evidence to infer repeatable alpha.

![Net returns across costs and holdout equity at base costs](figures/trading_costs_and_equity.png)

## Reproduce the analysis

1. Install the analysis environment with `python -m pip install -r requirements.txt`.
2. Place the extracted FULL_MODE archive at `BTC_FULL_MODE/` beside this README. It must contain `manifest.json`, `protocol.json` and `tables/`. To use a different local path, set the `BTC_ARCHIVE_ROOT` environment variable before launching Jupyter. The analysis can also read the nested supplement in the supplied archive layout, or a separately extracted matching supplement selected with `BTC_SUPPLEMENT_ROOT`.
3. Launch `jupyter lab` from the repository root and run [Bitcoin_Return_Forecasting_Analysis.ipynb](Bitcoin_Return_Forecasting_Analysis.ipynb). The analysis reads saved results and regenerates the figures without fitting models. Set `BTC_FIGURE_DIR` to direct regenerated charts elsewhere.
4. To reproduce the expensive original run in Colab, use [Bitcoin_Return_Forecasting_Traditional_Models.ipynb](Bitcoin_Return_Forecasting_Traditional_Models.ipynb). It includes its own model dependencies. For the archived date window, set `AS_OF_UTC` to `2026-12-03`. The archive protocol records the original package versions, seed and split configuration. Binance can revise its historical archives.

The artifact inventory recorded 1,318 files in the main manifest and 502 in the supplement. Their SHA-256 digests matched the extracted files. The three local ZIP containers passed CRC checks. The analysis also checked all 28 saved horizon-by-fold memberships and reproduced the locked holdout R² values from the saved predictions. The supplement retains the existing backtest replay and training-only preprocessing reconstructions. The executed notebook and full research artifacts stay local, including raw data, feature matrices, predictions, checkpoints, archived model objects and ZIP files.

## Limitations and future comparisons

The study is limited to one asset and venue, overlapping returns, dependent validation windows and a short post-legacy slice. Model and threshold selection can favor noise, and the published HAC results depend on the chosen bandwidth. The protocol is designed to control temporal leakage, and the archive checks test split consistency. They do not establish that the wider research process avoided all selection bias. The backtest uses price and cost proxies, with no order-book or fill model. Regime, forecast-tail and attribution analyses are exploratory.

A future LSTM study can reuse the saved UTC index, horizon columns, predictor-readiness mask and exact `rows_<horizon>_<fold>.parquet` membership. Compare on matched rows, preserve purging, use training-only transformations, and report any extra sequence warm-up exclusions. Reserve a new evaluation window before selecting an architecture.
