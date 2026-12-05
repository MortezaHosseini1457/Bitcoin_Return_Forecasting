# Bitcoin Short-Horizon Return Forecasting

### Financial Feature Engineering vs. Deep Learning

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Key Results at a Glance

| Historical holdout | Result |
| --- | --- |
| Forecast skill | LSTM improved squared error slightly in all four horizons. Its best R² against zero was **0.001115** at 60 minutes. |
| Statistical evidence | All eight LSTM contrasts against zero and the traditional champions had **Holm-adjusted p = 1.000**. |
| October sensitivity | Both pipelines underperformed zero in all four horizons. |
| Trading at base cost | LSTM placed **zero trades**. Traditional models placed **three** across the four horizon strategies. |

![Matched traditional and LSTM forecasts across validation, historical holdout and October](figures/final_predictive_performance.png)

## Table of Contents

[Data and protocol](#data-and-validation) · [Feature engineering](#feature-engineering--insights) · [LSTM](#raw-lstm-and-representation-learning) · [Forecast results](#comparative-forecasting-results) · [Trading](#economic-evaluation) · [Findings](#key-research-findings) · [Reproduce](#reproducibility) · [References](#references) · [License and disclaimer](#license-and-disclaimer)

## Executive Summary

Can traditional models and sequence learning predict Binance BTC/USDT spot log returns at 5, 15, 30 and 60 minutes well enough to trade? The study uses **613,440 five-minute UTC grid positions** from January 2021 through October 2026 and three nested sets of **17, 72 and 154 features**. It compares econometric models, linear regressions, tree ensembles and an LSTM against a zero-return forecast, using six expanding monthly validation folds and a six-month holdout.


## Research Pipeline

```mermaid
flowchart LR
    A["Binance spot candles"] --> B["Archive checks, UTC grid and forward returns"]
    B --> C["Traditional ML with feature sets A, B and C"]
    B --> D["LSTM with nine basic market fields"]
    C --> E["Purged walk-forward validation and locked models"]
    D --> E
    E --> F["Matched forecasts, HAC tests and Holm correction"]
    E --> G["Locked trading policies and cost sensitivity"]
```

## Data and validation

The January 2021–October 2026 Binance archive contains **613,440 five-minute UTC grid positions**, including **218 missing candles**. Five archived records failed close-time validation. Gaps remain missing and invalidate labels whose forward intervals cross them. The target is the log of the ratio of the close at the end of the horizon to the close at the decision candle. Predictors become available when the decision candle closes. [Binance public data](https://github.com/binance/binance-public-data)

| Stage | UTC dates |
| --- | --- |
| Development data start | 2021-01-01 |
| Expanding monthly validation | November 2025–April 2026 |
| Locked final holdout | May–October 2026 |
| Post-legacy sensitivity slice | October 2026 |

The forward log return uses prices $P_t$ and $P_{t+h}$, with $h$ measured in five-minute steps. The out-of-sample score uses the same evaluation timestamps $\mathcal{T}$ for the model and the zero forecast.

$$r_{t,h} = \log\left(\frac{P_{t+h}}{P_t}\right)$$

$$R^2_{\mathrm{OOS},0}=1-\frac{\sum_{t\in\mathcal{T}}(r_{t,h}-\widehat{r}_{t,h})^2}{\sum_{t\in\mathcal{T}}r_{t,h}^2}$$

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

## Traditional Forecast Results

R² measures squared error relative to zero return. Values below zero favor the baseline.

| Horizon | Validation-selected model | Set | Validation R² | Holdout R² | October R² | Holdout Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 5 min | XGBoost | C | 0.001069 | -0.000884 | -0.000225 | 1.000 |
| 15 min | CatBoost | B | 0.003713 | 0.000001 | -0.000420 | 1.000 |
| 30 min | Random Forest | B | 0.004808 | 0.000086 | -0.000190 | 1.000 |
| 60 min | LightGBM | C | 0.007047 | 0.000762 | -0.000308 | 1.000 |

No configuration in the 136-row pooled validation comparison had a positive improvement significant at 5% after Holm adjustment. The chosen 5-, 15- and 30-minute configurations posted positive R² in all six development folds. The 60-minute configuration did so in four folds. These counts describe the selected configurations and are subject to model selection on the same folds.

![Validation, holdout and post-legacy forecast skill, with a monthly validation heatmap](figures/forecast_skill_and_stability.png)

## Raw LSTM and Representation Learning

The selected unidirectional LSTM uses **72 five-minute time steps, 64 hidden units and one recurrent layer**. Its four-output head is part of a model with **19,460 trainable parameters**. Inputs derive from nine market fields with relative prices, close log returns and log activity. The archived fold masks, longest-horizon purge and a separate inner stopping set govern training. Six candidates were compared on the same December 2025 and March 2026 rows. The selected normalized MSE was **0.734743** versus **0.741041** for the highest-loss candidate. The 36- and 288-step variants scored 0.734799 and 0.735487, respectively. Neither doubling width nor adding a second recurrent layer improved the mean at 72 five-minute time steps. Fit histories span 8 to 30 epochs, with 11.6 minutes of cumulative recorded epoch time on the archived Tesla T4.

![Common-row architecture comparison and selected-model training curves](figures/final_architecture_and_training.png)

## Comparative Forecasting Results

Historical holdout rows are matched by UTC timestamp and target. The two benchmark columns use those same rows. The October subset is nested in the historical holdout.

| Horizon | Validation R2, LSTM / Traditional | Holdout R2, LSTM / Traditional | October R2, LSTM / Traditional |
| --- | ---: | ---: | ---: |
| 5 min | 0.000078 / 0.001069 | 0.000248 / -0.000884 | -0.000796 / -0.000225 |
| 15 min | 0.001431 / 0.003713 | 0.000259 / 0.000001 | -0.001043 / -0.000420 |
| 30 min | 0.000079 / 0.004808 | 0.000719 / 0.000086 | -0.002370 / -0.000190 |
| 60 min | 0.001302 / 0.007047 | 0.001115 / 0.000762 | -0.003768 / -0.000308 |

Directional accuracy is N/A for the zero forecast because it issues no directional signal. All eight historical holdout tests comparing LSTM with its two benchmarks had Holm-adjusted p = 1.000. The architecture selection months are included in pooled validation and marked in the fold chart. The final notebook also reports validation metrics excluding both months. [Comparative metrics](results_summary/final_comparative_forecasts.csv) · [HAC tests](results_summary/final_hac_tests.csv) · [Training history summary](results_summary/final_training.csv)

## Feature Engineering vs. Representation Learning

The A/B/C paired fold results above show small, mixed incremental effects. The raw LSTM improved the historical holdout point estimates across horizons, while the traditional champions led on pooled validation and in October. This compares pipelines with different inputs, learners and selection procedures. [Monthly stability](figures/final_walk_forward_stability.png) · [Feature comparison](figures/final_feature_engineering_comparison.png)

## Market Regime Analysis

These holdout results are exploratory and the observable regime subsets overlap. At 60 minutes, R² was **+0.001738** in high volatility and **+0.000213** in low volatility. The 5-minute model moved from **−0.001961** to **+0.000232** across the same groups. At 60 minutes, R² was **+0.002050** in bear periods and **−0.000629** in bull periods. Trending windows favored the 60-minute model (**+0.003528**) while the 5-minute model fell below zero (**−0.003025**). All four horizons had small positive point estimates in mean-reverting windows, ranging from **+0.000497 to +0.000841**. The subgroups do not establish persistent regime-specific skill. [Regime metrics and sample counts](results_summary/market_regimes.csv)

![Holdout skill by observable regime and realized returns by validation-defined forecast bin](figures/regimes_and_forecast_tails.png)

The matched comparison reports sample counts and results for both pipelines in the same regime subsets. Regime membership overlaps. Forecast bins use validation-defined edges and summarize realized returns in the historical holdout. [Matched regime results](results_summary/final_regimes.csv) · [Forecast bins](results_summary/final_quantiles.csv)

![Matched regime differences and forecast-quantile outcomes](figures/final_regimes_and_quantiles.png)

## Economic Evaluation

The long/flat simulation uses locked validation thresholds, delayed entry at the open of candle t+2 and a single concurrent position. The base cost is 12 basis points per side. The target is a close-to-close return, so its forecast score and simulated trade return measure different things.

| Horizon | Traditional trades | Traditional net return | LSTM trades | LSTM net return |
| --- | ---: | ---: | ---: | ---: |
| 5 min | 0 | 0.000% | 0 | 0.000% |
| 15 min | 0 | 0.000% | 0 | 0.000% |
| 30 min | 1 | 1.892% | 0 | 0.000% |
| 60 min | 2 | 0.365% | 0 | 0.000% |

Buy and hold returned **+1.350%** at base costs. The 60-minute strategy returned **−0.116%** at twice the base cost. No model strategy traded in the October slice. The single 30-minute trade and two 60-minute trades provide too little evidence to infer repeatable alpha.

![Net returns across costs and holdout equity at base costs](figures/trading_costs_and_equity.png)

The LSTM produced zero trades in every archived cost scenario. Its validation-selected thresholds were 20 bp at 5 and 15 minutes and 40 bp at 30 and 60 minutes. The archived holdout forecasts stayed below these thresholds, so reducing the simulated fee without changing the locked rule did not generate entries. [Threshold evidence](results_summary/final_threshold_crossings.csv) · [Both pipelines and cost scenarios](results_summary/final_economic_evaluation.csv)

![Comparative transaction cost sensitivity and equity](figures/final_trading_and_equity.png)

## Key Research Findings

- LSTM led numerically on the historical holdout. Traditional champions led at all horizons in pooled validation and in October. The measured ranking varied by period.
- Adding econometric features produced mixed median changes across horizons in the paired A/B/C comparison.
- Forecast skill, statistical significance and trading outcomes answer different questions. The observed loss reductions did not survive multiple-testing correction, and the locked LSTM never reached its entry thresholds.

## Reproducibility

**View the published results.** GitHub renders the executed final analysis, figures and summary CSVs. These files are sufficient to inspect the published comparisons.

**Rebuild the analysis.** The extracted local archives supply the row-level predictions, targets and backtests used by the CPU notebook.


The linked [summary CSVs](results_summary/) are compact extracts from the archived Parquet tables. They contain forecast metrics, fold results, feature diagnostics, regimes and transaction-cost scenarios. The forecast, feature-set and diagnostics summaries use the same aggregation rules as the analysis notebook. The full archive is required only to rerun the analysis or inspect row-level results.

1. Install the analysis environment with `python -m pip install -r requirements.txt`.
2. Place the extracted FULL_MODE archive at `BTC_FULL_MODE/` beside this README. It must contain `manifest.json`, `protocol.json` and `tables/`. To use a different local path, set the `BTC_ARCHIVE_ROOT` environment variable before launching Jupyter. The analysis can also read the nested supplement in the supplied archive layout, or a separately extracted matching supplement selected with `BTC_SUPPLEMENT_ROOT`.
3. Launch `jupyter lab` from the repository root and run [Bitcoin_Return_Forecasting_Analysis.ipynb](Bitcoin_Return_Forecasting_Analysis.ipynb). The analysis reads saved results and regenerates the figures without fitting models. Set `BTC_FIGURE_DIR` to direct regenerated charts elsewhere.
4. Run [the final comparative notebook](Bitcoin_Return_Forecasting_Final_Analysis.ipynb) on CPU with both extracted archives. Keep the matching Supplement under BTC_FULL_MODE. Place the LSTM run under Bitcoin_LSTM_Research or set BTC_LSTM_ROOT to the run directory containing manifest.json. The notebook verifies hashes, reconciles archived predictions and regenerates final figures and tables.
5. To reproduce the expensive original run in Colab, use [Bitcoin_Return_Forecasting_Traditional_Models.ipynb](Bitcoin_Return_Forecasting_Traditional_Models.ipynb). It includes its own model dependencies. For the archived date window, set `AS_OF_UTC` to `2026-12-03`. The archive protocol records the original package versions, seed and split configuration. Binance can revise its historical archives.

SHA-256 checks matched all 1,318 entries in the traditional archive, 502 in the Supplement and 73 in the LSTM run. The downloaded LSTM ZIP passed CRC verification. The CPU analysis also checked the integrity of all 17 LSTM checkpoint containers without deserializing weights. The analysis also checked all 28 saved horizon-by-fold memberships and reproduced the locked holdout R² values from the saved predictions. The supplement retains the existing backtest replay and training-only preprocessing reconstructions. The executed notebook and full research artifacts stay local, including raw data, feature matrices, predictions, checkpoints, archived model objects and ZIP files.

### Reproduce LSTM training in Colab

1. Open the LSTM notebook in Google Colab and select a GPU runtime.
2. Extract the traditional FULL_MODE archive to Google Drive. Set ARCHIVE_ROOT to the directory containing protocol.json, manifest.json, tables/ and source/results/. Set OUTPUT_ROOT to a writable Drive location.
3. Run all cells. The notebook installs its dependencies, mounts Drive, verifies the archive, benchmarks the GPU and chooses a batch size. Check the estimated time before the fitting cells run.
4. Keep the same archive, settings and output path to resume. Completed fits are reused. An interrupted epoch restarts from the last checkpoint. The final Drive directory holds model checkpoints, forecasts, summary tables and a verified ZIP.

## Limitations

The study is limited to one asset and venue, overlapping returns, dependent validation windows and a short post-legacy slice. Model and threshold selection can favor noise, and the published HAC results depend on the chosen bandwidth. The protocol is designed to control temporal leakage, and the archive checks test split consistency. They do not establish that the wider research process avoided all selection bias. The backtest uses price and cost proxies, with no order-book or fill model. Regime, forecast-tail and attribution analyses are exploratory.

## Repository Structure

- [Traditional model training](Bitcoin_Return_Forecasting_Traditional_Models.ipynb)
- [Traditional results analysis](Bitcoin_Return_Forecasting_Analysis.ipynb)
- [Raw LSTM training](Bitcoin_Return_Forecasting_LSTM.ipynb)
- [Executed final CPU analysis](Bitcoin_Return_Forecasting_Final_Analysis.ipynb)
- [Figures](figures/) and [compact tables](results_summary/)

## Conclusion

Small numerical gains for LSTM in the historical sample did not translate into statistically reliable or repeatable economic gains. The study has yet to evaluate either locked pipeline on a genuinely unseen period.

## References

- Hochreiter and Schmidhuber (1997). *Long Short-Term Memory*. [Neural Computation](https://doi.org/10.1162/neco.1997.9.8.1735)
- Bollerslev (1986). *Generalized Autoregressive Conditional Heteroskedasticity*. [Journal of Econometrics](https://doi.org/10.1016/0304-4076(86)90063-1)
- Diebold and Mariano (1995). *Comparing Predictive Accuracy*. [Journal of Business & Economic Statistics](https://doi.org/10.1080/07350015.1995.10524599)
- Holm (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. [Scandinavian Journal of Statistics](https://doi.org/10.2307/4615733)

## License and Disclaimer

Project code and associated original documentation are released under the [MIT License](LICENSE). Market data and third-party resources are governed by their respective terms. Citation metadata is provided in [CITATION.cff](CITATION.cff).

This project is for research and education. It does not provide investment advice.
