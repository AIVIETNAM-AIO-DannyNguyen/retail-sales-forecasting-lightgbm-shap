# Retail Sales Forecasting with LightGBM, XGBoost & SHAP

A reproducible portfolio implementation of a 28-day-ahead daily retail revenue
forecasting problem. It compares tree-based regressors, uses time-aware validation,
checks feature leakage, and applies SHAP to the model selected on validation data.

> **Project provenance:** this is a refactored and critically reviewed portfolio
> adaptation of AIO Vietnam 2026 Project 3.2, *Sales Forecasting and Demand Prediction
> Using LightGBM and SHAP*. It is not an official AIO repository and should not be
> presented as entirely original research. The original course notebook is not included.
> See `data/README.md` before publishing any course-provided data.

## Problem

Forecast daily retail revenue for date `d` with a fixed horizon `H = 28` days.
At prediction time, the latest observed target value is therefore `revenue[d - 28]`.
Target-derived features must not use revenue from `d - 27` through `d`.

The supplied series spans 4 July 2012 to 31 December 2022. The source analysis reports
a structural decline around 2019, strong annual dependence, and a pronounced
right-skew in daily revenue.

## Key engineering decisions

- Parse mixed date formats (`yyyy-mm-dd`, `dd/mm/yyyy`) and optional midnight time.
- Remove thousands separators before numeric conversion.
- Deduplicate only when duplicate dates have identical revenue and COGS values;
  conflicting duplicates cause an explicit error rather than silent aggregation.
- Exclude same-day COGS from model inputs because it is not known at the forecast origin.
- Build lag and rolling features with an explicit 28-day information cutoff.
- Run a perturbation-based leakage probe at multiple points in the time series.
- Keep a 30-day gap between the last training date and the first validation/test date.
- Compare against simple lagged and seasonal-naive baselines.
- Use 2020 and 2021 validation windows for model selection; retain the 2019 window
  as a regime-shift diagnostic.
- Evaluate feature ablations on validation windows only.
- Freeze the model choice before evaluating the final July–December 2022 test window.
- Explain the validation-selected model with SHAP; do not select a model based on test scores.

## Repository structure

```text
retail-sales-forecasting-lightgbm-shap/
├── data/
│   ├── raw/                 # local input files; ignored by Git
│   ├── processed/           # regenerated clean/features files; ignored by Git
│   └── README.md
├── notebooks/
│   └── 01_retail_sales_forecasting.ipynb
├── src/retail_forecasting/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── modeling.py
│   ├── explain.py
│   └── pipeline.py
├── artifacts/               # generated metrics/predictions; ignored by Git
├── reports/figures/
├── run_pipeline.py
├── requirements.txt
└── README.md
```

## Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Put `sales.csv` and `promotions.csv` in `data/raw/`, then run from the repository root:

```bash
python run_pipeline.py
```

The pipeline writes cleaned data to `data/processed/` and metrics, predictions,
SHAP summaries, and generated plots to `artifacts/`. Run the lightweight checks with
`python -m pytest -q`.

## Evaluation protocol

The validation folds are:

| Fold | Train through | Validation window |
|---|---:|---:|
| Fold 1 (diagnostic) | 2019-05-31 | 2019-07-01 to 2019-12-31 |
| Fold 2 | 2020-05-31 | 2020-07-01 to 2020-12-31 |
| Fold 3 | 2021-05-31 | 2021-07-01 to 2021-12-31 |
| Final test | 2022-05-31 | 2022-07-01 to 2022-12-31 |

Model selection uses the mean WAPE on Fold 2 and Fold 3. Fold 1 is reported separately
because the source analysis identified it as an unusual regime-change period.
The final test window is only evaluated after the selected model is fixed. Each
row in the test window is interpreted as a rolling-origin 28-day-ahead forecast:
for later test dates, actual observations that would already have become available
by `d - 28` may enter the lag features. This is not a single forecast made once for
all six months from 1 July 2022.

## Metrics

- **WAPE**: sum of absolute errors divided by sum of actual revenue.
- **Bias**: relative difference between mean prediction and mean actual revenue.
  Negative values indicate under-forecasting.
- **R²**, **MAE**, and **RMSE** are reported as supplementary metrics.

The primary score is WAPE, but it must be read together with bias. A model can have
a reasonable WAPE while systematically under-forecasting.

## Results from the supplied local dataset

The refactored pipeline was executed on the supplied files with the fixed model
configurations in `src/retail_forecasting/modeling.py`:

| Result | Value |
|---|---:|
| Selected model (validation) | XGBoost |
| Mean validation WAPE (2020 and 2021 folds) | 0.2341 |
| Final test WAPE (1 Jul–31 Dec 2022) | 0.2081 |
| Final test R² | 0.6524 |
| Final test bias | -13.2% |
| Seasonal-naive test WAPE (`revenue[d-364]`) | 0.2941 |
| WAPE improvement vs seasonal-naive test baseline | 29.2% |

The model was selected on validation folds, and the seasonal-naive benchmark was
specified before the final test evaluation. The negative bias is important: the model
still under-forecasts on average, so WAPE alone would give an incomplete picture.
These numbers describe this dataset and backtest only; they are not a guarantee of
future performance. Re-run the pipeline to reproduce them before quoting them in a CV.

## Interpretation and limitations

SHAP values explain how the fitted model distributes a prediction relative to its
baseline. They describe model attribution, not causal effects of promotions, calendar
variables, or historical revenue.

Important limitations:

1. The final test window is one six-month historical period, not a live deployment.
2. Only two validation windows are used for model selection; more rolling-origin folds
   would improve confidence.
3. Hyperparameters are fixed rather than exhaustively optimized.
4. Promotion features assume the supplied promotion calendar was known in advance.
5. A 28-day-ahead forecast is a single-horizon supervised setup; operational use may
   require forecast-origin simulation and retraining policies.
6. Results depend on the source dataset and its data-generation/business context.

## Attribution

The project structure and implementation are a portfolio-oriented adaptation of
AIO Vietnam 2026 Project 3.2. The original course notebook and course data are not
redistributed in this repository. Confirm the applicable course terms before sharing
any source material or dataset publicly.

## Suggested CV wording

**Retail Sales Forecasting (AIO Project 3.2 adaptation)** — Built a 28-day-ahead
revenue forecasting workflow with leakage-aware lag/rolling features, time-based
validation, tree-model comparison, and SHAP interpretation. Refactored the source
analysis into reusable Python modules and tightened the evaluation protocol to keep
feature/model selection separate from the final test window.

A defensible CV bullet, if you have personally reviewed and can explain the work:

> Built a leakage-aware 28-day-ahead retail revenue forecasting pipeline; selected
> XGBoost using time-based validation and achieved 20.8% WAPE on a held-out 2022
> rolling-origin test window, improving on a seasonal-naive baseline (29.4% WAPE),
> while diagnosing a 13.2% negative forecast bias.

Only use these numbers if the data may be referenced under the applicable course terms
and you can reproduce and explain the full workflow in an interview.
