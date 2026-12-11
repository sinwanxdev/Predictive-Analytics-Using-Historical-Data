# Predictive Analytics Using Historical Data

A Python pipeline that cleans an imperfect monthly sales time series, explores trend and seasonality, compares three forecasting models using hold-out and rolling-origin cross-validation, and generates a 12-month forecast with an 80% prediction interval.

## Features

- **Data cleaning & preprocessing:** Removes duplicate months, sorts chronologically, flags outliers relative to a centered 5-month rolling median (`ratio > 2` or `ratio < 0.4`), linearly interpolates missing values and outliers, and writes `cleaning_log.txt`.
- **Exploratory analysis:** Computes a centered 12-month moving-average trend and a monthly seasonal index.
- **Model comparison:** Fits and evaluates three forecasting approaches over a 12-month horizon:
  - **Seasonal Naive (baseline):** Same month last year scaled by average year-over-year growth.
  - **Linear Trend + Seasonality:** Log-transformed linear regression with a time trend, monthly dummy variables, and a 2020 shock indicator (`2020-03` to `2020-08`).
  - **Gradient Boosting (lags):** `GradientBoostingRegressor` trained on lag features (1, 2, 3, and 12 months), rolling means (3- and 12-month), sine/cosine month encodings, and a time index, producing recursive multi-step forecasts.
- **Time-series validation:** Evaluates models on a 12-month hold-out split and 3-fold rolling-origin cross-validation (no random shuffling), selecting the model with the lowest mean CV MAPE.
- **Forecasting & visualisation:** Refits the selected model on the full cleaned series to forecast the next 12 months with an 80% interval derived from hold-out residual spread, exporting CSV tables and PNG charts.
- **Synthetic dataset generator:** Optional `generate_data.py` script produces a seeded 8-year monthly sales dataset (`2018-01` to `2025-12`) with missing values, outliers, duplicates, unsorted rows, and a 2020 dip.

## Tech Stack

- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`

## Prerequisites

- Python 3.x and `pip`

## Installation

```bash
git clone https://github.com/sinwanxdev/Predictive-Analytics-Using-Historical-Data.git
cd Predictive-Analytics-Using-Historical-Data
pip install -r requirements.txt
```

## Configuration

`forecast.py` reads `raw_sales_history.csv` from the current working directory. To use your own dataset, replace `raw_sales_history.csv` with a CSV containing two columns:

```csv
month,sales
2018-01-01,352481.0
```

## Usage

```bash
# Optional: regenerate the synthetic raw_sales_history.csv (seeded with default_rng(11))
python generate_data.py

# Run the full pipeline (clean -> explore -> model -> evaluate -> forecast)
python forecast.py
```

Running `forecast.py` generates or overwrites `clean_sales_history.csv`, `cleaning_log.txt`, `model_comparison.csv`, `forecast_2026.csv`, and the four PNG charts in the working directory.

## Model Evaluation & Forecast Results

Evaluation outputs from the included dataset (`model_comparison.csv`):

| Model | Hold-out MAE | Hold-out RMSE | Hold-out MAPE (%) | CV MAPE – 3 folds (%) |
|---|---:|---:|---:|---:|
| Seasonal Naive (baseline) | 71,153.66 | 81,665.33 | 7.23 | 6.27 |
| **Linear Trend + Seasonality** | 73,148.51 | 88,502.92 | 7.62 | **6.11** *(selected)* |
| Gradient Boosting (lags) | 135,749.64 | 161,078.72 | 13.60 | 10.57 |

Data cleaning summary (`cleaning_log.txt`):

- Raw rows: 98
- Duplicate months removed: 2
- Missing values found: 4
- Outliers flagged (`>2x` local median): 2 (`2020-04`, `2024-09`)

Selected model forecast summary (`forecast_2026.csv`):

- 2025 actual total (`clean_sales_history.csv`): ₹12,168,532
- 2026 forecast total (`forecast_2026.csv`): ₹14,229,581 (+16.9% vs 2025)
- Peak forecast month: `2026-11` (₹1,576,980; 80% interval ₹1,472,957 – ₹1,681,003)

## Visualisations

| Cleaning (Raw vs. Cleaned) | Trend & Seasonality |
|---|---|
| ![Raw vs. cleaned monthly sales](01_cleaning.png) | ![Trend and seasonal index](02_trend_seasonality.png) |

| Hold-out Model Evaluation | 12-Month Forecast (2026) |
|---|---|
| ![Hold-out evaluation](03_model_evaluation.png) | ![12-month sales forecast](04_forecast_2026.png) |

## Project Structure

```text
.
├── generate_data.py          # Generates synthetic raw_sales_history.csv (2018–2025)
├── forecast.py               # Main pipeline: clean, explore, model, evaluate, forecast
├── raw_sales_history.csv     # Input dataset (98 rows with duplicates, gaps, outliers)
├── clean_sales_history.csv   # Cleaned monthly series (96 rows)
├── cleaning_log.txt          # Summary of duplicates, gaps, and outliers handled
├── model_comparison.csv      # MAE, RMSE, MAPE, and 3-fold CV MAPE per model
├── forecast_2026.csv         # 12-month forecast with 80% prediction interval
├── 01_cleaning.png           # Raw vs. cleaned series plot
├── 02_trend_seasonality.png  # 12-month moving-average trend and seasonal index
├── 03_model_evaluation.png   # Hold-out predictions vs. actuals
├── 04_forecast_2026.png      # 2026 forecast with 80% interval
├── requirements.txt          # Python dependencies
├── .gitignore
├── LICENSE                   # MIT License
└── README.md
```

## Testing

No automated test suite is included in this repository. Pipeline verification is performed by running `python forecast.py` and reviewing `cleaning_log.txt`, `model_comparison.csv`, `forecast_2026.csv`, and the generated plots.

## Build

This project consists of standalone Python scripts and does not have a build or packaging step.

## Limitations

- Forecasts assume historical trend and seasonality continue; promotions, price changes, and future shocks are not modelled.
- The 80% prediction interval is approximated from the hold-out residual spread (`1.28 * max(sd, 0.03)`).
- The `shock_2020` indicator (`2020-03` to `2020-08`) is hard-coded for the 2020 dip in the included dataset.
- The included dataset is synthetic (seeded with `numpy.random.default_rng(11)`).
- `forecast.py` uses hard-coded file paths in the current working directory.

## Contributing

Issues and pull requests are welcome. Please keep changes focused and verify by running `python forecast.py` against `raw_sales_history.csv`.

## License

This project is licensed under the [MIT License](LICENSE).
