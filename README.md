# COVID-19 U.S. Forecasting — ARIMA vs LSTM

Predicting U.S. COVID-19 cases using two different approaches and seeing which one does better.

---

## What this project does

- Loads the NYT COVID-19 dataset (national + state + county level)
- Does some exploratory analysis — trends, waves, top states, county breakdown
- Builds an ARIMA model and an LSTM model to forecast daily cases
- Compares both models using RMSE, MAE, and MAPE

---

## Dataset

Data is from the New York Times COVID-19 repository. It covers Jan 2020 to Mar 2022.

| File | Description |
|------|-------------|
| `us.csv` | Daily national cases and deaths |
| `us-states.csv` | Cases and deaths by state |
| `us-states_1.csv` | State-level 7-day averages |
| `us-counties-recent.csv` | County snapshot (Feb–Mar 2022) |

The model is trained on the 7-day rolling average of cases — using raw daily numbers is messy because of weekend reporting gaps.

---

## Requirements

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels tensorflow
```

`statsmodels` and `tensorflow` are optional. If they're not installed the notebook uses simpler numpy versions of both models.

---

## How to run

Just open `COVID19_Forecasting.ipynb` and run all cells top to bottom. The data files should be in a `data/` folder next to the notebook.

---

## Models

**ARIMA(3, 1, 1)**
A classic time series model. Works well here because the 7-day average is smooth and has a clear trend.

**LSTM**
A neural network that learns from sequences. Uses the past 14 days to predict the next one. Needs more data to really shine — 659 training samples is on the lower side.

Split: 85% training, 15% testing.

---

## Results

| | ARIMA | LSTM |
|--|-------|------|
| RMSE | 307,786 | 310,457 |
| MAE | 193,707 | 201,361 |
| MAPE | 46.8% | 50.7% |

ARIMA came out slightly better. The high error numbers are mostly because of the Omicron wave in late 2021 — both models were trained before it and had no way to predict that kind of spike.

---

## Files

```
├── COVID19_Forecasting.ipynb
├── analysis.py
├── Comparison_Report.docx
├── data/
│   └── (4 csv files)
└── plots/
    └── (8 png files)
```

---

## Known issues

- The Omicron wave breaks both models — it's just too sudden and too big
- LSTM would probably do better with more data or extra features like vaccination rates
- County data only covers about 30 days so it's only used for the snapshot, not forecasting

---

## Quick fix

If you get an `AttributeError: 'numpy.ndarray' object has no attribute 'iloc'` error in the ARIMA cell, replace the two `ci.iloc` lines with:

```python
arima_lower = ci[:, 0] if isinstance(ci, np.ndarray) else ci.iloc[:, 0].values
arima_upper = ci[:, 1] if isinstance(ci, np.ndarray) else ci.iloc[:, 1].values
```

This is a statsmodels version thing — older versions return a numpy array, newer ones return a dataframe.
