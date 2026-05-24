# Lab 2 — Statistical Learning with Polynomial Regression

Monthly npm `react` release data (2015–2025) processed with LSM polynomial regression and an Alpha-Beta Kalman filter.

## What it does

1. Fetches release counts from the npm Registry API
2. Injects synthetic anomalies (7%, Q = 4σ) for testing
3. Cleans data using a sliding window median filter
4. **Group 1** — fits a polynomial trend (degree selected by R²), extrapolates +50%
5. **Group 2** — smooths with an Alpha-Beta (or Alpha-Beta-Gamma) Kalman filter, chosen based on R²

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python lab2.py
```

## Output

- Console: statistical characteristics (m, D, scv, R²) for both methods
- Plots: LSM smoothing, extrapolation, Alpha-Beta filter, residual histograms
