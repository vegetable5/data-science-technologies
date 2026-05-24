# Lab 1 – Data Preparation and Analysis for Statistical Learning

Parses monthly release counts of the `react` npm package (2015–2025) and performs statistical analysis.

## Data source
https://registry.npmjs.org/react

## What the script does
1. Fetches release history via HTTP GET and builds a monthly time series
2. Saves results to CSV and JSON
3. Fits a quadratic trend using Least Squares Method (LSM)
4. Computes statistical characteristics of the random component
5. Synthesizes an additive model and verifies it against real data

## Project structure
```
lab1/
├── lab1.py                     # main script
├── npm_react_releases.csv      # parsed data (CSV)
└── npm_react_releases.json     # parsed data (JSON)
```

## Requirements
```
pip install -r requirements.txt
```

## Run
```
python lab1.py
```
