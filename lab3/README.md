# Lab 3 — Multicriteria Decision Support System for GPU Server Selection

**Course**: Technologies of Data Science, KPI, FIOT OT  
**Author**: Ivan Reznik, IM-31

## Overview

An ERP-style DSS that ranks 15 GPU server configurations using the Voronin nonlinear compromise scheme (12 criteria, 4 groups). Includes a bonus integer linear programming task solved with Google OR-Tools.

## Files

| File | Description |
|------|-------------|
| `lab3.py` | Main script — scoring, visualization, LP solver |
| `generate_data.py` | Generates `servers.xlsx` from hardcoded data |
| `servers.xlsx` | Input data: 15 servers × 12 criteria |
| `plots/` | Output charts (PNG) |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python lab3.py
```

Runs three weight profiles (equal / performance-priority / economy-priority), prints ranked results with linguistic scores, and saves 6 plots to `plots/`.

## Output

- Console: server ranking, integral scores, linguistic categories (High / Good / Satisfactory / Low / Unsatisfactory), LP solution
- Plots: ranking bar charts, group contribution stacked bars, criteria heatmap, sensitivity analysis, LP feasible region
