# Lab Work 4 — Multi-criteria OLAP Analysis (Variant 7)

GPU server selection using the Voronin nonlinear compromise scheme with OLAP operations.

## Files

| File | Description |
|------|-------------|
| `generate_data_v7.py` | Generates `servers_v7.xlsx` from hardcoded server specs |
| `servers_v7.xlsx` | Input data: 22 GPU servers × 14 criteria |
| `lab4_v7.py` | Main analysis script |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python generate_data_v7.py   # create servers_v7.xlsx
python lab4_v7.py            # run analysis
```

At the end, enter `1` to display the interactive 3D OLAP cube.

## Method

**Criteria:** 14 total — 5 maximized (VRAM, FP16 TFLOPS, memory bandwidth, RAM, warranty) and 9 minimized (price, power, cost-per-TFLOP, rack density, latency, delivery, noise, service response, cooling).

**Voronin scoring:** min-max normalization with δ=0.05 gap, then `Integro_i = Σ γ_j / (1 − φ_ij)`. Lower score = better alternative.

**OLAP operations:** roll-up to criterion groups, slice by group, dice top-k, 3D cube visualization.
