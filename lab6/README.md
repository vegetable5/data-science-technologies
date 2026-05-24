# Lab work #6 — Artificial Neural Networks
**Data Science Technologies** | Level I | Variant 7

## Task
Implement a single-layer perceptron using NumPy scalar and matrix operations. Train it on a binary dataset and verify correctness.

## Dataset
| Input       | Output |
|-------------|--------|
| [0, 1, 1]   | 0      |
| [0, 0, 0]   | 0      |
| [1, 0, 0]   | 1      |
| [1, 0, 1]   | 1      |
| [0, 0, 1]   | 1      |

## Network
- Architecture: 3 inputs → 1 output
- Activation: sigmoid
- Training: backpropagation with teacher, 25 000 epochs

## Usage
```bash
pip install -r requirements.txt
python lab6_variant7.py
```

## Output
- Console: final weights, error, verification table, new sample predictions
- `lab6_variant7_results.png`: training error curve + target vs predicted chart
