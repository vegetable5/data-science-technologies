'''
Lab work #6 | Level I | Variant 7
ANN implementation using scalar and matrix operations (NumPy)

Dataset:
Input:              Output:
[0, 1, 1]          [0]
[0, 0, 0]          [0]
[1, 0, 0]          [1]
[1, 0, 1]          [1]
[0, 0, 1]          [1]
'''

import numpy as np
import matplotlib.pyplot as plt

# --- Dataset ---
inputs  = np.array([[0,1,1],[0,0,0],[1,0,0],[1,0,1],[0,0,1]])
outputs = np.array([[0],[0],[1],[1],[1]])


# --- Neural Network ---
class NeuralNetwork:

    def __init__(self, inputs, outputs):
        self.inputs  = inputs
        self.outputs = outputs
        self.weights = np.array([[0.50],[0.50],[0.50]])
        self.error_history = []

    def sigmoid(self, x, deriv=False):
        if deriv:
            return x * (1 - x)
        return 1 / (1 + np.exp(-x))

    def feed_forward(self):
        self.hidden = self.sigmoid(np.dot(self.inputs, self.weights))

    def backpropagation(self):
        self.error = self.outputs - self.hidden
        delta = self.error * self.sigmoid(self.hidden, deriv=True)
        self.weights += np.dot(self.inputs.T, delta)

    def train(self, epochs=25000):
        for _ in range(epochs):
            self.feed_forward()
            self.backpropagation()
            self.error_history.append(np.average(np.abs(self.error)))

    def predict(self, x):
        return self.sigmoid(np.dot(x, self.weights))[0]


# --- Train ---
NN = NeuralNetwork(inputs, outputs)
NN.train()

print(f"Final weights: {NN.weights.T}")
print(f"Final error:   {NN.error_history[-1]:.8f}\n")

# --- Verify ---
print(f"{'Input':<15} {'Output':>8} {'Rounded':>9} {'Target':>8} {'Status':>8}")
print("-" * 52)
raw_preds = []
for i in range(len(inputs)):
    pred    = NN.predict(inputs[i])
    rounded = int(round(pred))
    target  = outputs[i][0]
    raw_preds.append(pred)
    status  = "OK" if rounded == target else "FAIL"
    print(f"{str(inputs[i]):<15} {pred:>8.4f} {rounded:>9} {target:>8} {status:>8}")

# --- Predict new samples ---
print("\nNew samples:")
print(f"  [1,1,1] -> {NN.predict(np.array([1,1,1])):.4f}")
print(f"  [0,1,0] -> {NN.predict(np.array([0,1,0])):.4f}")
print(f"  [1,1,0] -> {NN.predict(np.array([1,1,0])):.4f}")

# --- Plot ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Lab #6 | Variant 7 | ANN on NumPy")

axes[0].plot(NN.error_history, color='royalblue')
axes[0].set_title("Training Error")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Mean Absolute Error")
axes[0].grid(True, alpha=0.4)

x_pos = np.arange(len(inputs))
width = 0.35
axes[1].bar(x_pos - width/2, outputs.T[0], width, label='Target',   color='steelblue', alpha=0.8)
axes[1].bar(x_pos + width/2, raw_preds,    width, label='Predicted', color='coral',     alpha=0.8)
for i, v in enumerate(raw_preds):
    axes[1].text(x_pos[i] + width/2, v + 0.02, f'{v:.2f}', ha='center', fontsize=8, color='crimson')
axes[1].set_title("Target vs Predicted (raw output)")
axes[1].set_xlabel("Sample")
axes[1].set_ylabel("Value")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels([str(inputs[i]) for i in range(len(inputs))], rotation=20, ha='right', fontsize=8)
axes[1].set_ylim(0, 1.3)
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('lab6_variant7_results.png', dpi=150, bbox_inches='tight')
plt.show()