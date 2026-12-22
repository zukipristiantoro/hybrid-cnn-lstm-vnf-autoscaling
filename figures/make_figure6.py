"""Figure 6: Hybrid CNN-LSTM step-60 (30 min ahead) CPU predictions vs actual
values on the test data.

Series plotted: Firewall, Normal scenario, replication 1 (the first series in
the retrain's sorted order; 312 test windows). Source: test_predictions.npz
(y_true / y_pred_hybrid, CPU percentage points, already inverse-scaled).
Same series as Figure 3. The narrow prediction band vs the wide actual
range shows the smooth-pattern behaviour reported in the text (mean bias
+6.58 points on this series; +11.05 overall; prediction std 0.21x the true
std on this series).
"""
import numpy as np
import matplotlib.pyplot as plt

NPZ = "../retrain/test_predictions.npz"
OUT = "figure6_pred_vs_actual.png"

z = np.load(NPZ)
actual = z["y_true"][0:312, -1]
pred = z["y_pred_hybrid"][0:312, -1]
x = np.arange(len(actual))

fig, ax = plt.subplots(figsize=(6.8, 3.4))
ax.plot(x, actual, color="#1f77b4", linewidth=1.0, label="Actual Values")
ax.plot(x, pred, color="#d62728", linewidth=1.0, label="Hybrid CNN-LSTM Predictions")
ax.set_xlabel("Time (Test Period)")
ax.set_ylabel("CPU Usage (%)")
ax.set_xlim(0, 311)
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)
print("actual: min %.2f max %.2f mean %.2f std %.2f" % (actual.min(), actual.max(), actual.mean(), actual.std()))
print("pred  : min %.2f max %.2f mean %.2f std %.2f" % (pred.min(), pred.max(), pred.mean(), pred.std()))
print("bias %.2f | pred std / true std %.2f" % ((pred - actual).mean(), pred.std() / actual.std()))
