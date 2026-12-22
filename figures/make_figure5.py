"""DRAFT Figure 5: grouped bar chart of MAE and RMSE (step-60) for the three
re-run models. Values from retrain_results.json (CPU percentage points).
ARIMA and GRU are excluded: they were not re-run on the synthetic dataset.
"""
import matplotlib.pyplot as plt
import numpy as np

MODELS = ["LSTM\n(standalone)", "CNN\n(standalone)", "Hybrid\nCNN-LSTM"]
MAE = [17.08, 20.74, 18.48]
RMSE = [20.29, 24.45, 21.77]
OUT = "figure5_mae_rmse_bars.png"

x = np.arange(len(MODELS))
w = 0.36
fig, ax = plt.subplots(figsize=(6.5, 4.5))
b1 = ax.bar(x - w/2, MAE, w, label="MAE", color="#1f77b4")
b2 = ax.bar(x + w/2, RMSE, w, label="RMSE", color="#d62728")
ax.set_ylabel("Error (CPU percentage points)")
ax.set_xticks(x)
ax.set_xticklabels(MODELS)
ax.set_ylim(0, 28)
ax.grid(True, axis="y", alpha=0.3)
ax.legend(loc="upper left", fontsize=10)
for bars in (b1, b2):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.6,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)
