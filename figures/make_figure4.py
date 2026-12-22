"""Figure 4: Hybrid CNN-LSTM training and validation loss (MSE) curves.

Source: hybrid_loss_history.json — a re-run of the Hybrid training under the
same protocol and seed as the retrain (train_eval.py --full), with train loss
logged per epoch (the retrain only recorded validation loss). Same data,
same split, same hyperparameters; the re-run stopped at 14 epochs (best
epoch 4) vs 13 (best epoch 3) in the original retrain because early stopping
is sensitive to small run-to-run numerical differences. Table 3 numbers
still come from the original retrain's best model.
"""
import json
import matplotlib.pyplot as plt

HIST = "../retrain/hybrid_loss_history.json"
OUT = "figure4_loss_curves.png"

h = json.load(open(HIST))
ep = [e["epoch"] for e in h["history"]]
tr = [e["train_mse"] for e in h["history"]]
va = [e["val_mse"] for e in h["history"]]
best = h["best_epoch"]

fig, ax = plt.subplots(figsize=(6.5, 4.3))
ax.plot(ep, tr, color="#1f77b4", marker="o", markersize=4, linewidth=1.5, label="Training Loss")
ax.plot(ep, va, color="#d62728", marker="o", markersize=4, linewidth=1.5, label="Validation Loss")
ax.axvline(best, color="gray", linestyle="--", linewidth=1.0)
ax.text(best + 0.3, 0.082, f"best epoch {best}", fontsize=9, color="gray")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss (MSE)")
ax.set_xlim(1, len(ep))
ax.set_ylim(0, 0.09)
ax.set_xticks(range(1, len(ep) + 1))
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)
print(f"epochs={len(ep)} best_epoch={best} train {tr[0]:.4f} -> {tr[-1]:.4f}; val best {min(va):.4f} at ep {best}")
