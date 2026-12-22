"""Figure 4 (revised): Hybrid CNN-LSTM validation loss (MSE) by epoch.

Source: retrain_results.json — the EVALUATED run's own validation history
(13 epochs, best epoch 3, validation MSE 0.0465, seed 42). The evaluated
run's per-epoch training loss was not recorded, so no training curve is
plotted: the training curve in the previous version came from an independent
reproduction run under the same protocol and seed (best epoch 4) and did not
belong to the evaluated model. Validation loss rises after epoch 3, which is
why early stopping restored the epoch-3 checkpoint.
"""
import json
import matplotlib.pyplot as plt

HIST = "../retrain/retrain_results.json"
OUT = "figure4_loss_curves_v2.png"

r = json.load(open(HIST))
h = r["hybrid"]["history"]
ep = [e["epoch"] for e in h]
va = [e["val_mse"] for e in h]
best = r["hybrid"]["best_epoch"]
assert best == 3 and len(ep) == 13, (best, len(ep))

fig, ax = plt.subplots(figsize=(6.5, 4.3))
ax.plot(ep, va, color="#d62728", marker="o", markersize=4, linewidth=1.5, label="Validation Loss")
ax.axvline(best, color="gray", linestyle="--", linewidth=1.0)
ax.text(best + 0.3, 0.071, f"best epoch {best}", fontsize=9, color="gray")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss (MSE)")
ax.set_xlim(1, len(ep))
ax.set_ylim(0.04, 0.075)
ax.set_xticks(range(1, len(ep) + 1))
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)
print(f"epochs={len(ep)} best_epoch={best} val best {min(va):.4f}; val last {va[-1]:.4f}")
