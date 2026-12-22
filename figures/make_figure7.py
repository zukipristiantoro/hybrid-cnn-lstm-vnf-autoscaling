"""Figure 7: per-horizon RMSE for the direct vs recursive strategies (Hybrid).

Source: retrain/recursive_eval.json. Direct RMSE from test_predictions.npz;
recursive RMSE from a leak-free rollout of the saved Hybrid model (hybrid.pt):
at each step the model's first output is fed back as the next CPU input and
the other 7 features are held at their last observed values.
Note: the original caption called this "Cumulative RMSE"; the quantity plotted
here (and cited in the text) is the per-horizon RMSE, so the caption drops
"Cumulative".
"""
import json
import matplotlib.pyplot as plt

EVAL = "../retrain/recursive_eval.json"
OUT = "figure7_direct_vs_recursive.png"

r = json.load(open(EVAL))
h = list(range(1, 61))
direct = [r["direct_rmse_by_horizon"][f"h{i}"] for i in h]
rec = [r["recursive_rmse_by_horizon"][f"h{i}"] for i in h]

fig, ax = plt.subplots(figsize=(6.8, 3.3))
ax.plot(h, direct, color="#1f77b4", marker="o", markersize=4, linewidth=1.5, label="Direct Strategy")
ax.plot(h, rec, color="#d62728", marker="^", markersize=4, linewidth=1.5, linestyle="--", label="Recursive Strategy")
ax.set_xlabel("Prediction Horizon (steps)")
ax.set_ylabel("RMSE (CPU percentage points)")
ax.set_xlim(1, 60)
ax.set_ylim(0, 26)
ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left", fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)
print("h60 direct %.2f recursive %.2f | h1 both %.2f" % (direct[59], rec[59], direct[0]))
