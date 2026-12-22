"""Generate two new charts for JINRPL Round 3 manuscript on Google Colab T4.
Data: stored test predictions + stored policy-sensitivity results (no new training).
Outputs: figure_mae_by_horizon.png, figure_policy_sensitivity.png,
         new_charts_data.json (plotted values for verification).
"""
import os, json, platform
os.chdir("/content")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception as e:
    print("torch unavailable", e)
print("python", platform.python_version(), "numpy", np.__version__,
      "matplotlib", matplotlib.__version__)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.7,
})
COLORS = {"LSTM": "#1f77b4", "CNN": "#d62728", "Hybrid": "#2ca02c",
          "Reactive": "#1f77b4", "Predictive": "#d62728"}

# ---------- Chart A: MAE by forecast horizon ----------
z = np.load("test_predictions.npz")
print("npz keys:", list(z.keys()))
for k in z.keys():
    print(k, z[k].shape, z[k].dtype)
y_true = z["y_true"]
preds = {"LSTM": z["y_pred_lstm"], "CNN": z["y_pred_cnn"], "Hybrid": z["y_pred_hybrid"]}
horizons = np.arange(1, 61)
mae = {m: np.abs(p - y_true).mean(axis=0) for m, p in preds.items()}
for m in mae:
    print(m, "MAE h1", round(float(mae[m][0]), 2), "h7", round(float(mae[m][6]), 2),
          "h8", round(float(mae[m][7]), 2), "h30", round(float(mae[m][29]), 2),
          "h60", round(float(mae[m][59]), 2))
# sanity vs manuscript step-60 values
assert abs(mae["LSTM"][59] - 17.08) < 0.05, mae["LSTM"][59]
assert abs(mae["Hybrid"][59] - 18.48) < 0.05, mae["Hybrid"][59]
assert abs(mae["CNN"][59] - 20.74) < 0.05, mae["CNN"][59]

fig, ax = plt.subplots(figsize=(2.95, 2.05))
ax.axvspan(1, 7.5, color="#2ca02c", alpha=0.10)
for m in ("LSTM", "CNN", "Hybrid"):
    ax.plot(horizons, mae[m], label=m, color=COLORS[m], lw=1.4)
ax.axvline(7.5, color="gray", lw=0.7, ls="--")
ax.text(4.2, ax.get_ylim()[1] * 0.97, "Hybrid\nbest", ha="center", va="top", fontsize=7)
ax.set_xlabel("Forecast horizon (steps of 30 s)")
ax.set_ylabel("MAE (CPU % points)")
ax.set_xlim(1, 60)
ax.grid(alpha=0.3, lw=0.5)
ax.legend(frameon=False, loc="lower right", ncols=3, handlelength=1.2,
          columnspacing=0.8)
fig.tight_layout(pad=0.4)
fig.savefig("figure_mae_by_horizon.png", dpi=300)
plt.close(fig)

# ---------- Chart B: policy sensitivity trade-off ----------
sens = json.load(open("autoscale_sensitivity_results.json"))
print("sensitivity keys:", list(sens.keys()))
grid = sens["grid"]
print("grid type", type(grid), "len", len(grid))
print(json.dumps(grid[0] if isinstance(grid, list) else grid, indent=1)[:1500])

rows = []
if isinstance(grid, list):
    items = [(g.get("config") or g.get("name") or g.get("label") or str(i), g) for i, g in enumerate(grid)]
else:
    items = list(grid.items())
for name, g in items:
    for policy in ("reactive", "predictive"):
        m = g[policy]
        exc = m.get("exceedance_pct", m.get("exceedance", m.get("exceed_pct")))
        act = m.get("actions_total", m.get("actions", m.get("scaling_actions")))
        rows.append({"config": name, "policy": policy,
                     "exceedance_pct": float(exc), "actions": float(act)})
print(json.dumps(rows, indent=1))

fig, ax = plt.subplots(figsize=(2.95, 2.05))
from collections import Counter
for policy, label in (("reactive", "Reactive"), ("predictive", "Predictive")):
    pts = Counter((r["actions"], round(r["exceedance_pct"], 6))
                  for r in rows if r["policy"] == policy)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    ax.scatter(xs, ys, s=[26 + 14 * (c - 1) for c in pts.values()],
               color=COLORS[label], label=label,
               edgecolors="white", linewidths=0.5, zorder=3)
    for (x, y), c in pts.items():
        if c > 1:
            ax.annotate(f"base x{c}", (x, y), textcoords="offset points",
                        xytext=(5, 3), fontsize=7)
ax.set_xlabel("Scaling actions (5,616 steps)")
ax.set_ylabel("CPU-threshold exceedance (%)")
ax.grid(alpha=0.3, lw=0.5)
ax.legend(frameon=False, loc="upper right", handlelength=1.0)
fig.tight_layout(pad=0.4)
fig.savefig("figure_policy_sensitivity.png", dpi=300)
plt.close(fig)

out = {"mae_by_horizon": {m: [round(float(v), 3) for v in mae[m]] for m in mae},
       "sensitivity_points": rows}
json.dump(out, open("new_charts_data.json", "w"), indent=2)
print("saved figure_mae_by_horizon.png figure_policy_sensitivity.png new_charts_data.json")
