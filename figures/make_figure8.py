"""Figure 8 (replacement): per-instance CPU over time during a sudden spike,
reactive vs predictive, LoadBalancer / SuddenSpike / replication 3 (the test
segment where the predictive system scaled out at all).

The original Figure 8 plotted "scaling execution time (ms)", a quantity the
Doc never defines a formula for, so it cannot be regenerated from the re-run.
This replacement shows what the Doc text (P245) actually describes: when each
system scales out relative to the spike. The reactive system scales out as
soon as the observed load crosses 75%; the predictive system only scales out
once its smoothed prediction crosses 75%, which happens late or never, so its
per-instance CPU breaches the 85% SLA line during the spike.

Source: retrain/autoscale_sim.py logic + test_predictions.npz.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "../retrain")
import autoscale_sim as sim
import train_eval  # noqa: E402

z = np.load(os.path.join(sim.OUTDIR, "test_predictions.npz"))
yh = z["y_pred_hybrid"]
series = train_eval.load_series()
s = [i for i, (k, _) in enumerate(series) if k == ("LoadBalancer", "SuddenSpike", 3)][0]
key, values = series[s]
demand = values[sim.TEST_START:, 0]
pred30 = yh[s * 312:(s + 1) * 312, 29]
pred60 = yh[s * 312:(s + 1) * 312, 59]

def run(system):
    n_eff = 1
    pending = []
    last_decision = -10**9
    low_run = 0
    per_inst, n_hist, actions = [], [], []
    for t in sim.T_RANGE:
        still = []
        for eff_t, d in pending:
            if eff_t <= t:
                n_eff = max(1, n_eff + d)
            else:
                still.append((eff_t, d))
        pending = still
        cpu_pi = demand[t] / n_eff
        per_inst.append(cpu_pi)
        n_hist.append(n_eff)
        if t - last_decision >= sim.COOLDOWN:
            if system == "reactive":
                hi = cpu_pi > sim.T_OUT
                lo = cpu_pi < sim.T_IN
            else:
                hi = (pred30[t - 60] / n_eff > sim.T_OUT) or (pred60[t - 60] / n_eff > sim.T_OUT)
                lo = pred30[t - 60] / n_eff < sim.T_IN
            if hi:
                pending.append((t + sim.PROV_DELAY, +1))
                actions.append(t)
                last_decision = t
                low_run = 0
            elif lo:
                low_run += 1
                if low_run >= 3 and n_eff + sum(d for _, d in pending) > 1:
                    n_eff = max(1, n_eff - 1)
                    actions.append(t)
                    last_decision = t
                    low_run = 0
            else:
                low_run = 0
    return np.array(per_inst), np.array(n_hist), actions

reac, _, act_r = run("reactive")
pred, _, act_p = run("predictive")
t = np.array(list(sim.T_RANGE))          # segment offsets 60..371
minutes = (t - 60) * 0.5                 # minutes from simulation start
dem = demand[list(sim.T_RANGE)]

print("reactive scale-outs at minutes:", [round((a - 60) * 0.5, 1) for a in act_r])
print("predictive scale-outs at minutes:", [round((a - 60) * 0.5, 1) for a in act_p])
print("reactive SLA breach steps:", int((reac > 85).sum()), "| predictive:", int((pred > 85).sum()))

fig, ax = plt.subplots(figsize=(6.8, 3.4))
ax.plot(minutes, dem, color="#7f7f7f", linewidth=1.0, alpha=0.7, label="Actual Load (demand)")
ax.plot(minutes, reac, color="#1f77b4", linewidth=1.2, label="Reactive System (per-instance CPU)")
ax.plot(minutes, pred, color="#d62728", linewidth=1.2, label="Predictive System (per-instance CPU)")
ax.axhline(75, color="#7f7f7f", linestyle=":", linewidth=1.0)
ax.axhline(85, color="#d62728", linestyle=":", linewidth=1.0)
ax.text(156, 87.5, "CPU threshold 85%", fontsize=8, color="#d62728", ha="right", va="bottom")
ax.text(156, 71, "Scale-out threshold 75%", fontsize=8, color="#555555", ha="right", va="top")
ax.set_xlabel("Time (minutes from simulation start)")
ax.set_ylabel("CPU Usage (%)")
ax.set_xlim(0, minutes[-1])
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
fig.tight_layout()
fig.savefig("figure8_per_instance_cpu.png", dpi=200)
print("saved figure8_per_instance_cpu.png")
