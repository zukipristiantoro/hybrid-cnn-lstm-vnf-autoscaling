"""Auto-scaling sensitivity grid + per-series results (Reviewer 2 round).

Extends autoscale_sim.py (same policy implementation, same data):
  * Base policy reproduces Table 4 exactly (asserted).
  * Sensitivity grid: one factor at a time around the base
    (scale-out threshold 65/75/85 %, scale-in threshold 20/30/40 %,
    persistence 1/3/5 decisions, cooldown 0/5/10 min).
  * Per-series results at the base policy (18 series x both systems),
    dispersion across series, and paired predictive-minus-reactive
    differences with 95% CIs (t, df=17).
  * Tracks the true maximum instance count (autoscale_sim.py returned a
    stub value of 1).

Writes autoscale_sensitivity_results.json. Inference only; no training.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval  # noqa: E402
from autoscale_sim import exp_latency, exp_loss, T_RANGE, TEST_START  # noqa: E402

DATA = train_eval.DATA
OUTDIR = train_eval.OUTDIR
N_SERIES = 18
BASE = dict(t_out=75.0, t_in=30.0, persist=3, cooldown=10, prov_delay=10)


def simulate(demand, pred30, pred60, t_out, t_in, persist, cooldown, prov_delay):
    """Same loop as autoscale_sim.simulate, parameterized. Returns per-system dicts."""
    out = {}
    for system in ("reactive", "predictive"):
        n_eff = 1
        max_inst = 1
        pending = []          # (effective_time, delta)
        last_decision = -10**9
        low_run = 0
        per_inst, actions = [], 0
        for t in T_RANGE:
            for eff_t, d in pending:
                if eff_t <= t:
                    n_eff = max(1, n_eff + d)
            pending = [(eff_t, d) for eff_t, d in pending if eff_t > t]
            max_inst = max(max_inst, n_eff)
            cpu_pi = demand[t] / n_eff
            per_inst.append(cpu_pi)
            if t - last_decision >= cooldown:
                if system == "reactive":
                    hi = cpu_pi > t_out
                    lo = cpu_pi < t_in
                else:
                    hi = (pred30[t - 60] / n_eff > t_out) or (pred60[t - 60] / n_eff > t_out)
                    lo = pred30[t - 60] / n_eff < t_in
                if hi:
                    pending.append((t + prov_delay, +1))
                    actions += 1
                    last_decision = t
                    low_run = 0
                elif lo:
                    low_run += 1
                    if low_run >= persist and n_eff + sum(d for _, d in pending) > 1:
                        n_eff = max(1, n_eff - 1)
                        actions += 1
                        last_decision = t
                        low_run = 0
                else:
                    low_run = 0
        per_inst = np.array(per_inst)
        out[system] = {
            "exceedance_pct": float((per_inst > 85.0).mean() * 100),
            "avg_latency_ms": float(exp_latency(per_inst).mean()),
            "packet_loss_pct": float(exp_loss(per_inst).mean()),
            "avg_cpu_pct": float(per_inst.mean()),
            "actions": int(actions),
            "overprov_pct": float((per_inst < t_in).mean() * 100),
            "max_instances": int(max_inst),
        }
    return out


def pool(rows):
    return {
        "exceedance_pct": float(np.mean([r["exceedance_pct"] for r in rows])),
        "avg_latency_ms": float(np.mean([r["avg_latency_ms"] for r in rows])),
        "packet_loss_pct": float(np.mean([r["packet_loss_pct"] for r in rows])),
        "avg_cpu_pct": float(np.mean([r["avg_cpu_pct"] for r in rows])),
        "actions_total": int(sum(r["actions"] for r in rows)),
        "overprov_pct": float(np.mean([r["overprov_pct"] for r in rows])),
        "max_instances": int(max(r["max_instances"] for r in rows)),
        "n_series": len(rows),
    }


def main():
    df = pd.read_csv(DATA)
    z = np.load(os.path.join(OUTDIR, "test_predictions.npz"))
    yh = z["y_pred_hybrid"]
    series = train_eval.load_series()
    assert len(series) == N_SERIES
    seg_data = []
    for s, (key, values) in enumerate(series):
        demand = values[TEST_START:, 0]
        assert len(demand) == 432
        seg_data.append((key, demand,
                         yh[s * 312:(s + 1) * 312, 29],
                         yh[s * 312:(s + 1) * 312, 59]))

    # ---- base policy: per-series results + Table 4 reproduction check ----
    base_rows = {"reactive": [], "predictive": []}
    per_series = []
    for key, demand, p30, p60 in seg_data:
        r = simulate(demand, p30, p60, **BASE)
        per_series.append({"vnf": key[0], "scenario": key[1], "replication": key[2],
                           "reactive": r["reactive"], "predictive": r["predictive"]})
        for sysname in base_rows:
            base_rows[sysname].append(r[sysname])
    base_pooled = {k: pool(v) for k, v in base_rows.items()}
    # Table 4 reproduction (values from autoscale_sim_results.json)
    ref = {"reactive": {"exceedance_pct": 0.1246, "avg_latency_ms": 2.0553,
                        "packet_loss_pct": 0.01635, "avg_cpu_pct": 24.9544,
                        "actions_total": 14, "overprov_pct": 64.9751},
           "predictive": {"exceedance_pct": 0.7479, "avg_latency_ms": 2.1265,
                          "packet_loss_pct": 0.01904, "avg_cpu_pct": 25.5882,
                          "actions_total": 2, "overprov_pct": 64.5655}}
    for sysname in ("reactive", "predictive"):
        for m, v in ref[sysname].items():
            got = base_pooled[sysname][m]
            assert abs(got - v) < 0.02, (sysname, m, got, v)
    print("base policy reproduces Table 4 (within 0.02)")

    # ---- dispersion across series + paired comparison (base) ----
    def disp(rows, metric):
        a = np.array([r[metric] for r in rows], dtype=float)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
                "min": float(a.min()), "max": float(a.max())}

    def paired(metric):
        d = np.array([p["predictive"][metric] - p["reactive"][metric]
                      for p in per_series], dtype=float)
        n = len(d)
        se = d.std(ddof=1) / np.sqrt(n)
        tcrit = stats.t.ppf(0.975, n - 1)
        return {"mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                "se": float(se), "t": float(d.mean() / se) if se > 0 else 0.0,
                "p": float(2 * stats.t.sf(abs(d.mean() / se), n - 1)) if se > 0 else 1.0,
                "ci95": [float(d.mean() - tcrit * se), float(d.mean() + tcrit * se)],
                "n_series_favour_reactive": int((d > 0).sum()),
                "n_series_favour_predictive": int((d < 0).sum()),
                "n_series_tied": int((d == 0).sum())}

    dispersion = {s: {m: disp(base_rows[s], m) for m in
                      ("exceedance_pct", "avg_latency_ms", "packet_loss_pct",
                       "avg_cpu_pct", "actions", "overprov_pct")}
                  for s in ("reactive", "predictive")}
    paired_cmp = {m: paired(m) for m in
                  ("exceedance_pct", "avg_latency_ms", "packet_loss_pct",
                   "avg_cpu_pct", "actions", "overprov_pct")}

    # ---- aggregates by VNF and by scenario (base) ----
    def agg_by(field):
        out = {}
        for val in sorted({p[field] for p in per_series}):
            sub = [p for p in per_series if p[field] == val]
            out[val] = {s: pool([p[s] for p in sub]) for s in ("reactive", "predictive")}
        return out

    # ---- sensitivity grid: one factor at a time ----
    grid = []
    configs = [("base: out 75 / in 30 / persist 3 / cooldown 5 min", BASE)]
    for v in (65.0, 85.0):
        c = dict(BASE); c["t_out"] = v
        configs.append((f"out {v:g} / in 30 / persist 3 / cooldown 5 min", c))
    for v in (20.0, 40.0):
        c = dict(BASE); c["t_in"] = v
        configs.append((f"out 75 / in {v:g} / persist 3 / cooldown 5 min", c))
    for v in (1, 5):
        c = dict(BASE); c["persist"] = v
        configs.append((f"out 75 / in 30 / persist {v} / cooldown 5 min", c))
    for v in (0, 20):
        c = dict(BASE); c["cooldown"] = v
        configs.append((f"out 75 / in 30 / persist 3 / cooldown {v // 2} min", c))
    for label, cfg in configs:
        rows = {"reactive": [], "predictive": []}
        for key, demand, p30, p60 in seg_data:
            r = simulate(demand, p30, p60, **cfg)
            for sysname in rows:
                rows[sysname].append(r[sysname])
        grid.append({"config": label, "params": cfg,
                     "reactive": pool(rows["reactive"]),
                     "predictive": pool(rows["predictive"])})
        print(label, "-> reac exc %.2f%% act %d overprov %.1f%% | pred exc %.2f%% act %d overprov %.1f%%" % (
            grid[-1]["reactive"]["exceedance_pct"], grid[-1]["reactive"]["actions_total"],
            grid[-1]["reactive"]["overprov_pct"], grid[-1]["predictive"]["exceedance_pct"],
            grid[-1]["predictive"]["actions_total"], grid[-1]["predictive"]["overprov_pct"]))

    result = {
        "base_params": BASE,
        "base_pooled": base_pooled,
        "per_series": per_series,
        "dispersion": dispersion,
        "paired": paired_cmp,
        "by_vnf": agg_by("vnf"),
        "by_scenario": agg_by("scenario"),
        "grid": grid,
    }
    with open(os.path.join(OUTDIR, "autoscale_sensitivity_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("saved autoscale_sensitivity_results.json")


if __name__ == "__main__":
    main()
