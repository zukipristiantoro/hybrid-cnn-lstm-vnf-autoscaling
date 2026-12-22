"""Reconstructed auto-scaling simulation for Table 4 / Figure 8.

Implements the policy exactly as the Doc states it (Methods 3.6.1):
  * Scale-out: predicted CPU > 75% at horizon t+15 or t+30 -> add 1 instance
    (here "t+15"/"t+30" read as 15/30 MINUTES ahead = model steps 30/60).
  * Scale-in: predicted CPU < 30% for 3 consecutive prediction periods
    -> remove 1 instance (minimum 1).
  * Cool-down: 5 minutes (10 steps) after a scaling decision.
  * SLA Violation Rate: % of time per-instance CPU > 85%.
  * Over-provisioning Time: % of time per-instance CPU < 30%.

Assumptions NOT stated in the Doc (recorded here, and to be stated in the
paper text if the results are used):
  A1. Instance model: total CPU demand at time t is the observed CPU% of the
      test segment (a single instance's load); it is split evenly across the
      effective instances, so per-instance CPU = demand / n_effective.
      Simulation starts with 1 instance, no upper cap (max demand in the
      test segments never needs more than 2).
  A2. The 75%/30% thresholds apply to PER-INSTANCE CPU for both systems:
      reactive on the observed per-instance CPU, predictive on the predicted
      demand divided by the currently effective instance count. (The model
      was trained on single-instance data, so its output is the demand.)
  A3. Provisioning delay: 5 minutes (10 steps) from a scale-out decision to
      the new instance becoming effective. The Doc says provisioning "can
      take several minutes" but gives no value; 5 min matches the cool-down.
      Scale-in takes effect immediately.
  A4. "3 consecutive prediction periods" = 3 consecutive 30-second steps.
      For the predictive scale-in, the t+30 prediction is used.
  A5. Scope: the test segments only (last 432 samples of each of the 18
      series), t = 60..371 of each segment (312 steps, the steps that have a
      model prediction). Metrics are pooled over all 18 segments. The test
      segments are the evening trough, so over-provisioning time is high;
      this is the same regime-shift caveat as the rest of the re-run.
  A6. Latency and packet loss use the synthetic dataset's own generative
      models (generate_vnf_synthetic_dataset.py), deterministic part only:
      latency_ms = 1.2 + 0.03*CPU + 9*(CPU/100)^5;
      packet_loss_pct = 0.04*max(0, CPU-85) + 0.016 (0.040 above 85%),
      where 0.016/0.040 are the expected |noise| terms. Applied to
      PER-INSTANCE CPU, so scaling out lowers both.

Writes autoscale_sim_results.json. Inference only; no training.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval  # noqa: E402

DATA = train_eval.DATA
OUTDIR = train_eval.OUTDIR
STEP_S = 30            # seconds per sample
COOLDOWN = 10          # 5 min in steps
PROV_DELAY = 10        # 5 min in steps (assumption A3)
T_OUT = 75.0
T_IN = 30.0
T_SLA = 85.0
N_SERIES = 18
TEST_START = 2448      # segment offset of the test segment
T_RANGE = range(60, 372)  # window times within a test segment


def exp_latency(cpu):
    return 1.2 + 0.03 * cpu + 9.0 * (np.clip(cpu, 0, 100) / 100.0) ** 5


def exp_loss(cpu):
    return np.where(cpu > 85, 0.04 * (cpu - 85) + 0.040, 0.016)


def simulate(demand, pred30, pred60):
    """Run both systems over one test segment.
    demand: actual CPU% [432]; pred30/pred60: Hybrid predictions aligned to
    window time t (index t-60 of the series' 312 windows). Returns dicts."""
    n = len(demand)
    out = {}
    for system in ("reactive", "predictive"):
        n_eff = 1
        pending = []          # (effective_time, delta)
        last_decision = -10**9
        low_run = 0
        per_inst, actions = [], 0
        for t in T_RANGE:
            # apply pending instance changes
            still = []
            for eff_t, d in pending:
                if eff_t <= t:
                    n_eff = max(1, n_eff + d)
                else:
                    still.append((eff_t, d))
            pending = still
            cpu_pi = demand[t] / n_eff
            per_inst.append(cpu_pi)
            # decisions (cool-down respected)
            if t - last_decision >= COOLDOWN:
                if system == "reactive":
                    hi = cpu_pi > T_OUT
                    lo = cpu_pi < T_IN
                else:
                    hi = (pred30[t - 60] / n_eff > T_OUT) or (pred60[t - 60] / n_eff > T_OUT)
                    lo = pred30[t - 60] / n_eff < T_IN
                if hi:
                    pending.append((t + PROV_DELAY, +1))
                    actions += 1
                    last_decision = t
                    low_run = 0
                elif lo:
                    low_run += 1
                    if low_run >= 3 and n_eff + sum(d for _, d in pending) > 1:
                        n_eff = max(1, n_eff - 1)
                        actions += 1
                        last_decision = t
                        low_run = 0
                else:
                    low_run = 0
        per_inst = np.array(per_inst)
        out[system] = {
            "sla_rate": float((per_inst > T_SLA).mean() * 100),
            "avg_latency_ms": float(exp_latency(per_inst).mean()),
            "packet_loss_pct": float(exp_loss(per_inst).mean()),
            "avg_cpu": float(per_inst.mean()),
            "actions": int(actions),
            "overprov_pct": float((per_inst < T_IN).mean() * 100),
            "max_instances": int(np.max([1])),
        }
    return out


def main():
    df = pd.read_csv(DATA)
    z = np.load(os.path.join(OUTDIR, "test_predictions.npz"))
    yh = z["y_pred_hybrid"]  # [5616, 60] inverse-scaled; row order = sorted series
    series = train_eval.load_series()
    assert len(series) == N_SERIES
    agg = {"reactive": [], "predictive": []}
    per_scenario = {}
    for s, (key, values) in enumerate(series):
        demand = values[TEST_START:, 0]  # CPU% of the test segment
        assert len(demand) == 432
        pred30 = yh[s * 312:(s + 1) * 312, 29]
        pred60 = yh[s * 312:(s + 1) * 312, 59]
        r = simulate(demand, pred30, pred60)
        for sysname in agg:
            agg[sysname].append(r[sysname])
        per_scenario.setdefault(key[1], {"reactive": [], "predictive": []})
        for sysname in agg:
            per_scenario[key[1]][sysname].append(r[sysname])

    def pool(rows):
        n_steps = len(T_RANGE) * len(rows)
        return {
            "sla_rate_pct": float(np.mean([r["sla_rate"] for r in rows])),
            "avg_latency_ms": float(np.mean([r["avg_latency_ms"] for r in rows])),
            "packet_loss_pct": float(np.mean([r["packet_loss_pct"] for r in rows])),
            "avg_cpu_pct": float(np.mean([r["avg_cpu"] for r in rows])),
            "scaling_actions_total": int(sum(r["actions"] for r in rows)),
            "overprov_pct": float(np.mean([r["overprov_pct"] for r in rows])),
            "n_series": len(rows),
            "n_steps_total": n_steps,
        }

    result = {
        "assumptions": "A1-A6, see autoscale_sim.py header.",
        "pooled": {k: pool(v) for k, v in agg.items()},
        "per_scenario": {sc: {k: pool(v) for k, v in d.items()} for sc, d in per_scenario.items()},
    }
    with open(os.path.join(OUTDIR, "autoscale_sim_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("saved autoscale_sim_results.json")
    for k, v in result["pooled"].items():
        print(k, {m: round(x, 2) if isinstance(x, float) else x for m, x in v.items()})
    for sc, d in result["per_scenario"].items():
        print(sc, {k: round(v["sla_rate_pct"], 2) for k, v in d.items()}, "SLA%")


if __name__ == "__main__":
    main()
