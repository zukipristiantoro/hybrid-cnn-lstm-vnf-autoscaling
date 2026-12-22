"""CPU analysis for Reviewer 1 follow-up comments (R1#5, #22, #26, #30).

1. IQR bounds per feature (Q1/Q3, 1.5*IQR, fitted on pooled TRAIN
   segments) + flagged / would-replace counts with percentages.
2. Split/window count tables per series and per group.
3. Paired t-test CIs (Newey-West, from retrain_results.json), per-series
   paired test (18 paired means, df=17), and a moving-block bootstrap
   CI (block length 60 windows, 2000 resamples) for the Hybrid-LSTM
   step-60 MAE gap, from test_predictions.npz.
4. Replication stream check: recompute per-replication CPU means.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval  # noqa: E402

OUT = os.path.join(train_eval.OUTDIR, "r1_analysis_results.json")
FEATURES = train_eval.FEATURES


def iqr_bounds():
    series = train_eval.load_series()
    segs = {k: train_eval.split_segments(v) for k, v in series}
    train_all = np.concatenate([s[0] for s in segs.values()], axis=0)
    q1 = np.percentile(train_all, 25, axis=0)
    q3 = np.percentile(train_all, 75, axis=0)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = {}
    for f in range(len(FEATURES)):
        out[FEATURES[f]] = {
            "Q1": round(float(q1[f]), 4), "Q3": round(float(q3[f]), 4),
            "IQR": round(float(iqr[f]), 4),
            "lo": round(float(lo[f]), 4), "hi": round(float(hi[f]), 4),
        }
    return out, series, segs


def count_tables(series, segs):
    # per series: raw 2880 -> train 2016 / val 432 / test 432
    # windows = seg_len - win - hor = seg_len - 120
    per_series = {
        "raw_per_series": 2880,
        "train_samples": 2016, "val_samples": 432, "test_samples": 432,
        "train_windows": 2016 - 120, "val_windows": 432 - 120,
        "test_windows": 432 - 120,
        "boundary_samples_per_segment": 120,
    }
    # per group (VNF x scenario = 3 replications)
    groups = {}
    for (vnf, sc, rep), v in series:
        g = groups.setdefault(f"{vnf}/{sc}", {"series": 0, "raw": 0})
        g["series"] += 1
        g["raw"] += 2880
    for g in groups.values():
        g["train_samples"] = g["series"] * 2016
        g["val_samples"] = g["series"] * 432
        g["test_samples"] = g["series"] * 432
        g["train_windows"] = g["series"] * (2016 - 120)
        g["val_windows"] = g["series"] * (432 - 120)
        g["test_windows"] = g["series"] * (432 - 120)
    totals = {
        "n_series": len(series), "raw_total": 51840,
        "train_samples": 18 * 2016, "val_samples": 18 * 432,
        "test_samples": 18 * 432,
        "train_windows": 34128, "val_windows": 5616, "test_windows": 5616,
        "total_windows": 45360,
        "test_raw_observations": 18 * 432,
        "test_windows_vs_raw_diff": 18 * 432 - 5616,
    }
    return per_series, groups, totals


def ttest_extras():
    r = json.load(open(os.path.join(train_eval.OUTDIR, "retrain_results.json")))
    t = r["ttest_hybrid_vs_lstm_step60"]
    z = 1.9604  # t critical, df=5615
    ci = [t["mean_diff"] - z * t["se"], t["mean_diff"] + z * t["se"]]
    t2 = r["ttest_hybrid_vs_cnn_step60"]
    ci2 = [t2["mean_diff"] - z * t2["se"], t2["mean_diff"] + z * t2["se"]]
    # per-series paired test from test_predictions.npz
    zdata = np.load(os.path.join(train_eval.OUTDIR, "test_predictions.npz"))
    y_true = zdata["y_true"][:, -1]
    ah = np.abs(zdata["y_pred_hybrid"][:, -1] - y_true)
    al = np.abs(zdata["y_pred_lstm"][:, -1] - y_true)
    d = ah - al  # 5,616 per-window differences, ordered series by series
    assert len(d) == 5616
    per_series = d.reshape(18, 312).mean(axis=1)
    from scipy import stats
    ts = stats.ttest_rel(
        np.abs(zdata["y_pred_hybrid"][:, -1].reshape(18, 312) - y_true.reshape(18, 312)).mean(axis=1),
        np.abs(zdata["y_pred_lstm"][:, -1].reshape(18, 312) - y_true.reshape(18, 312)).mean(axis=1),
    )
    # moving-block bootstrap on per-window differences, block=60, 2000 reps
    rng = np.random.default_rng(42)
    n = len(d)
    bl = 60
    nblocks = int(np.ceil(n / bl))
    boots = []
    for _ in range(2000):
        starts = rng.integers(0, n - bl + 1, size=nblocks)
        sample = np.concatenate([d[s:s + bl] for s in starts])[:n]
        boots.append(sample.mean())
    boots = np.array(boots)
    bci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return {
        "nw_ci_hybrid_minus_lstm_step60": [round(ci[0], 3), round(ci[1], 3)],
        "nw_ci_hybrid_minus_cnn_step60": [round(ci2[0], 3), round(ci2[1], 3)],
        "per_series_mean_diff": round(float(per_series.mean()), 3),
        "per_series_sd_diff": round(float(per_series.std(ddof=1)), 3),
        "per_series_min_max": [round(float(per_series.min()), 3), round(float(per_series.max()), 3)],
        "per_series_ttest": {"t": round(float(ts.statistic), 3), "df": 17,
                             "p": float(ts.pvalue),
                             "mean_diff": round(float(per_series.mean()), 3)},
        "block_bootstrap_ci_2000_bl60": [round(bci[0], 3), round(bci[1], 3)],
        "per_series_diffs": [round(float(x), 3) for x in per_series],
    }


def main():
    bounds, series, segs = iqr_bounds()
    r = json.load(open(os.path.join(train_eval.OUTDIR, "retrain_results.json")))
    p = r["protocol"]
    total_pts = 51840
    flagged = p["iqr_flagged_per_feature"]
    repl = p["iqr_would_replace_literal_rule_per_feature"]
    iqr_table = {}
    for f in FEATURES:
        iqr_table[f] = {
            **bounds[f],
            "flagged": flagged[f],
            "flagged_pct_of_feature": round(100 * flagged[f] / total_pts, 2),
            "would_replace": repl[f],
            "would_replace_pct_of_feature": round(100 * repl[f] / total_pts, 2),
        }
    per_series, groups, totals = count_tables(series, segs)
    # replication stream check: CPU mean per replication (all series)
    rep_means = {}
    for (vnf, sc, rep), v in series:
        rep_means.setdefault(rep, []).append(float(v[:, 0].mean()))
    rep_summary = {f"rep{rep}": {"n_series": len(v), "cpu_mean": round(float(np.mean(v)), 2),
                                 "cpu_mean_min": round(float(np.min(v)), 2),
                                 "cpu_mean_max": round(float(np.max(v)), 2)}
                   for rep, v in sorted(rep_means.items())}
    out = {
        "iqr_bounds_and_counts": iqr_table,
        "iqr_flagged_total": p["iqr_flagged_total"],
        "iqr_would_replace_total": p["iqr_would_replace_literal_rule_total"],
        "iqr_replacements_applied": p["iqr_replacements_applied"],
        "count_tables": {"per_series": per_series, "per_group": groups, "totals": totals},
        "ttest_extras": ttest_extras(),
        "replication_cpu_means": rep_summary,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
