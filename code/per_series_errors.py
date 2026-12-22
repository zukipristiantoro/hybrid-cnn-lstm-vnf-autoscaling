"""Per-series step-60 forecast errors by scenario and VNF type (Reviewer 2 round).

Reads test_predictions.npz (5,616 windows, 312 per series, series in sorted
order) and computes step-60 MAE/RMSE per series for LSTM, CNN and Hybrid,
then aggregates by scenario, by VNF type, and pooled. No training.

Writes per_series_errors.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval  # noqa: E402

OUTDIR = train_eval.OUTDIR


def main():
    z = np.load(os.path.join(OUTDIR, "test_predictions.npz"))
    yt = z["y_true"][:, 59]
    preds = {m: z[f"y_pred_{m}"][:, 59] for m in ("lstm", "cnn", "hybrid")}
    series = train_eval.load_series()
    assert len(series) == 18
    per_series = []
    for s, (key, _) in enumerate(series):
        sl = slice(s * 312, (s + 1) * 312)
        row = {"vnf": key[0], "scenario": key[1], "replication": key[2]}
        for m, p in preds.items():
            e = np.abs(p[sl] - yt[sl])
            row[m] = {"MAE": float(e.mean()),
                      "RMSE": float(np.sqrt(((p[sl] - yt[sl]) ** 2).mean()))}
        per_series.append(row)

    def agg(field):
        out = {}
        for val in sorted({r[field] for r in per_series}):
            sub = [r for r in per_series if r[field] == val]
            out[val] = {m: {"MAE": float(np.mean([r[m]["MAE"] for r in sub])),
                            "RMSE": float(np.mean([r[m]["RMSE"] for r in sub]))}
                        for m in ("lstm", "cnn", "hybrid")}
        return out

    result = {
        "per_series": per_series,
        "by_scenario": agg("scenario"),
        "by_vnf": agg("vnf"),
        "pooled": {m: {"MAE": float(np.mean([r[m]["MAE"] for r in per_series])),
                       "RMSE": float(np.mean([r[m]["RMSE"] for r in per_series]))}
                   for m in ("lstm", "cnn", "hybrid")},
    }
    with open(os.path.join(OUTDIR, "per_series_errors.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("by_scenario:")
    for sc, d in result["by_scenario"].items():
        print(f"  {sc}: " + ", ".join(f"{m} {d[m]['MAE']:.2f}" for m in ("lstm", "cnn", "hybrid")))
    print("by_vnf:")
    for v, d in result["by_vnf"].items():
        print(f"  {v}: " + ", ".join(f"{m} {d[m]['MAE']:.2f}" for m in ("lstm", "cnn", "hybrid")))
    print("saved per_series_errors.json")


if __name__ == "__main__":
    main()
