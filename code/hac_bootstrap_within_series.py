"""Within-series HAC + moving-block bootstrap (JINRPL Round 3, R3-17).

Recomputes the step-60 paired comparisons so that lagged covariances and
bootstrap blocks never cross series boundaries. The original implementation
(train_eval.newey_west_ttest and r1_analysis.py) operated on the pooled,
series-concatenated difference array, so 17 series boundaries contributed
cross-series lag pairs / blocks.

Data: predictions/test_predictions.npz (5,616 windows = 18 series x 312,
ordered series by series), step-60 absolute errors.

HAC: Bartlett kernel, lag L = floor(4*(n/100)**(2/9)) = 9 for n = 5,616
(Newey & West 1994 automatic rule). gamma_j sums only within-series pairs
(divided by n, as in the original estimator). SE = sqrt(LRV/n); the
t statistic uses the t reference distribution with df = n - 1, as before.

Bootstrap: moving blocks of length 60 drawn within each series
(starts uniform on 0..312-60), 6 blocks per series truncated to 312,
pooled over the 18 series; 2,000 resamples, seed 42; percentile 95% CI.
"""
import json
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "arsip-reproduksibilitas", "predictions",
                   "test_predictions.npz")
N_SERIES, N_WIN = 18, 312


def hac_within(d2):
    """d2: (n_series, n_win) per-window values. Returns HAC mean inference."""
    n = d2.size
    mean = float(d2.mean())
    dc = d2 - mean
    lag = int(4 * (n / 100.0) ** (2 / 9))
    lrv = float((dc ** 2).sum() / n)
    for j in range(1, lag + 1):
        w = 1 - j / (lag + 1)
        gj = float((dc[:, j:] * dc[:, :-j]).sum() / n)
        lrv += 2 * w * gj
    se = math.sqrt(max(lrv, 0.0) / n)
    t = mean / se if se > 0 else float("nan")
    return {"mean": mean, "se": se, "t": float(t), "df": int(n - 1),
            "lag": lag, "n": int(n),
            "p_two_sided": float(2 * stats.t.sf(abs(t), n - 1)),
            "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


def bootstrap_within(d2, reps=2000, block=60, seed=42):
    rng = np.random.default_rng(seed)
    nblocks = int(math.ceil(N_WIN / block))
    boots = []
    for _ in range(reps):
        parts = []
        for s in range(N_SERIES):
            starts = rng.integers(0, N_WIN - block + 1, size=nblocks)
            parts.append(np.concatenate(
                [d2[s, st:st + block] for st in starts])[:N_WIN])
        boots.append(np.concatenate(parts).mean())
    boots = np.array(boots)
    return {"reps": reps, "block": block, "seed": seed,
            "ci95_percentile": [float(np.percentile(boots, 2.5)),
                                float(np.percentile(boots, 97.5))]}


def main():
    z = np.load(NPZ)
    yt = z["y_true"][:, 59].astype(np.float64)
    ae = {m: np.abs(yt - z[f"y_pred_{m}"][:, 59].astype(np.float64))
          .reshape(N_SERIES, N_WIN)
          for m in ("lstm", "cnn", "hybrid")}
    out = {"protocol": "within-series HAC (Bartlett, lag 9) and within-series "
                       "moving-block bootstrap (block 60, 2000 reps, seed 42); "
                       "no lag pair or block crosses a series boundary",
           "mae_ci95_hac": {}, "paired": {}}
    for m, v in ae.items():
        r = hac_within(v)
        out["mae_ci95_hac"][m] = {"mae": r["mean"], "ci95": r["ci95"],
                                  "se": r["se"]}
    for name, d in (("hybrid_minus_lstm", ae["hybrid"] - ae["lstm"]),
                    ("hybrid_minus_cnn", ae["hybrid"] - ae["cnn"])):
        r = hac_within(d)
        r["bootstrap"] = bootstrap_within(d)
        out["paired"][name] = r
    path = os.path.join(HERE, "hac_bootstrap_within_series_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
