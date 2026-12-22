"""ACF/PACF of CPU usage for the reviewer response (R1-10).

Computes the autocorrelation and partial autocorrelation of the CPU Usage
feature at lags 1..120 for each of the 18 series (2,880 samples each) and
reports the mean across series (with min/max range). PACF via the
Levinson-Durbin recursion on the Yule-Walker equations (no statsmodels
dependency). Significance bound for a single series: +/-1.96/sqrt(2880)
= +/-0.0365. Writes acf_pacf_results.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval  # noqa: E402


def acf(x, max_lag):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float((x * x).sum())
    return np.array([float((x[: len(x) - h] * x[h:]).sum() / denom) for h in range(max_lag + 1)])


def pacf_from_acf(r, max_lag):
    """Levinson-Durbin: pacf[k] is the k-th partial autocorrelation."""
    pacf = np.zeros(max_lag + 1)
    pacf[0] = 1.0
    phi = np.zeros(max_lag + 1)
    phi[1] = r[1]
    pacf[1] = r[1]
    for k in range(2, max_lag + 1):
        num = r[k] - sum(phi[j] * r[k - j] for j in range(1, k))
        den = 1.0 - sum(phi[j] * r[j] for j in range(1, k))
        a_kk = num / den
        new = phi.copy()
        for j in range(1, k):
            new[j] = phi[j] - a_kk * phi[k - j]
        new[k] = a_kk
        phi = new
        pacf[k] = a_kk
    return pacf


def main():
    series = train_eval.load_series()
    max_lag = 120
    acfs, pacfs = [], []
    for key, values in series:
        r = acf(values[:, 0], max_lag)
        acfs.append(r)
        pacfs.append(pacf_from_acf(r, max_lag))
    acfs = np.array(acfs)
    pacfs = np.array(pacfs)
    bound = 1.96 / np.sqrt(2880)
    lags = [1, 5, 10, 20, 30, 40, 60, 80, 120]
    out = {
        "n_series": len(series),
        "n_samples_per_series": 2880,
        "significance_bound_single_series": round(float(bound), 4),
        "acf_mean": {f"lag{h}": round(float(acfs[:, h].mean()), 3) for h in lags},
        "acf_min": {f"lag{h}": round(float(acfs[:, h].min()), 3) for h in lags},
        "acf_max": {f"lag{h}": round(float(acfs[:, h].max()), 3) for h in lags},
        "pacf_mean": {f"lag{h}": round(float(pacfs[:, h].mean()), 3) for h in lags},
        "pacf_min": {f"lag{h}": round(float(pacfs[:, h].min()), 3) for h in lags},
        "pacf_max": {f"lag{h}": round(float(pacfs[:, h].max()), 3) for h in lags},
    }
    with open(os.path.join(train_eval.OUTDIR, "acf_pacf_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("significance bound (single series): +/-%.4f" % bound)
    print("lag | ACF mean [min, max] | PACF mean [min, max]")
    for h in lags:
        print(f"{h:3d} | {acfs[:, h].mean():+.3f} [{acfs[:, h].min():+.3f}, {acfs[:, h].max():+.3f}] | "
              f"{pacfs[:, h].mean():+.3f} [{pacfs[:, h].min():+.3f}, {pacfs[:, h].max():+.3f}]")
    # first lag where mean |ACF| falls below the bound
    below = [h for h in range(1, 121) if abs(acfs[:, h].mean()) < bound]
    print("first lag with mean |ACF| below bound:", below[0] if below else "none up to 120")


if __name__ == "__main__":
    main()
