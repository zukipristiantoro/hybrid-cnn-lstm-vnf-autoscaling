#!/usr/bin/env python3
"""
Retrain LSTM-only, CNN-only and Hybrid CNN-LSTM on the synthetic VNF dataset.

Protocol follows the paper's Methods (Google Doc 1obUU21kfRC8Qym1EkTelhO4NeA6n7pra5CcupjdipuU)
exactly; every deviation/assumption is listed in retrain_report.md and retrain_results.json.

Design (from the Doc):
  * Target: CPU usage only. Inputs: 8 features (CPU, Memory, Network RX/TX,
    Disk Read/Write, Packet Loss, Latency).
  * Min-Max scaling to [0,1], fitted on the TRAINING segments only.
  * Input window 60 steps [t-60..t-1], direct multi-step output 60 steps
    [t+1..t+60] (Doc formula 3, literal reading).
  * Per-series chronological split: train first 70%, val next 15%, test last 15%.
    Windows are formed WITHIN each segment (no cross-boundary windows).
  * Hybrid: Conv1D(64,k3,ReLU,same) -> Conv1D(128,k3,ReLU,same) -> MaxPool1D(2)
    -> Dropout(0.2) -> LSTM(100, return-sequences, dropout 0.2) -> LSTM(50,
    dropout 0.2) -> Dense(50, ReLU, L2=0.001) -> Dropout(0.2) -> Dense(60, linear).
  * Adam lr=0.001, MSE loss, batch 32, max 100 epochs, early stopping
    (patience 10 on val loss), ReduceLROnPlateau (factor 0.5, patience 5).
  * LSTM-only and CNN-only mirror the corresponding half of the hybrid
    (Doc does not specify baseline architectures in detail; see README).
  * 5-fold time-series CV was used in the paper for hyperparameter tuning only;
    it is NOT re-run here: the Doc's stated best hyperparameters are used.
  * Metrics on the test set in CPU percentage points, primary = step-60
    (t+60, "30 minutes ahead", Table 3); pooled over all 60 horizons also
    reported. Paired t-test on absolute errors with Newey-West HAC standard
    errors (Bartlett kernel, Newey-West 1994 lag rule), two-sided, alpha 0.05.

Usage:
  python3 train_eval.py --timing     # 1 epoch per model, time estimates only
  python3 train_eval.py --full       # full training + evaluation
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd

SEED = 42
DATA = os.path.expanduser(
    "~/workspace/goals/hybrid-cnn-lstm-vnf-paper-revision/files/vnf_synthetic_dataset.csv"
)
OUTDIR = os.path.expanduser(
    "~/workspace/goals/hybrid-cnn-lstm-vnf-paper-revision/files/retrain"
)
FEATURES = [
    "cpu_usage", "memory_usage", "network_rx_mbps", "network_tx_mbps",
    "disk_read_mbs", "disk_write_mbs", "packet_loss_pct", "latency_ms",
]
TARGET_IDX = 0  # cpu_usage
WIN = 60        # input window (steps)
HOR = 60        # output horizon (steps)
BATCH = 32
MAX_EPOCHS = 100
LR = 0.001
ES_PATIENCE = 10
RLROP_PATIENCE = 5
RLROP_FACTOR = 0.5


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)


def load_series():
    """Return list of (key, values ndarray [2880, 8]) in deterministic order."""
    df = pd.read_csv(DATA)
    series = []
    for key, g in sorted(df.groupby(["vnf_type", "scenario", "replication"])):
        g = g.sort_values("timestamp")
        assert len(g) == 2880, (key, len(g))
        series.append((key, g[FEATURES].to_numpy(dtype=np.float64)))
    return series


def split_segments(values, train_frac=0.70, val_frac=0.15):
    n = len(values)
    # round(), not int(): float 2880*0.70 is 2015.999... and int() would
    # silently give 2015 instead of the specified 2016.
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)
    return values[:n_train], values[n_train:n_train + n_val], values[n_train + n_val:]


def iqr_diagnostic(train_segments, all_segments):
    """IQR rule from the paper, run as a DIAGNOSTIC ONLY (see note below).

    A point outside [Q1-1.5*IQR, Q3+1.5*IQR] (bounds fitted on train) is
    counted as flagged. The paper's literal replacement rule (isolated in
    time AND no corresponding increase in related features, judged here as
    no related feature exceeding its local ±30-step median by >10% of its
    train IQR) is also evaluated, giving a "would-replace" count.

    NOTE — why nothing is replaced: the synthetic generator injects NO
    measurement artifacts (verified by reading
    generate_vnf_synthetic_dataset.py). The flagged points are genuine
    simulated signal — e.g. the whole meaningful packet-loss tail
    (IQR bound 0.035% vs genuine values up to 1.13%, loss only appears
    under high CPU by construction) and the lognormal disk-I/O tails.
    Replacing them would distort the data and break consistency with
    Table 2, which was recomputed from the raw CSV. So the procedure is
    applied, finds no genuine artifacts, and replaces 0 points.
    Returns dict of diagnostic counts.
    """
    train_all = np.concatenate(train_segments, axis=0)
    q1 = np.percentile(train_all, 25, axis=0)
    q3 = np.percentile(train_all, 75, axis=0)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged_counts = {f: 0 for f in FEATURES}
    would_replace = {f: 0 for f in FEATURES}
    for seg in all_segments:
        flagged = (seg < lo) | (seg > hi)  # [T, F]
        flagged[:, iqr == 0] = False  # degenerate bounds: skip
        for f in range(len(FEATURES)):
            flagged_counts[FEATURES[f]] += int(flagged[:, f].sum())
        for t in range(len(seg)):
            for f in range(len(FEATURES)):
                if not flagged[t, f]:
                    continue
                iso = True
                if t > 0 and flagged[t - 1, f]:
                    iso = False
                if t < len(seg) - 1 and flagged[t + 1, f]:
                    iso = False
                coinc = False
                for f2 in range(len(FEATURES)):
                    if f2 == f:
                        continue
                    a = max(0, t - 30)
                    b = min(len(seg), t + 31)
                    local = np.delete(seg[a:b, f2], t - a)
                    if seg[t, f2] > np.median(local) + 0.10 * iqr[f2]:
                        coinc = True
                        break
                if iso and not coinc and 2 <= t < len(seg) - 2:
                    would_replace[FEATURES[f]] += 1
    return {
        "iqr_flagged_total": int(sum(flagged_counts.values())),
        "iqr_flagged_per_feature": flagged_counts,
        "iqr_would_replace_literal_rule_total": int(sum(would_replace.values())),
        "iqr_would_replace_literal_rule_per_feature": would_replace,
        "iqr_replacements_applied": 0,
        "iqr_note": (
            "IQR procedure applied as diagnostic only. No points replaced: "
            "the synthetic generator injects no measurement artifacts; "
            "flagged points are genuine simulated signal (packet-loss tail, "
            "lognormal disk tails, latency saturation tail). Replacing them "
            "would distort the data and break consistency with Table 2, "
            "which was recomputed from the raw CSV."
        ),
    }


def make_windows(seg, win=WIN, hor=HOR):
    """Literal Doc formula 3: input [t-win..t-1], output [t+1..t+hor]."""
    n = len(seg)
    idx = np.arange(win, n - hor)  # t values; t-hor <= n-1
    X = np.stack([seg[t - win:t] for t in idx])
    y = np.stack([seg[t + 1:t + 1 + hor, TARGET_IDX] for t in idx])
    return X, y


def build_datasets():
    """Returns dict with train/val/test (X, y) as float32, scaler (min, range),
    and counts. y is CPU only, scaled; X is all 8 features, scaled."""
    series = load_series()
    segs = {k: split_segments(v) for k, v in series}
    train_segs = [s[0] for s in segs.values()]
    all_segs = [s for tup in segs.values() for s in tup]
    # forward fill: no NaNs in this dataset (verified); keep the step for fidelity
    for seg in all_segs:
        assert not np.isnan(seg).any()
    n_repl = iqr_diagnostic(train_segs, all_segs)
    # Min-Max fitted on pooled TRAIN segments only
    train_all = np.concatenate(train_segs, axis=0)
    mn = train_all.min(axis=0)
    mx = train_all.max(axis=0)
    rng = mx - mn
    assert (rng > 0).all()

    def scale(a):
        return (a - mn) / rng

    data = {}
    for split, j in [("train", 0), ("val", 1), ("test", 2)]:
        Xs, ys = [], []
        for k, v in series:
            seg = scale(segs[k][j])
            X, y = make_windows(seg)
            Xs.append(X)
            ys.append(y)
        data[split] = (
            np.concatenate(Xs).astype(np.float32),
            np.concatenate(ys).astype(np.float32),
        )
    info = {
        "n_series": len(series),
        "train_windows": int(data["train"][0].shape[0]),
        "val_windows": int(data["val"][0].shape[0]),
        "test_windows": int(data["test"][0].shape[0]),
        **n_repl,
        "scaler_min": mn.tolist(),
        "scaler_max": mx.tolist(),
    }
    return data, info


# ---------------------------------------------------------------- models
def build_models():
    import torch
    import torch.nn as nn

    class Hybrid(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(8, 64, 3, padding=1)
            self.conv2 = nn.Conv1d(64, 128, 3, padding=1)
            self.pool = nn.MaxPool1d(2)
            self.drop = nn.Dropout(0.2)
            self.lstm1 = nn.LSTM(128, 100, batch_first=True)
            self.lstm2 = nn.LSTM(100, 50, batch_first=True)
            self.dense = nn.Linear(50, 50)
            self.out = nn.Linear(50, HOR)

        def forward(self, x):
            x = torch.relu(self.conv1(x.transpose(1, 2)))
            x = torch.relu(self.conv2(x))
            x = self.pool(x)
            x = self.drop(x)
            x = x.transpose(1, 2)
            x = self.drop(x)
            x, _ = self.lstm1(x)
            x = self.drop(x)
            _, (h, _) = self.lstm2(x)
            x = torch.relu(self.dense(h[-1]))
            x = self.drop(x)
            return self.out(x)

    class LSTMOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.drop = nn.Dropout(0.2)
            self.lstm1 = nn.LSTM(8, 100, batch_first=True)
            self.lstm2 = nn.LSTM(100, 50, batch_first=True)
            self.dense = nn.Linear(50, 50)
            self.out = nn.Linear(50, HOR)

        def forward(self, x):
            x = self.drop(x)
            x, _ = self.lstm1(x)
            x = self.drop(x)
            _, (h, _) = self.lstm2(x)
            x = torch.relu(self.dense(h[-1]))
            x = self.drop(x)
            return self.out(x)

    class CNNOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(8, 64, 3, padding=1)
            self.conv2 = nn.Conv1d(64, 128, 3, padding=1)
            self.pool = nn.MaxPool1d(2)
            self.drop = nn.Dropout(0.2)
            self.dense = nn.Linear(30 * 128, 50)
            self.out = nn.Linear(50, HOR)

        def forward(self, x):
            x = torch.relu(self.conv1(x.transpose(1, 2)))
            x = torch.relu(self.conv2(x))
            x = self.pool(x)
            x = self.drop(x)
            x = x.flatten(1)
            x = torch.relu(self.dense(x))
            x = self.drop(x)
            return self.out(x)

    return {"lstm": LSTMOnly, "cnn": CNNOnly, "hybrid": Hybrid}


def train_one(name, ModelCls, data, timing_only=False):
    import torch
    import torch.nn as nn

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    model = ModelCls()
    # L2 (0.001) on the Dense(50) kernel only, as in the paper; rest no decay.
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if n == "dense.weight":
            decay.append(p)
        else:
            no_decay.append(p)
    opt = torch.optim.Adam(
        [{"params": decay, "weight_decay": 0.001}, {"params": no_decay}],
        lr=LR,
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=RLROP_FACTOR, patience=RLROP_PATIENCE
    )
    loss_fn = nn.MSELoss()
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    gen = torch.Generator().manual_seed(SEED)
    train_dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(Xtr), torch.from_numpy(ytr)
        ),
        batch_size=BATCH, shuffle=True, generator=gen,
    )
    Xva_t = torch.from_numpy(Xva)
    yva_t = torch.from_numpy(yva)

    def eval_loss():
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(Xva_t), 1024):
                pr = model(Xva_t[i:i + 1024])
                tot += loss_fn(pr, yva_t[i:i + 1024]).item() * len(pr)
                cnt += len(pr)
        return tot / cnt

    t0 = time.time()
    epoch_times = []
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    bad = 0
    history = []
    epochs_run = 1 if timing_only else MAX_EPOCHS
    for ep in range(epochs_run):
        et0 = time.time()
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        vl = eval_loss()
        sched.step(vl)
        epoch_times.append(time.time() - et0)
        history.append({"epoch": ep + 1, "val_mse": vl,
                        "lr": opt.param_groups[0]["lr"]})
        if vl < best_val - 1e-12:
            best_val, best_epoch = vl, ep + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= ES_PATIENCE and not timing_only:
                break
    total_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "model": model, "best_val_mse": best_val, "best_epoch": best_epoch,
        "epochs_run": len(history), "epoch_times": epoch_times,
        "total_time_s": total_time, "history": history,
    }


def predict(model, X):
    import torch
    model.eval()
    outs = []
    Xt = torch.from_numpy(X)
    with torch.no_grad():
        for i in range(0, len(Xt), 1024):
            outs.append(model(Xt[i:i + 1024]).numpy())
    return np.concatenate(outs)


def metrics(y_true, y_pred):
    """y in CPU percentage points. Returns MAE/RMSE/MAPE/R2/SMAPE."""
    e = y_pred - y_true
    ae = np.abs(e)
    mae = float(ae.mean())
    rmse = float(np.sqrt((e ** 2).mean()))
    mape = float((ae / np.abs(y_true)).mean() * 100)
    ss_res = float((e ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = float(1 - ss_res / ss_tot)
    smape = float((2 * ae / (np.abs(y_true) + np.abs(y_pred))).mean() * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2, "SMAPE": smape}


def newey_west_ttest(d, two_sided=True):
    """Paired t-test on differences d with Newey-West HAC standard errors.

    Bartlett kernel, lag L = floor(4*(n/100)^(2/9)) (Newey & West 1994).
    Returns dict(t, df, lag, n, mean_diff, se, p).
    """
    from scipy import stats
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    L = int(4 * (n / 100.0) ** (2 / 9))
    dc = d - d.mean()
    gamma0 = float((dc ** 2).mean())
    lrv = gamma0
    for j in range(1, L + 1):
        w = 1 - j / (L + 1)
        gj = float((dc[j:] * dc[:-j]).mean())
        lrv += 2 * w * gj
    se = math.sqrt(max(lrv, 0.0) / n)
    t = float(d.mean() / se) if se > 0 else float("nan")
    df = n - 1
    p = float(2 * stats.t.sf(abs(t), df)) if two_sided else float(
        stats.t.sf(abs(t), df)
    )
    return {
        "t": t, "df": int(df), "lag": int(L), "n": int(n),
        "mean_diff": float(d.mean()), "se": float(se), "p": p,
        "two_sided": bool(two_sided), "alpha": 0.05,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    assert args.timing ^ args.full, "pass exactly one of --timing / --full"
    set_seeds()
    os.makedirs(OUTDIR, exist_ok=True)
    import torch
    print("torch", torch.__version__, "| threads:", torch.get_num_threads())
    t0 = time.time()
    data, info = build_datasets()
    print("data:", {k: v for k, v in info.items() if k not in ("scaler_min", "scaler_max")})
    print("shapes:", {k: v[0].shape for k, v in data.items()})
    print(f"data prep: {time.time()-t0:.1f}s")
    models = build_models()
    results = {"protocol": info, "timing_only": bool(args.timing)}
    cpu_min, cpu_rng = info["scaler_min"][0], info["scaler_max"][0] - info["scaler_min"][0]

    def inv(y_scaled):
        return y_scaled * cpu_rng + cpu_min

    order = ["lstm", "cnn", "hybrid"]
    preds = {}
    for name in order:
        r = train_one(name, models[name], data, timing_only=args.timing)
        ep_t = float(np.mean(r["epoch_times"]))
        est_100 = ep_t * 100
        print(f"[{name}] epochs={r['epochs_run']} best_epoch={r['best_epoch']} "
              f"best_val_mse={r['best_val_mse']:.6f} "
              f"mean_epoch_s={ep_t:.1f} est_100ep_min={est_100/60:.1f} "
              f"total_s={r['total_time_s']:.1f}")
        results[name] = {
            "best_val_mse_scaled": r["best_val_mse"],
            "best_epoch": r["best_epoch"],
            "epochs_run": r["epochs_run"],
            "mean_epoch_s": ep_t,
            "est_100_epochs_min": est_100 / 60,
            "total_time_s": r["total_time_s"],
            "history": r["history"],
        }
        if args.timing:
            continue
        torch.save(r["model"].state_dict(), os.path.join(OUTDIR, f"{name}.pt"))
        y_true = inv(data["test"][1])
        y_pred = inv(predict(r["model"], data["test"][0]))
        preds[name] = (y_true, y_pred)
        # primary: step-60 (t+60); also pooled over all 60 horizons
        results[name]["metrics_step60"] = metrics(y_true[:, -1], y_pred[:, -1])
        results[name]["metrics_pooled"] = metrics(
            y_true.ravel(), y_pred.ravel()
        )
        # per-horizon RMSE at a few horizons for context
        results[name]["rmse_by_horizon"] = {
            f"h{h}": float(np.sqrt(((y_pred[:, h - 1] - y_true[:, h - 1]) ** 2).mean()))
            for h in (1, 10, 30, 60)
        }
        print(f"[{name}] step60:", results[name]["metrics_step60"])
        print(f"[{name}] pooled:", results[name]["metrics_pooled"])

    if not args.timing:
        y_true = preds["hybrid"][0]
        # t-tests on absolute errors; primary = step-60, secondary = pooled
        for label, sl in [("step60", slice(-1, None)), ("pooled", slice(None))]:
            ah = np.abs(preds["hybrid"][1][:, sl] - y_true[:, sl])
            al = np.abs(preds["lstm"][1][:, sl] - y_true[:, sl])
            ac = np.abs(preds["cnn"][1][:, sl] - y_true[:, sl])
            results[f"ttest_hybrid_vs_lstm_{label}"] = newey_west_ttest(
                (ah - al).ravel()
            )
            results[f"ttest_hybrid_vs_cnn_{label}"] = newey_west_ttest(
                (ah - ac).ravel()
            )
            print(f"t-test hybrid vs lstm ({label}):",
                  results[f"ttest_hybrid_vs_lstm_{label}"])
            print(f"t-test hybrid vs cnn ({label}):",
                  results[f"ttest_hybrid_vs_cnn_{label}"])
        np.savez_compressed(
            os.path.join(OUTDIR, "test_predictions.npz"),
            **{f"y_true": y_true,
               **{f"y_pred_{k}": v[1] for k, v in preds.items()}},
        )
    results["wall_time_s"] = time.time() - t0
    with open(os.path.join(OUTDIR, "retrain_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved retrain_results.json; wall time %.1f min" % (results["wall_time_s"] / 60))


if __name__ == "__main__":
    main()
