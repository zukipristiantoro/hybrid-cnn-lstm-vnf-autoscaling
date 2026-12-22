#!/usr/bin/env python3
"""Window-length comparison for the VNF paper (Reviewer 1, comment 3).

Trains the Hybrid CNN-LSTM and the standalone LSTM at input windows
30 / 60 / 120 steps (15 / 30 / 60 minutes of history) with the output
horizon fixed at 60 steps (30 minutes ahead), using exactly the protocol
of files/retrain/train_eval.py: per-series chronological 70/15/15 split,
windows within segments only, Min-Max fitted on pooled TRAIN segments,
seed 42 everywhere, Adam lr=0.001, MSE, batch 32, max 100 epochs, early
stopping (patience 10 on val loss), ReduceLROnPlateau (factor 0.5,
patience 5), L2 0.001 on the Dense(50) kernel only, dropout 0.2.

Fair comparison: all three window lengths are evaluated on the SAME
common test windows (t in [120, n-60) of each test segment, 252 windows
per series, 4,536 in total), so differences reflect the window length,
not different evaluation sets. The window-60 numbers on the full test
set (312 windows/series, 5,616 total) are already in
retrain_results.json from the CPU re-run.

Usage (on the Colab T4 session):
    python3 window_compare.py --data /content/vnf_synthetic_dataset.csv \
        --out /content/window_compare_out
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
FEATURES = [
    "cpu_usage", "memory_usage", "network_rx_mbps", "network_tx_mbps",
    "disk_read_mbs", "disk_write_mbs", "packet_loss_pct", "latency_ms",
]
TARGET_IDX = 0
HOR = 60
BATCH = 32
MAX_EPOCHS = 100
LR = 0.001
ES_PATIENCE = 10
RLROP_PATIENCE = 5
RLROP_FACTOR = 0.5


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)


def load_series(data_path):
    df = pd.read_csv(data_path)
    series = []
    for key, g in sorted(df.groupby(["vnf_type", "scenario", "replication"])):
        g = g.sort_values("timestamp")
        assert len(g) == 2880, (key, len(g))
        series.append((key, g[FEATURES].to_numpy(dtype=np.float64)))
    return series


def split_segments(values, train_frac=0.70, val_frac=0.15):
    n = len(values)
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)
    return values[:n_train], values[n_train:n_train + n_val], values[n_train + n_val:]


def make_windows(seg, win, hor=HOR, t_values=None):
    """Input [t-win..t-1], output [t+1..t+hor]. Default t: win..n-hor-1."""
    n = len(seg)
    idx = np.arange(win, n - hor) if t_values is None else np.asarray(t_values)
    X = np.stack([seg[t - win:t] for t in idx])
    y = np.stack([seg[t + 1:t + 1 + hor, TARGET_IDX] for t in idx])
    return X, y


def build_datasets(series, win):
    segs = {k: split_segments(v) for k, v in series}
    train_segs = [s[0] for s in segs.values()]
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
            X, y = make_windows(seg, win)
            Xs.append(X)
            ys.append(y)
        data[split] = (
            np.concatenate(Xs).astype(np.float32),
            np.concatenate(ys).astype(np.float32),
        )
    # Common test windows: t in [120, n-60) of each test segment, usable
    # by every window length (30/60/120). 252 per series, 4,536 total.
    common_t = np.arange(120, 432 - HOR)
    Xc, yc = [], []
    for k, v in series:
        seg = scale(segs[k][2])
        X, y = make_windows(seg, win, t_values=common_t)
        Xc.append(X)
        yc.append(y)
    data["test_common"] = (
        np.concatenate(Xc).astype(np.float32),
        np.concatenate(yc).astype(np.float32),
    )
    return data, {"scaler_min": mn.tolist(), "scaler_max": mx.tolist()}


def build_models(win):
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

    return {"lstm": LSTMOnly, "hybrid": Hybrid}


def train_one(name, ModelCls, data, device, max_epochs=MAX_EPOCHS):
    import torch
    import torch.nn as nn

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    model = ModelCls().to(device)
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
    Xva_t = torch.from_numpy(Xva).to(device)
    yva_t = torch.from_numpy(yva).to(device)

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
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    bad = 0
    history = []
    for ep in range(max_epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        vl = eval_loss()
        sched.step(vl)
        history.append({"epoch": ep + 1, "val_mse": vl,
                        "lr": opt.param_groups[0]["lr"]})
        print(f"  [{name}] epoch {ep + 1} val_mse={vl:.6f} "
              f"lr={opt.param_groups[0]['lr']:.6f}", flush=True)
        if vl < best_val - 1e-12:
            best_val, best_epoch = vl, ep + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= ES_PATIENCE:
                break
    total_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "model": model, "best_val_mse": best_val, "best_epoch": best_epoch,
        "epochs_run": len(history), "total_time_s": total_time,
        "history": history,
    }


def predict(model, X, device):
    import torch
    model.eval()
    outs = []
    Xt = torch.from_numpy(X).to(device)
    with torch.no_grad():
        for i in range(0, len(Xt), 1024):
            outs.append(model(Xt[i:i + 1024]).cpu().numpy())
    return np.concatenate(outs)


def metrics(y_true, y_pred):
    e = y_pred - y_true
    ae = np.abs(e)
    mae = float(ae.mean())
    rmse = float(np.sqrt((e ** 2).mean()))
    mape = float((ae / np.abs(y_true)).mean() * 100)
    ss_res = float((e ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = float(1 - ss_res / ss_tot)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/vnf_synthetic_dataset.csv")
    ap.add_argument("--out", default="/content/window_compare_out")
    ap.add_argument("--wins", type=int, nargs="+", default=[30, 60, 120])
    ap.add_argument("--models", nargs="+", default=["hybrid", "lstm"])
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = ap.parse_known_args()[0]  # parse_known_args: the Colab kernel
    # launcher appends its own "-f <kernel-json>" argument when the file
    # is executed with `colab exec -f`; ignore unknown args.
    set_seeds()
    os.makedirs(args.out, exist_ok=True)
    import torch
    import scipy
    import sklearn
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("torch", torch.__version__, "| device:", device,
          "| gpu:", torch.cuda.get_device_name(0) if device.type == "cuda" else "none",
          "| numpy", np.__version__, "| pandas", pd.__version__,
          "| scipy", scipy.__version__, "| sklearn", sklearn.__version__, flush=True)
    series = load_series(args.data)
    print("series:", len(series), "samples/series:", len(series[0][1]), flush=True)
    results = {
        "protocol": "train_eval.py, horizon fixed at 60 steps; "
                    "common test windows t in [120, 372) per test segment "
                    "(252/series, 4,536 total)",
        "device": str(device),
        "torch": torch.__version__,
        "seed": SEED,
    }
    preds = {}
    for win in args.wins:
        data, info = build_datasets(series, win)
        print(f"[win={win}] train/val/test/common shapes:",
              {k: v[0].shape for k, v in data.items()}, flush=True)
        cpu_min, cpu_rng = info["scaler_min"][0], info["scaler_max"][0] - info["scaler_min"][0]

        def inv(y_scaled):
            return y_scaled * cpu_rng + cpu_min

        models = build_models(win)
        for name in args.models:
            print(f"[win={win} {name}] training on {device} ...", flush=True)
            r = train_one(name, models[name], data, device, args.max_epochs)
            print(f"[win={win} {name}] epochs={r['epochs_run']} "
                  f"best_epoch={r['best_epoch']} "
                  f"best_val_mse={r['best_val_mse']:.6f} "
                  f"total_s={r['total_time_s']:.1f}", flush=True)
            key = f"win{win}_{name}"
            results[key] = {
                "best_val_mse_scaled": r["best_val_mse"],
                "best_epoch": r["best_epoch"],
                "epochs_run": r["epochs_run"],
                "total_time_s": r["total_time_s"],
                "history": r["history"],
            }
            for split in ("test", "test_common"):
                y_true = inv(data[split][1])
                y_pred = inv(predict(r["model"], data[split][0], device))
                results[key][f"metrics_step60_{split}"] = metrics(
                    y_true[:, -1], y_pred[:, -1])
                results[key][f"metrics_pooled_{split}"] = metrics(
                    y_true.ravel(), y_pred.ravel())
                results[key][f"rmse_by_horizon_{split}"] = {
                    f"h{h}": float(np.sqrt(((y_pred[:, h - 1] - y_true[:, h - 1]) ** 2).mean()))
                    for h in (1, 10, 30, 60)
                }
                print(f"[win={win} {name} {split}] step60:",
                      results[key][f"metrics_step60_{split}"], flush=True)
                if split == "test_common":
                    preds[f"y_true_common"] = y_true
                    preds[f"y_pred_{key}"] = y_pred
    np.savez_compressed(
        os.path.join(args.out, "window_compare_predictions.npz"), **preds)
    with open(os.path.join(args.out, "window_compare_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved window_compare_results.json + window_compare_predictions.npz",
          flush=True)


if __name__ == "__main__":
    main()
