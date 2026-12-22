"""Recursive multi-step evaluation for Figure 7.

Uses the saved Hybrid model (hybrid.pt, best epoch 3 from the retrain) and the
same test windows as the retrain. Direct per-horizon RMSE comes from
test_predictions.npz; recursive RMSE comes from a rollout with the same model.

Recursive protocol (per the Doc's definition: "a single-step model is applied
repeatedly, with the prediction fed back as part of the input"):
  * At each step, run the model on the current 60-step window and take only
    its FIRST output (the 1-step-ahead CPU prediction).
  * Slide the window forward; the new row's CPU is that prediction, and the
    other 7 features are held at their LAST OBSERVED values (the final row of
    the original input window). No future ground truth is used anywhere, so
    the rollout is leak-free. The Doc does not specify how the non-CPU
    features are handled in the recursive case; holding them at their last
    observed values is the standard leak-free choice and is stated here.
  * Repeat for 60 steps. Metrics in CPU percentage points (inverse-scaled).

Writes recursive_eval.json. Inference only; no training.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval  # noqa: E402

OUTDIR = train_eval.OUTDIR


def main():
    import torch

    torch.set_num_threads(4)
    data, info = train_eval.build_datasets()
    Xte, yte = data["test"]  # scaled; X [N,60,8], y [N,60] CPU only
    n = Xte.shape[0]
    print("test windows:", n)
    mn, mx = info["scaler_min"][0], info["scaler_max"][0]
    rng = mx - mn

    def inv_cpu(a):
        return a * rng + mn

    # --- direct per-horizon RMSE from the saved predictions (already inverse-scaled)
    z = np.load(os.path.join(OUTDIR, "test_predictions.npz"))
    yt = z["y_true"].astype(np.float64)
    yh = z["y_pred_hybrid"].astype(np.float64)
    assert yt.shape == (n, 60) and yh.shape == (n, 60)
    direct_rmse = [float(np.sqrt(((yh[:, h] - yt[:, h]) ** 2).mean())) for h in range(60)]

    # --- recursive rollout with the saved Hybrid weights
    Hybrid = train_eval.build_models()["hybrid"]
    model = Hybrid()
    model.load_state_dict(torch.load(os.path.join(OUTDIR, "hybrid.pt"), map_location="cpu"))
    model.eval()

    X_t = torch.from_numpy(Xte)
    rec = np.zeros((n, 60), dtype=np.float64)
    B = 1024
    with torch.no_grad():
        for s in range(0, n, B):
            W = X_t[s:s + B].clone()
            last_other = X_t[s:s + B, -1, 1:].clone()  # non-CPU features, held constant
            preds = []
            for _ in range(60):
                out = model(W)  # [b, 60]
                p = out[:, 0]
                preds.append(p.numpy())
                new_row = torch.cat([p.unsqueeze(1), last_other], dim=1)
                W = torch.cat([W[:, 1:, :], new_row.unsqueeze(1)], dim=1)
            rec[s:s + B] = np.stack(preds, axis=1)
    rec_cpu = inv_cpu(rec)
    rec_rmse = [float(np.sqrt(((rec_cpu[:, h] - yt[:, h]) ** 2).mean())) for h in range(60)]

    out = {
        "protocol": "Hybrid (hybrid.pt, best epoch 3) recursive rollout; non-CPU features held at last observed values; no future ground truth used. Direct RMSE from test_predictions.npz.",
        "n_test_windows": n,
        "direct_rmse_by_horizon": {f"h{h+1}": v for h, v in enumerate(direct_rmse)},
        "recursive_rmse_by_horizon": {f"h{h+1}": v for h, v in enumerate(rec_rmse)},
        "step60": {"direct_rmse": direct_rmse[59], "recursive_rmse": rec_rmse[59]},
        "h1": {"direct_rmse": direct_rmse[0], "recursive_rmse": rec_rmse[0]},
    }
    with open(os.path.join(OUTDIR, "recursive_eval.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("saved recursive_eval.json")
    for h in (1, 10, 30, 60):
        print(f"h{h}: direct RMSE {direct_rmse[h-1]:.2f} | recursive RMSE {rec_rmse[h-1]:.2f}")
    print(f"step-60: direct {direct_rmse[59]:.2f} vs recursive {rec_rmse[59]:.2f}")


if __name__ == "__main__":
    main()
