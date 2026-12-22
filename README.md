# Reproducibility archive — Hybrid CNN-LSTM VNF CPU forecasting (JINRPL Round 3)

Local package prepared 2026-12-22 for reviewer comment R3-07. **Not yet published**: the public archive location is pending the author's decision. The manuscript therefore carries a clearly marked placeholder link.

## Contents

- `data/` — `generate_vnf_synthetic_dataset.py` (actual generator, seed 42), `vnf_synthetic_dataset.csv` (51,840 rows, 18 series), `vnf_synthetic_dataset_stats.json`.
- `code/` — `train_eval.py` (data preparation, training, evaluation, HAC paired test), `autoscale_sim.py` and `autoscale_sensitivity.py` (scaling simulation and sensitivity grid), `acf_pacf.py`, `r1_analysis.py`, `per_series_errors.py`, `recursive_eval.py`, `window_compare.py`.
- `checkpoints/` — trained best-epoch weights `cnn.pt`, `lstm.pt`, `hybrid.pt` from the evaluated run.
- `predictions/` — `test_predictions.npz` (test-set true vs predicted CPU for the three models), `window_compare_predictions.npz`.
- `results/` — JSON outputs behind the manuscript tables (metrics, simulation, sensitivity, per-series errors, ACF/PACF, recursive and window comparisons).
- `figures/` — figure-generation scripts and the redrawn Figure 1 workflow diagram.
- `GENERATOR.md` — feature-specific distributions, noise/clipping, and exact coefficients, extracted from the generator script.
- `requirements.txt` — pinned environment of the evaluated run.
- `MANIFEST.sha256` — SHA-256 of every file in this package.

## Environment (verified against the evaluated run)

Python 3.12.3, NumPy 2.5.4, pandas 3.1.1, PyTorch 2.15.0+cpu, scikit-learn 1.9.1, SciPy 1.18.1. These are the versions in the virtualenv that produced the reported results and match the versions stated in the manuscript. The window-length comparison (Table 8) was a separate Tesla T4 GPU re-run with the same training settings; its predictions and results are included, but the GPU environment is not pinned here.

## Reproduce

1. Create the environment: `python3.12 -m venv venv && ./venv/bin/pip install -r requirements.txt` (PyTorch CPU wheel).
2. Regenerate the dataset (optional; the CSV is included): `python data/generate_vnf_synthetic_dataset.py`. Fixed seed 42 makes the output identical.
3. Point the two path constants at the top of `code/train_eval.py` (`DATA`, `OUTDIR`, lines 45–50) to this package's `data/vnf_synthetic_dataset.csv` and a writable output directory. The archived copy keeps the original paths from the evaluated run unchanged; all other scripts import these constants from `train_eval`.
4. Retrain and evaluate: `python code/train_eval.py --full` — writes checkpoints, `test_predictions.npz`, and `retrain_results.json` (Table 3 metrics and HAC paired tests).
5. Scaling simulation: `python code/autoscale_sim.py` (base policy) and `python code/autoscale_sensitivity.py` (sensitivity grid and per-series results). These use the saved Hybrid predictions.
6. Supporting analyses: `python code/acf_pacf.py`, `python code/r1_analysis.py`, `python code/per_series_errors.py`, `python code/recursive_eval.py`, `python code/window_compare.py`.
7. Figures: run the `figures/make_figure*.py` scripts after the corresponding results exist.

## Protocol notes

- Prediction target is CPU usage only; memory usage is an input feature.
- Windows: input `[t-60, t-1]`, output `[t+1, t+60]`, forecast origin `t`; 312 windows per 432-sample validation/test segment.
- Min-Max parameters are fitted on the pooled training segments only and applied unchanged, without clipping.
- The dataset is synthetic, generated to emulate a VNF benchmarking output schema; no live VNF trace or empirical calibration was available.
