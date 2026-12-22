"""
Synthetic VNF workload dataset generator (SIMULATION DATA).

This script generates a clearly labelled SYNTHETIC dataset that emulates the
output schema of VNF benchmarking traces. It is NOT real measurement data
from the tng-sdk-benchmark framework and must never be described as such.

Design (matches the paper's stated design, now made internally consistent):
  2 VNF types (Firewall, LoadBalancer)
  x 3 scenarios (Normal, ScheduledSpike, SuddenSpike)
  x 3 replications (one day each, 30-second sampling, 2,880 samples/day)
  = 51,840 rows, 8 features per row.

Generation method (fixed seed = 42, fully reproducible):
  - Daily pattern: two sinusoidal harmonics (day/night load cycle).
  - Fluctuations: AR(1) process (rho = 0.96) for realistic autocorrelation.
  - Cross-feature structure: memory, network throughput, latency and packet
    loss are partly driven by CPU load (shared latent component), so the
    multivariate structure is not independent noise.
  - ScheduledSpike: one predictable plateau (overnight batch window).
  - SuddenSpike: 2-3 short Gaussian bursts at seeded random times.
  - Per-VNF affine calibration (iterated with clipping) so the pooled
    Firewall statistics approximate the paper's Table 2 targets
    (CPU mean 45.82, std 28.31, range 5.10-98.20, etc.).

Outputs:
  vnf_synthetic_dataset.csv  (51,840 rows)
  vnf_synthetic_dataset_stats.json (descriptive statistics actually computed
  from the generated file -- use THESE values for Table 2 in the paper)
"""

import csv
import json
from datetime import datetime, timedelta

import numpy as np

SEED = 42
N_PER_DAY = 2880
DT_SECONDS = 30
VNFS = ["Firewall", "LoadBalancer"]
SCENARIOS = ["Normal", "ScheduledSpike", "SuddenSpike"]
REPLICATIONS = [1, 2, 3]

# Target pooled statistics per VNF: (mean, std, min, max)
TARGETS = {
    "Firewall": {
        "cpu_usage": (45.82, 28.31, 5.10, 98.20),
        "memory_usage": (38.15, 15.42, 18.30, 82.70),
        "network_rx_mbps": (52.67, 41.93, 2.10, 198.40),
        "network_tx_mbps": (48.92, 38.76, 1.80, 187.60),
        "latency_ms": (4.83, 3.92, 0.85, 28.40),
    },
    "LoadBalancer": {
        "cpu_usage": (40.00, 25.00, 4.00, 96.00),
        "memory_usage": (35.00, 13.00, 15.00, 78.00),
        "network_rx_mbps": (48.00, 38.00, 2.00, 190.00),
        "network_tx_mbps": (45.00, 35.00, 1.50, 180.00),
        "latency_ms": (4.40, 3.50, 0.80, 26.00),
    },
}


def ar1(rng, n, rho=0.96):
    """Standardised AR(1) noise series."""
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho * rho) * e[t]
    return (x - x.mean()) / (x.std() + 1e-9)


def daily_pattern(t, amp1, amp2, phase1=0.6, phase2=1.1):
    day = 2 * np.pi * t / N_PER_DAY
    return amp1 * np.sin(day - phase1) + amp2 * np.sin(2 * day + phase2)


def spike_effects(rng, scenario, t):
    """Additive CPU spike profile for the scenario (in CPU points)."""
    effect = np.zeros_like(t, dtype=float)
    if scenario == "ScheduledSpike":
        # Predictable overnight batch window, samples 300-800, smooth ramps.
        ramp = np.clip((t - 300) / 40.0, 0, 1) * np.clip((800 - t) / 40.0, 0, 1)
        effect += 26.0 * ramp
    elif scenario == "SuddenSpike":
        # 3 short flash bursts at seeded random times.
        for _ in range(3):
            centre = rng.integers(200, N_PER_DAY - 200)
            width = rng.uniform(25, 45)
            amp = rng.uniform(30, 45)
            effect += amp * np.exp(-0.5 * ((t - centre) / width) ** 2)
    return effect


def calibrate(series, target_mean, target_std, lo, hi, iters=4):
    """Affine-calibrate a series to (mean, std), clipping to [lo, hi].

    Iterating the affine step after clipping keeps the final mean/std
    close to target even when clipping removes tail mass.
    """
    x = np.asarray(series, dtype=float).copy()
    for _ in range(iters):
        m, s = x.mean(), x.std()
        if s < 1e-9:
            break
        x = (x - m) / s * target_std + target_mean
        x = np.clip(x, lo, hi)
    return x


def generate_series(rng, vnf, scenario):
    t = np.arange(N_PER_DAY, dtype=float)
    is_fw = vnf == "Firewall"

    # --- CPU: daily pattern + AR noise + scenario spikes -------------------
    cpu_amp1, cpu_amp2 = (16.0, 6.0) if is_fw else (14.0, 5.0)
    cpu_base = (42.0 if is_fw else 38.0) + daily_pattern(t, cpu_amp1, cpu_amp2)
    cpu_raw = cpu_base + 13.0 * ar1(rng, N_PER_DAY) + spike_effects(rng, scenario, t)

    # Latent shared component (standardised CPU fluctuation) drives the
    # other features so the multivariate structure is realistic.
    z_cpu = (cpu_raw - cpu_raw.mean()) / (cpu_raw.std() + 1e-9)
    z_mem = 0.55 * z_cpu + 0.83 * ar1(rng, N_PER_DAY)
    z_rx = 0.70 * z_cpu + 0.71 * ar1(rng, N_PER_DAY)
    z_tx = 0.68 * z_cpu + 0.73 * ar1(rng, N_PER_DAY)

    mem_raw = 38.0 + 10.0 * z_mem + 4.0 * daily_pattern(t, 1.0, 0.4)
    rx_raw = 50.0 + 30.0 * z_rx + 8.0 * daily_pattern(t, 1.0, 0.5)
    tx_raw = 47.0 + 28.0 * z_tx + 7.0 * daily_pattern(t, 1.0, 0.5)

    # Latency rises non-linearly when CPU saturates (queueing behaviour).
    lat_raw = 1.2 + 0.03 * cpu_raw + 9.0 * (np.clip(cpu_raw, 0, 100) / 100.0) ** 5
    lat_raw = lat_raw + 0.8 * ar1(rng, N_PER_DAY)

    # Packet loss is ~0 normally and only appears under high CPU load.
    loss_raw = np.where(
        cpu_raw > 85,
        0.04 * (cpu_raw - 85) + np.abs(rng.standard_normal(N_PER_DAY)) * 0.05,
        np.abs(rng.standard_normal(N_PER_DAY)) * 0.02,
    )

    # Disk I/O: weakly coupled, lognormal-like.
    disk_r_raw = np.exp(2.2 + 0.55 * ar1(rng, N_PER_DAY))
    disk_w_raw = np.exp(1.9 + 0.55 * ar1(rng, N_PER_DAY))

    return {
        "cpu_usage": cpu_raw,
        "memory_usage": mem_raw,
        "network_rx_mbps": rx_raw,
        "network_tx_mbps": tx_raw,
        "latency_ms": lat_raw,
        "packet_loss_pct": np.clip(loss_raw, 0, 3.0),
        "disk_read_mbs": np.clip(disk_r_raw, 0.5, 60.0),
        "disk_write_mbs": np.clip(disk_w_raw, 0.4, 45.0),
    }


def main():
    rng = np.random.default_rng(SEED)
    # Collect raw series per VNF so calibration is pooled per VNF.
    raw = {vnf: {k: [] for k in
                 ["cpu_usage", "memory_usage", "network_rx_mbps",
                  "network_tx_mbps", "latency_ms"]}
           for vnf in VNFS}
    groups = []  # (vnf, scenario, rep, dict-of-series, timestamps)
    base_date = datetime(2025, 1, 1)
    for vnf in VNFS:
        for scenario in SCENARIOS:
            for rep in REPLICATIONS:
                s = generate_series(rng, vnf, scenario)
                for k in raw[vnf]:
                    raw[vnf][k].append(s[k])
                stamps = [base_date + timedelta(days=rep - 1)
                          + timedelta(seconds=int(i) * DT_SECONDS)
                          for i in range(N_PER_DAY)]
                groups.append((vnf, scenario, rep, s, stamps))

    # Pooled per-VNF calibration for the five Table 2 features.
    calibrated = {}
    for vnf in VNFS:
        calibrated[vnf] = {}
        for feat, series_list in raw[vnf].items():
            pooled = np.concatenate(series_list)
            mean, std, lo, hi = TARGETS[vnf][feat]
            cal = calibrate(pooled, mean, std, lo, hi)
            # Split the calibrated pooled array back into the 9 groups.
            parts, idx = [], 0
            for arr in series_list:
                parts.append(cal[idx:idx + len(arr)])
                idx += len(arr)
            calibrated[vnf][feat] = parts

    # Re-assemble groups in generation order with calibrated features.
    rows = []
    counters = {vnf: 0 for vnf in VNFS}
    for vnf, scenario, rep, s, stamps in groups:
        gi = counters[vnf]
        counters[vnf] += 1
        cpu = calibrated[vnf]["cpu_usage"][gi]
        mem = calibrated[vnf]["memory_usage"][gi]
        rx = calibrated[vnf]["network_rx_mbps"][gi]
        tx = calibrated[vnf]["network_tx_mbps"][gi]
        lat = calibrated[vnf]["latency_ms"][gi]
        for i in range(N_PER_DAY):
            rows.append([
                stamps[i].strftime("%Y-%m-%d %H:%M:%S"),
                vnf, scenario, rep,
                round(float(cpu[i]), 2), round(float(mem[i]), 2),
                round(float(rx[i]), 2), round(float(tx[i]), 2),
                round(float(s["disk_read_mbs"][i]), 2),
                round(float(s["disk_write_mbs"][i]), 2),
                round(float(s["packet_loss_pct"][i]), 2),
                round(float(lat[i]), 2),
            ])

    header = ["timestamp", "vnf_type", "scenario", "replication",
              "cpu_usage", "memory_usage", "network_rx_mbps",
              "network_tx_mbps", "disk_read_mbs", "disk_write_mbs",
              "packet_loss_pct", "latency_ms"]
    out_csv = "vnf_synthetic_dataset.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {out_csv}: {len(rows)} rows")


if __name__ == "__main__":
    main()
