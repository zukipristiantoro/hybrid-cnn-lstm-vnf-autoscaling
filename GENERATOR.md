# Synthetic generator — distributions, noise, clipping, exact coefficients

Extracted verbatim from `data/generate_vnf_synthetic_dataset.py` (seed 42, NumPy `default_rng`). No live VNF trace and no empirical calibration were available; coefficients are design choices.

## Structure

2 VNF types (Firewall, LoadBalancer) × 3 scenarios (Normal, ScheduledSpike, SuddenSpike) × 3 replications × 2,880 samples at 30-second intervals = 51,840 rows, 18 series. Replications are consecutive days drawn sequentially from the single seeded stream.

## Noise process

Fluctuations use an AR(1) process with ρ = 0.96: `x[t] = 0.96·x[t-1] + sqrt(1-0.96²)·e[t]`, `e ~ N(0,1)`. Daily pattern: two sinusoidal harmonics, phases 0.6 and 1.1.

## Per-feature generation (raw, before calibration)

- **CPU usage**: base 42 (Firewall) / 38 (LoadBalancer) + daily pattern (amplitudes 16, 6 / 14, 5) + `13.0·AR(1)` + scenario spikes. ScheduledSpike: plateau samples 300–800, +26 CPU points, 40-sample ramps. SuddenSpike: three Gaussian bursts, centre uniform in samples 200–2,680, width uniform 25–45 samples, amplitude uniform 30–45 CPU points.
- **Latent coupling**: `z_cpu` = standardised raw CPU; `z_mem = 0.55·z_cpu + 0.83·AR(1)`, `z_rx = 0.70·z_cpu + 0.71·AR(1)`, `z_tx = 0.68·z_cpu + 0.73·AR(1)` (independent AR(1) draws).
- **Memory usage**: `38 + 10·z_mem + 4·daily(1.0, 0.4)`.
- **Network RX**: `50 + 30·z_rx + 8·daily(1.0, 0.5)` Mbps. **Network TX**: `47 + 28·z_tx + 7·daily(1.0, 0.5)` Mbps.
- **Latency**: `1.2 + 0.03·CPU + 9·(clip(CPU,0,100)/100)^5 + 0.8·AR(1)` ms.
- **Packet loss**: if CPU > 85: `0.04·(CPU-85) + |N(0,1)|·0.05`; otherwise `|N(0,1)|·0.02`; clipped to [0, 3.0] %.
- **Disk read**: `exp(2.2 + 0.55·AR(1))`, clipped to [0.5, 60] MB/s. **Disk write**: `exp(1.9 + 0.55·AR(1))`, clipped to [0.4, 45] MB/s (lognormal-like).

## Calibration and clipping

CPU, memory, network RX/TX, and latency are affine-calibrated per VNF (pooled over that VNF's series) to target (mean, std) with clipping to [min, max], iterated 4 times:

| Feature | Firewall (mean, std, min, max) | LoadBalancer (mean, std, min, max) |
|---|---|---|
| cpu_usage | 45.82, 28.31, 5.10, 98.20 | 40.00, 25.00, 4.00, 96.00 |
| memory_usage | 38.15, 15.42, 18.30, 82.70 | 35.00, 13.00, 15.00, 78.00 |
| network_rx_mbps | 52.67, 41.93, 2.10, 198.40 | 48.00, 38.00, 2.00, 190.00 |
| network_tx_mbps | 48.92, 38.76, 1.80, 187.60 | 45.00, 35.00, 1.50, 180.00 |
| latency_ms | 4.83, 3.92, 0.85, 28.40 | 4.40, 3.50, 0.80, 26.00 |

Packet loss and disk I/O are not affine-calibrated; only the clips above apply. Note the Firewall CPU calibration target std (28.31) is a generator target, not the realised sample SD (28.14).
