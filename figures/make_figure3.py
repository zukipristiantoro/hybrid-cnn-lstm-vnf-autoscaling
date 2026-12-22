"""Regenerate Figure 3 (24h CPU load + network traffic) from the synthetic dataset.
Series: Firewall, Normal scenario, replication 1 (one full day, 2,880 samples @30 s).
Replaces the previous-run figure in the Google Doc.
"""
import pandas as pd
import matplotlib.pyplot as plt

CSV = "../vnf_synthetic_dataset.csv"
OUT = "figure3_fluctuation_24h.png"

df = pd.read_csv(CSV)
s = df[(df.vnf_type == "Firewall") & (df.scenario == "Normal") & (df.replication == 1)].reset_index(drop=True)
assert len(s) == 2880, len(s)
hours = s.index.values / 120.0  # 120 samples per hour
traffic = s.network_rx_mbps + s.network_tx_mbps  # total network traffic, Mbps

# Display only: 5-minute centred rolling mean (10 samples @30 s) so the daily
# pattern stays readable at 2,880 points; statistics below are from raw data.
cpu_disp = s.cpu_usage.rolling(10, center=True, min_periods=1).mean()
traf_disp = traffic.rolling(10, center=True, min_periods=1).mean()

fig, ax1 = plt.subplots(figsize=(6.5, 4.5))
ax1.plot(hours, cpu_disp, color="#1f77b4", linewidth=1.0, label="CPU Load")
ax1.set_xlabel("Time (Hour)")
ax1.set_ylabel("CPU Load (%)")
ax1.set_xlim(0, 24)
ax1.set_ylim(0, 100)
ax1.set_xticks(range(0, 25, 3))
ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(hours, traf_disp, color="#d62728", linewidth=1.0, label="Network Traffic")
ax2.set_ylabel("Network Traffic (Mbps)")
ax2.set_ylim(0, 400)
ax2.set_yticks(range(0, 401, 100))

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=9)

fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)
print("CPU: min %.2f max %.2f mean %.2f" % (s.cpu_usage.min(), s.cpu_usage.max(), s.cpu_usage.mean()))
print("Traffic: min %.2f max %.2f mean %.2f" % (traffic.min(), traffic.max(), traffic.mean()))
