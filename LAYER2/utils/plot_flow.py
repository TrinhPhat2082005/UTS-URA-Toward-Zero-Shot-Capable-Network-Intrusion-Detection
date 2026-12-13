"""Four flow charts of an alert [I2]-[I5], drawn from its flow record only (no packets are needed).

  I2 packet length profile    I3 packets carrying each TCP flag    I4 inter-arrival times    I5 forward/backward balance
"""
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import rcParams

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.6,
    "figure.dpi": 150,
    "savefig.dpi": 110,
    "savefig.bbox": "tight",
})

TAB10 = plt.get_cmap("tab10").colors

FLAGS = ["FIN", "SYN", "RST", "PSH", "ACK", "URG", "CWR", "ECE"]


def _finalize(fig, out_path):
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_packet_length_profile(row, out_dir, filename="chart_pkt_length_profile.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    groups = ["Fwd", "Bwd"]
    stats = ["Min", "Mean", "Max"]
    x = range(len(stats))
    width = 0.35
    for i, g in enumerate(groups):
        vals = [max(float(row.get(f"{g} Packet Length {s}", 0.0)), 0.0) for s in stats]
        offset = (i - 0.5) * width
        ax.bar([xi + offset for xi in x], vals, width=width, label=g, color=TAB10[i])
    ax.set_xticks(list(x))
    ax.set_xticklabels(stats)
    ax.set_ylabel("Packet Length (bytes)")
    ax.set_title("Forward vs. Backward Packet Length Profile")
    ax.legend()
    return _finalize(fig, os.path.join(out_dir, filename))


def plot_flag_composition(row, out_dir, filename="chart_flag_composition.png"):
    vals = [max(float(row.get(f"{f} Flag Count", 0.0)), 0.0) for f in FLAGS]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(FLAGS, vals, color=[TAB10[i % 10] for i in range(len(FLAGS))], edgecolor="white")
    ax.set_ylim(0, max(max(vals), 1.0) * 1.2)
    ax.set_ylabel("Packets carrying the flag")
    ax.set_title("TCP Flag Counts over the Flow")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    return _finalize(fig, os.path.join(out_dir, filename))


def plot_iat_timing(row, out_dir, filename="chart_iat_timing.png"):
    groups = ["Flow", "Fwd", "Bwd"]
    means = [max(float(row.get(f"{g} IAT Mean", 0.0)), 0.0) for g in groups]
    stds = [max(float(row.get(f"{g} IAT Std", 0.0)), 0.0) for g in groups]

    fig, ax = plt.subplots(figsize=(6, 4))
    x = range(len(groups))
    ax.bar(x, means, yerr=stds, capsize=4, color=TAB10[2], edgecolor="white")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{g} IAT" for g in groups])
    ax.set_ylabel("Inter-Arrival Time (µs), mean ± std")
    ax.set_title("Inter-Arrival Timing by Direction")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    return _finalize(fig, os.path.join(out_dir, filename))


def plot_directional_balance(row, out_dir, filename="chart_directional_balance.png"):
    fwd_pkts = max(float(row.get("Total Fwd Packet", 0.0)), 0.0)
    bwd_pkts = max(float(row.get("Total Bwd packets", 0.0)), 0.0)
    fwd_bytes = max(float(row.get("Total Length of Fwd Packet", 0.0)), 0.0)
    bwd_bytes = max(float(row.get("Total Length of Bwd Packet", 0.0)), 0.0)
    dst_port = row.get("Dst Port", "?")
    protocol = row.get("Protocol", "?")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    fig.suptitle(f"Directional Balance — Dst Port {dst_port} (Proto {protocol})",
                 fontsize=12, fontweight="bold")

    def _safe_pie(ax, vals, title):
        if sum(vals) <= 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            return
        ax.pie(vals, labels=["Fwd", "Bwd"], autopct="%1.1f%%",
               colors=[TAB10[0], TAB10[3]], startangle=90)
        ax.set_title(title)

    _safe_pie(ax1, [fwd_pkts, bwd_pkts], "Packet Count")
    _safe_pie(ax2, [fwd_bytes, bwd_bytes], "Byte Volume")

    return _finalize(fig, os.path.join(out_dir, filename))


def generate_flow_charts(row, out_dir):
    """row: mapping from feature name to raw value. Returns the four PNG paths."""
    os.makedirs(out_dir, exist_ok=True)
    return [plot(row, out_dir) for plot in (plot_packet_length_profile, plot_flag_composition, plot_iat_timing,
                                            plot_directional_balance)]
