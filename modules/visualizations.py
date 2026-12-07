"""Matplotlib and Seaborn cybersecurity visualizations with dark navy SOC styling."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

from config.settings import THEME


def _apply_soc_style() -> None:
    """Apply consistent dark navy SOC styling to Matplotlib/Seaborn."""
    sns.set_theme(style="darkgrid")
    plt.rcParams.update(
        {
            "figure.facecolor": THEME["bg_secondary"],
            "axes.facecolor": THEME["bg_card"],
            "axes.edgecolor": THEME["border"],
            "axes.labelcolor": THEME["text_primary"],
            "axes.titlecolor": THEME["text_primary"],
            "xtick.color": THEME["text_secondary"],
            "ytick.color": THEME["text_secondary"],
            "grid.color": THEME["border"],
            "grid.alpha": 0.6,
            "text.color": THEME["text_primary"],
            "legend.facecolor": THEME["bg_secondary"],
            "legend.edgecolor": THEME["border"],
            "font.size": 10,
        }
    )


def plot_protocol_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot protocol distribution bar chart with flow counts and percentages."""
    _apply_soc_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=120)

    counts = df["protocol"].value_counts().reset_index()
    counts.columns = ["protocol", "flows"]
    total = counts["flows"].sum()

    palette = [THEME["accent_cyan"], THEME["accent_blue"], THEME["accent_teal"], THEME["warning"], THEME["danger"]]
    bars = sns.barplot(
        data=counts,
        x="protocol",
        y="flows",
        hue="protocol",
        palette=palette[: len(counts)],
        legend=False,
        ax=ax,
    )

    for patch, row in zip(bars.patches, counts.itertuples()):
        pct = (row.flows / total) * 100 if total else 0
        ax.text(
            patch.get_x() + patch.get_width() / 2.0,
            patch.get_height() + max(total * 0.015, 0.5),
            f"{row.flows:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            color=THEME["text_primary"],
        )

    ax.set_title("Network Protocol Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Protocol")
    ax.set_ylabel("Flow Count")
    ax.set_ylim(0, counts["flows"].max() * 1.22 if not counts.empty else 10)
    fig.tight_layout()
    return fig


def plot_traffic_volume_over_time(df: pd.DataFrame) -> plt.Figure:
    """Plot total traffic volume (KB) over time with anomalous volume highlighted."""
    _apply_soc_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=120)

    ts_df = df.copy()
    ts_df["timestamp"] = pd.to_datetime(ts_df["timestamp"], utc=True)
    ts_df = ts_df.set_index("timestamp").sort_index()

    span_seconds = (ts_df.index.max() - ts_df.index.min()).total_seconds()
    if span_seconds <= 3600:
        freq = "2min"
    elif span_seconds <= 86400:
        freq = "10min"
    else:
        freq = "1h"

    total_vol = ts_df["byte_count"].resample(freq).sum() / 1024.0
    ax.plot(
        total_vol.index,
        total_vol.values,
        color=THEME["accent_cyan"],
        linewidth=2.0,
        label="Total Traffic (KB)",
    )
    ax.fill_between(total_vol.index, total_vol.values, color=THEME["accent_cyan"], alpha=0.15)

    if "is_anomaly" in ts_df.columns:
        anom_vol = ts_df[ts_df["is_anomaly"]]["byte_count"].resample(freq).sum() / 1024.0
        anom_vol = anom_vol.reindex(total_vol.index, fill_value=0.0)
        ax.bar(
            anom_vol.index,
            anom_vol.values,
            width=0.0012 if freq == "2min" else 0.005,
            color=THEME["danger"],
            alpha=0.75,
            label="Anomalous Flow Volume (KB)",
        )

    ax.set_title("Traffic Volume Over Time", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Volume (KB)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.autofmt_xdate(rotation=25)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    return fig


def plot_top_ips_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot side-by-side horizontal bar charts of Top Source and Destination IPs."""
    _apply_soc_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=120)

    top_src = df["source_ip"].value_counts().head(8).sort_values()
    axes[0].barh(top_src.index, top_src.values, color=THEME["accent_cyan"], edgecolor=THEME["border"])
    axes[0].set_title("Top Source IPs (by Flow Count)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Flows")

    top_dst = df["destination_ip"].value_counts().head(8).sort_values()
    axes[1].barh(top_dst.index, top_dst.values, color=THEME["accent_blue"], edgecolor=THEME["border"])
    axes[1].set_title("Top Destination IPs (by Flow Count)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Flows")

    fig.tight_layout()
    return fig


def plot_anomaly_score_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot Seaborn histogram + KDE of Isolation Forest anomaly risk scores."""
    _apply_soc_style()
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=120)

    if "anomaly_score" not in df.columns:
        ax.text(0.5, 0.5, "Run anomaly detection to view score distribution.", ha="center", va="center")
        return fig

    normal_scores = df[~df["is_anomaly"]]["anomaly_score"]
    anom_scores = df[df["is_anomaly"]]["anomaly_score"]

    if not normal_scores.empty:
        sns.histplot(
            normal_scores,
            bins=25,
            kde=True,
            color=THEME["accent_teal"],
            alpha=0.55,
            label="Normal Baseline",
            ax=ax,
        )
    if not anom_scores.empty:
        sns.histplot(
            anom_scores,
            bins=15,
            kde=True,
            color=THEME["danger"],
            alpha=0.75,
            label="Flagged Anomalies",
            ax=ax,
        )
        threshold = float(anom_scores.min())
        ax.axvline(
            threshold,
            color=THEME["warning"],
            linestyle="--",
            linewidth=1.6,
            label=f"Anomaly Cutoff (~{threshold:.2f})",
        )

    ax.set_title("Isolation Forest Anomaly Score Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Normalized Anomaly Score (0 = Normal, 1 = Most Unusual)")
    ax.set_ylabel("Flow Count")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    return fig


def plot_suspicious_traffic_trends(df: pd.DataFrame) -> plt.Figure:
    """Plot anomalous vs normal flow counts over time and top flagged destination ports."""
    _apply_soc_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=120)

    ts_df = df.copy()
    ts_df["timestamp"] = pd.to_datetime(ts_df["timestamp"], utc=True)
    ts_df = ts_df.set_index("timestamp").sort_index()
    span_seconds = (ts_df.index.max() - ts_df.index.min()).total_seconds()
    freq = "5min" if span_seconds <= 7200 else "15min"

    if "is_anomaly" in ts_df.columns:
        anom_counts = ts_df[ts_df["is_anomaly"]].resample(freq).size()
        norm_counts = ts_df[~ts_df["is_anomaly"]].resample(freq).size()
        combined = pd.DataFrame({"Normal": norm_counts, "Flagged": anom_counts}).fillna(0)
        axes[0].plot(combined.index, combined["Normal"], color=THEME["accent_teal"], label="Normal Flows", linewidth=1.8)
        axes[0].plot(combined.index, combined["Flagged"], color=THEME["danger"], marker="o", markersize=4, label="Flagged Anomalies", linewidth=2.0)
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        axes[0].tick_params(axis="x", rotation=25)
        axes[0].legend(loc="upper right", frameon=True)
    axes[0].set_title("Suspicious vs. Normal Flow Trend", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Time (UTC)")
    axes[0].set_ylabel("Flows per Interval")

    if "is_anomaly" in df.columns and df["is_anomaly"].any():
        anom_ports = (
            df[df["is_anomaly"]]["destination_port"]
            .astype(str)
            .value_counts()
            .head(8)
            .sort_values()
        )
        axes[1].barh(anom_ports.index, anom_ports.values, color=THEME["warning"], edgecolor=THEME["border"])
        axes[1].set_title("Top Flagged Destination Ports", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Flagged Flow Count")
        axes[1].set_ylabel("Destination Port")
    else:
        axes[1].text(0.5, 0.5, "No anomalous flows flagged.", ha="center", va="center")
        axes[1].set_title("Top Flagged Destination Ports", fontsize=11, fontweight="bold")

    fig.tight_layout()
    return fig


def plot_bytes_vs_packets_scatter(df: pd.DataFrame) -> plt.Figure:
    """Plot log-scaled Packet Count vs Byte Count colored by anomaly flag."""
    _apply_soc_style()
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=120)

    plot_df = df.copy()
    plot_df["log_packets"] = np.log10(np.maximum(plot_df["packet_count"], 1))
    plot_df["log_bytes"] = np.log10(np.maximum(plot_df["byte_count"], 1))

    if "is_anomaly" in plot_df.columns:
        palette = {"Normal Baseline": THEME["accent_cyan"], "Anomalous (Model Flag)": THEME["danger"]}
        sns.scatterplot(
            data=plot_df,
            x="log_packets",
            y="log_bytes",
            hue="prediction_label",
            palette=palette,
            alpha=0.8,
            s=55,
            ax=ax,
        )
    else:
        sns.scatterplot(
            data=plot_df,
            x="log_packets",
            y="log_bytes",
            color=THEME["accent_cyan"],
            alpha=0.75,
            s=50,
            ax=ax,
        )

    ax.set_title("Flow Volume Profile: Log10(Packets) vs Log10(Bytes)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Log10(Packet Count)")
    ax.set_ylabel("Log10(Byte Count)")
    fig.tight_layout()
    return fig
