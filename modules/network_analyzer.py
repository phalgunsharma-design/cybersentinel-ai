"""Statistical network traffic analysis using Pandas and NumPy."""

from __future__ import annotations

from typing import Any
import pandas as pd

from utils.helpers import classify_port, safe_divide

SENSITIVE_OR_UNUSUAL_PORTS = {21, 22, 23, 135, 139, 445, 1433, 3306, 3389, 4444, 5900, 6667, 31337}


def analyze_network_traffic(df: pd.DataFrame) -> dict[str, Any]:
    """Compute statistical summaries and traffic patterns from cleaned network flow logs."""
    if df is None or df.empty:
        raise ValueError("Cannot analyze an empty network dataset.")

    total_flows = int(len(df))
    unique_source_ips = int(df["source_ip"].nunique())
    unique_dest_ips = int(df["destination_ip"].nunique())
    unique_dest_ports = int(df["destination_port"].nunique())

    total_bytes = int(df["byte_count"].sum())
    total_packets = int(df["packet_count"].sum())
    avg_duration = float(df["duration"].mean())
    median_duration = float(df["duration"].median())
    avg_bytes_per_flow = safe_divide(total_bytes, total_flows)
    avg_packets_per_flow = safe_divide(total_packets, total_flows)

    # Protocol distribution
    proto_counts = df["protocol"].value_counts()
    protocol_distribution = {str(k): int(v) for k, v in proto_counts.items()}

    # Top source IPs
    top_src_df = (
        df.groupby("source_ip", as_index=False)
        .agg(
            flows=("source_ip", "count"),
            total_bytes=("byte_count", "sum"),
            total_packets=("packet_count", "sum"),
            unique_dst_ports=("destination_port", "nunique"),
            unique_dst_ips=("destination_ip", "nunique"),
        )
        .sort_values(["flows", "total_bytes"], ascending=False)
        .head(10)
    )
    top_source_ips = top_src_df.to_dict(orient="records")

    # Top destination IPs
    top_dst_df = (
        df.groupby("destination_ip", as_index=False)
        .agg(
            flows=("destination_ip", "count"),
            total_bytes=("byte_count", "sum"),
            total_packets=("packet_count", "sum"),
            unique_src_ips=("source_ip", "nunique"),
        )
        .sort_values(["flows", "total_bytes"], ascending=False)
        .head(10)
    )
    top_destination_ips = top_dst_df.to_dict(orient="records")

    # Top destination ports
    top_ports_df = (
        df.groupby("destination_port", as_index=False)
        .agg(
            flows=("destination_port", "count"),
            total_bytes=("byte_count", "sum"),
            total_packets=("packet_count", "sum"),
        )
        .sort_values("flows", ascending=False)
        .head(12)
    )
    top_ports_df["service"] = top_ports_df["destination_port"].map(
        lambda p: classify_port(int(p))["service"]
    )
    top_destination_ports = top_ports_df.to_dict(orient="records")

    # Sensitive / unusual port activity (observational, not automatically malicious)
    sensitive_df = df[df["destination_port"].isin(SENSITIVE_OR_UNUSUAL_PORTS)]
    sensitive_ports_summary = []
    if not sensitive_df.empty:
        grouped_sens = (
            sensitive_df.groupby("destination_port", as_index=False)
            .agg(
                flows=("destination_port", "count"),
                total_bytes=("byte_count", "sum"),
                unique_sources=("source_ip", "nunique"),
            )
            .sort_values("flows", ascending=False)
        )
        for row in grouped_sens.to_dict(orient="records"):
            port_info = classify_port(int(row["destination_port"]))
            row["service"] = port_info["service"]
            row["context"] = port_info["note"]
            sensitive_ports_summary.append(row)

    # Multi-port fan-out observation (possible port scanning pattern)
    fanout_df = (
        df.groupby("source_ip", as_index=False)
        .agg(
            distinct_dest_ports=("destination_port", "nunique"),
            distinct_dest_ips=("destination_ip", "nunique"),
            total_flows=("source_ip", "count"),
            avg_packets=("packet_count", "mean"),
        )
        .sort_values("distinct_dest_ports", ascending=False)
    )
    multi_port_sources = fanout_df[fanout_df["distinct_dest_ports"] >= 6].head(10).to_dict(orient="records")

    # Time range
    ts_min = df["timestamp"].min()
    ts_max = df["timestamp"].max()

    return {
        "total_flows": total_flows,
        "unique_source_ips": unique_source_ips,
        "unique_dest_ips": unique_dest_ips,
        "unique_dest_ports": unique_dest_ports,
        "total_bytes": total_bytes,
        "total_packets": total_packets,
        "avg_duration": round(avg_duration, 3),
        "median_duration": round(median_duration, 3),
        "avg_bytes_per_flow": round(avg_bytes_per_flow, 2),
        "avg_packets_per_flow": round(avg_packets_per_flow, 2),
        "protocol_distribution": protocol_distribution,
        "top_source_ips": top_source_ips,
        "top_destination_ips": top_destination_ips,
        "top_destination_ports": top_destination_ports,
        "sensitive_ports_summary": sensitive_ports_summary,
        "multi_port_sources": multi_port_sources,
        "time_range": {
            "start": str(ts_min),
            "end": str(ts_max),
        },
    }
