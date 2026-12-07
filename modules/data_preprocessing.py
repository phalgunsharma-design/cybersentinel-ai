"""Pandas data cleaning, normalization, and feature engineering for network logs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

from utils.helpers import classify_port
from utils.validators import map_column_names


@dataclass
class PreprocessingReport:
    """Summary of cleaning and feature engineering operations applied to a dataset."""

    original_rows: int
    cleaned_rows: int
    duplicates_removed: int
    missing_values_handled: int
    renamed_columns: dict[str, str] = field(default_factory=dict)
    engineered_features: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def preprocess_network_logs(df: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessingReport]:
    """Clean, standardize, impute missing values, and engineer flow features."""
    if df is None or df.empty:
        raise ValueError("Cannot preprocess an empty DataFrame.")

    cleaned = df.copy()
    original_rows = int(len(cleaned))

    # Strip whitespace in column names
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    # Map aliases to canonical names
    col_map = map_column_names(list(cleaned.columns))
    if col_map:
        cleaned = cleaned.rename(columns=col_map)

    notes: list[str] = []
    missing_before = int(cleaned.isna().sum().sum())

    # Remove exact duplicate rows
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(cleaned))
    if duplicates_removed > 0:
        notes.append(f"Removed {duplicates_removed} exact duplicate flow record(s).")

    # Handle timestamp column
    if "timestamp" not in cleaned.columns:
        base_time = datetime(2026, 1, 15, 8, 0, 0, tzinfo=timezone.utc)
        cleaned["timestamp"] = [base_time + timedelta(seconds=i * 15) for i in range(len(cleaned))]
        notes.append("No timestamp column provided; generated sequential synthetic timestamps for trend charts.")
    else:
        parsed_ts = pd.to_datetime(cleaned["timestamp"], errors="coerce", utc=True)
        invalid_ts = int(parsed_ts.isna().sum())
        if invalid_ts == len(parsed_ts):
            base_time = datetime(2026, 1, 15, 8, 0, 0, tzinfo=timezone.utc)
            parsed_ts = pd.Series(
                [base_time + timedelta(seconds=i * 15) for i in range(len(cleaned))],
                index=cleaned.index,
            )
            notes.append("Timestamp column could not be parsed; generated sequential timestamps.")
        elif invalid_ts > 0:
            parsed_ts = parsed_ts.ffill().bfill()
            notes.append(f"Interpolated {invalid_ts} invalid/missing timestamp value(s).")
        cleaned["timestamp"] = parsed_ts

    # Handle optional source_port
    if "source_port" not in cleaned.columns:
        cleaned["source_port"] = 0
        notes.append("No source_port column detected; defaulted source_port to 0.")

    # Normalize IP string columns
    for ip_col in ("source_ip", "destination_ip"):
        if ip_col in cleaned.columns:
            cleaned[ip_col] = (
                cleaned[ip_col]
                .astype("object")
                .where(cleaned[ip_col].notna(), "0.0.0.0")
                .astype(str)
                .str.strip()
                .replace({"": "0.0.0.0", "nan": "0.0.0.0", "None": "0.0.0.0"})
            )

    # Normalize protocol
    if "protocol" in cleaned.columns:
        proto_series = (
            cleaned["protocol"]
            .astype("object")
            .where(cleaned["protocol"].notna(), np.nan)
        )
        mode_proto = proto_series.dropna().astype(str).str.strip().str.upper().mode()
        fill_proto = mode_proto.iloc[0] if not mode_proto.empty else "TCP"
        cleaned["protocol"] = (
            proto_series.fillna(fill_proto)
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({"": fill_proto, "NAN": fill_proto})
        )

    # Clean numeric columns with median imputation
    numeric_cols = ["source_port", "destination_port", "packet_count", "byte_count", "duration"]
    for col in numeric_cols:
        if col not in cleaned.columns:
            continue
        series = pd.to_numeric(cleaned[col], errors="coerce")
        # Negative values in ports/packets/bytes/duration are treated as invalid
        series = series.mask(series < 0, np.nan)
        if col in ("source_port", "destination_port"):
            series = series.mask(series > 65535, np.nan)
        median_val = series.median()
        if pd.isna(median_val):
            median_val = 0.0
        missing_col = int(series.isna().sum())
        if missing_col > 0:
            notes.append(f"Imputed {missing_col} missing/invalid value(s) in '{col}' using median ({median_val:.2f}).")
        series = series.fillna(median_val)
        if col in ("source_port", "destination_port", "packet_count", "byte_count"):
            cleaned[col] = series.round().astype(int)
        else:
            cleaned[col] = series.astype(float)

    # Preserve optional ground-truth label cleanly if present
    if "label" in cleaned.columns:
        cleaned["label"] = cleaned["label"].fillna("unknown").astype(str).str.strip()

    # Feature engineering for network analytics & ML
    safe_packets = np.maximum(cleaned["packet_count"].to_numpy(dtype=float), 1.0)
    safe_duration = np.maximum(cleaned["duration"].to_numpy(dtype=float), 0.001)

    cleaned["bytes_per_packet"] = np.round(cleaned["byte_count"].to_numpy(dtype=float) / safe_packets, 2)
    cleaned["bytes_per_second"] = np.round(cleaned["byte_count"].to_numpy(dtype=float) / safe_duration, 2)
    cleaned["packets_per_second"] = np.round(cleaned["packet_count"].to_numpy(dtype=float) / safe_duration, 2)
    cleaned["is_well_known_port"] = (cleaned["destination_port"] <= 1023).astype(int)
    cleaned["port_service"] = cleaned["destination_port"].map(lambda p: classify_port(int(p))["service"])

    engineered_features = [
        "bytes_per_packet",
        "bytes_per_second",
        "packets_per_second",
        "is_well_known_port",
        "port_service",
    ]

    # Sort chronologically for clean time-series displays
    cleaned = cleaned.sort_values("timestamp").reset_index(drop=True)

    report = PreprocessingReport(
        original_rows=original_rows,
        cleaned_rows=int(len(cleaned)),
        duplicates_removed=duplicates_removed,
        missing_values_handled=missing_before,
        renamed_columns=col_map,
        engineered_features=engineered_features,
        notes=notes,
    )
    return cleaned, report
