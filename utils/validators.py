"""Input validation functions for network flow datasets and documents."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
import pandas as pd

from config.settings import COLUMN_ALIASES, CORE_REQUIRED_COLUMNS


@dataclass
class ValidationResult:
    """Result object summarizing dataset validation status."""

    is_valid: bool
    row_count: int
    column_count: int
    mapped_columns: dict[str, str] = field(default_factory=dict)
    missing_columns: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def is_valid_ip(value: object) -> bool:
    """Check whether a value is a valid IPv4 or IPv6 address."""
    if pd.isna(value):
        return False
    try:
        ipaddress.ip_address(str(value).strip())
        return True
    except ValueError:
        return False


def map_column_names(columns: list[str]) -> dict[str, str]:
    """Map raw CSV column headers to canonical column names."""
    normalized_lookup = {col.strip().lower().replace(" ", "_"): col for col in columns}
    mapping: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized_lookup:
                mapping[normalized_lookup[alias]] = canonical
                break
    return mapping


def validate_network_dataframe(df: pd.DataFrame) -> ValidationResult:
    """Validate uploaded network traffic DataFrame structure and basic value sanity."""
    if df is None or df.empty:
        return ValidationResult(
            is_valid=False,
            row_count=0,
            column_count=0,
            errors=["The uploaded dataset is empty."],
        )

    mapping = map_column_names(list(df.columns))
    canonical_present = set(mapping.values())
    missing = [col for col in CORE_REQUIRED_COLUMNS if col not in canonical_present]

    errors: list[str] = []
    warnings: list[str] = []

    if missing:
        errors.append(
            "Missing required network flow columns (or recognized aliases): "
            + ", ".join(missing)
        )

    if len(df) < 10:
        warnings.append(
            f"Dataset only has {len(df)} rows; Isolation Forest works best with at least 20+ flows."
        )

    # Check missing values across columns
    null_counts = df.isna().sum()
    cols_with_nulls = [f"{col} ({int(cnt)})" for col, cnt in null_counts.items() if cnt > 0]
    if cols_with_nulls:
        warnings.append("Missing values detected in: " + ", ".join(cols_with_nulls))

    # Validate IP addresses on mapped columns if present
    reverse_map = {v: k for k, v in mapping.items()}
    for ip_col in ("source_ip", "destination_ip"):
        raw_col = reverse_map.get(ip_col)
        if raw_col:
            sample_series = df[raw_col].dropna().head(200)
            invalid_count = sum(1 for val in sample_series if not is_valid_ip(val))
            if invalid_count > 0:
                warnings.append(
                    f"Column '{raw_col}' contains {invalid_count} non-standard IP value(s) in sample check."
                )

    # Validate port ranges if mapped
    for port_col in ("source_port", "destination_port"):
        raw_col = reverse_map.get(port_col)
        if raw_col:
            numeric_ports = pd.to_numeric(df[raw_col], errors="coerce").dropna()
            bad_ports = numeric_ports[(numeric_ports < 0) | (numeric_ports > 65535)]
            if len(bad_ports) > 0:
                warnings.append(
                    f"Column '{raw_col}' has {len(bad_ports)} port value(s) outside 0-65535."
                )

    return ValidationResult(
        is_valid=len(errors) == 0,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        mapped_columns=mapping,
        missing_columns=missing,
        errors=errors,
        warnings=warnings,
    )


def validate_uploaded_document(filename: str, size_bytes: int) -> tuple[bool, str]:
    """Validate uploaded knowledge base file extension and size."""
    lower = filename.lower()
    if not (lower.endswith(".pdf") or lower.endswith(".txt") or lower.endswith(".md")):
        return False, "Unsupported document format. Please upload a .pdf, .txt, or .md file."
    if size_bytes <= 0:
        return False, "Uploaded document is empty."
    if size_bytes > 25 * 1024 * 1024:
        return False, "Document exceeds 25 MB limit."
    return True, "Valid document."
