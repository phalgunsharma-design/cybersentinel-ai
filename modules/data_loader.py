"""Data loading utilities for CSV network traffic datasets."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import SAMPLE_LOGS_PATH


def load_csv_from_path(file_path: Path | str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV network traffic dataset from disk."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = _read_csv_with_fallback(path.read_bytes())
    metadata = {
        "filename": path.name,
        "source": str(path),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "size_bytes": int(path.stat().st_size),
    }
    return df, metadata


def load_csv_from_upload(uploaded_file: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV network traffic dataset from a Streamlit UploadedFile or file-like object."""
    if uploaded_file is None:
        raise ValueError("No file provided for loading.")

    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    df = _read_csv_with_fallback(raw_bytes)
    filename = getattr(uploaded_file, "name", "uploaded_network_logs.csv")
    metadata = {
        "filename": filename,
        "source": "user_upload",
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "size_bytes": int(len(raw_bytes)),
    }
    return df, metadata


def load_sample_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the built-in synthetic sample network logs CSV."""
    return load_csv_from_path(SAMPLE_LOGS_PATH)


def _read_csv_with_fallback(raw_bytes: bytes) -> pd.DataFrame:
    """Decode CSV bytes using UTF-8 first, then Latin-1 fallback."""
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            df = pd.read_csv(StringIO(text))
            if df.empty and len(df.columns) == 0:
                raise ValueError("CSV contains no columns or data.")
            return df
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise ValueError(f"Unable to parse CSV file: {last_error}") from last_error
