"""Machine learning anomaly detection using Scikit-learn Isolation Forest."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config.settings import DEFAULT_CONTAMINATION, DEFAULT_N_ESTIMATORS, RANDOM_STATE
from utils.helpers import format_bytes


ML_NUMERIC_FEATURES = [
    "source_port",
    "destination_port",
    "packet_count",
    "byte_count",
    "duration",
    "bytes_per_packet",
    "bytes_per_second",
    "packets_per_second",
    "is_well_known_port",
]


@dataclass
class AnomalyDetectionResult:
    """Container for Isolation Forest predictions, summaries, and optional evaluation metrics."""

    scored_df: pd.DataFrame
    total_flows: int
    anomalous_flows: int
    anomaly_rate_pct: float
    contamination: float
    n_estimators: int
    feature_columns: list[str] = field(default_factory=list)
    severity_breakdown: dict[str, int] = field(default_factory=dict)
    top_anomalous_sources: list[dict[str, Any]] = field(default_factory=list)
    top_anomalous_ports: list[dict[str, Any]] = field(default_factory=list)
    evaluation_metrics: dict[str, Any] | None = None
    disclaimer: str = (
        "Isolation Forest outputs statistical anomaly scores indicating deviation from baseline traffic. "
        "A high anomaly score is an investigative lead, NOT a confirmed security threat."
    )


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = DEFAULT_CONTAMINATION,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    random_state: int = RANDOM_STATE,
) -> AnomalyDetectionResult:
    """Run Isolation Forest anomaly detection and optionally evaluate against ground-truth labels."""
    if df is None or df.empty:
        raise ValueError("Cannot run anomaly detection on an empty dataset.")
    if not (0.01 <= contamination <= 0.45):
        raise ValueError("Contamination must be between 0.01 and 0.45.")

    result_df = df.copy()

    # Build numeric feature matrix including one-hot/ordinal protocol encoding
    feature_df, used_features = _build_feature_matrix(result_df)

    # Fit scaler and Isolation Forest
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_df)

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,
    )
    raw_preds = model.fit_predict(scaled_features)
    # decision_function: positive = normal, negative = anomalous
    raw_decision = model.decision_function(scaled_features)

    # Convert decision_function into normalized 0..1 risk score (higher = more anomalous)
    inverted = -raw_decision
    min_val, max_val = float(inverted.min()), float(inverted.max())
    if max_val - min_val > 1e-9:
        risk_scores = (inverted - min_val) / (max_val - min_val)
    else:
        risk_scores = np.zeros_like(inverted)

    result_df["isolation_raw_score"] = np.round(raw_decision, 4)
    result_df["anomaly_score"] = np.round(risk_scores, 4)
    result_df["is_anomaly"] = raw_preds == -1
    result_df["prediction_label"] = np.where(
        result_df["is_anomaly"], "Anomalous (Model Flag)", "Normal Baseline"
    )
    result_df["severity_tier"] = _assign_severity_tiers(
        result_df["anomaly_score"], result_df["is_anomaly"]
    )
    result_df["anomaly_reasons"] = _explain_anomalies(result_df)

    anomalous_df = result_df[result_df["is_anomaly"]]
    anomalous_count = int(len(anomalous_df))
    total_count = int(len(result_df))
    anomaly_rate = round((anomalous_count / total_count) * 100.0, 2) if total_count else 0.0

    severity_counts = (
        result_df["severity_tier"].value_counts().to_dict()
        if not result_df.empty
        else {}
    )
    severity_breakdown = {str(k): int(v) for k, v in severity_counts.items()}

    top_sources: list[dict[str, Any]] = []
    top_ports: list[dict[str, Any]] = []
    if not anomalous_df.empty:
        top_sources = (
            anomalous_df.groupby("source_ip", as_index=False)
            .agg(
                anomalous_flows=("source_ip", "count"),
                max_anomaly_score=("anomaly_score", "max"),
                total_bytes=("byte_count", "sum"),
            )
            .sort_values(["anomalous_flows", "max_anomaly_score"], ascending=False)
            .head(8)
            .to_dict(orient="records")
        )
        top_ports = (
            anomalous_df.groupby(["destination_port", "port_service"], as_index=False)
            .agg(
                anomalous_flows=("destination_port", "count"),
                avg_anomaly_score=("anomaly_score", "mean"),
            )
            .sort_values("anomalous_flows", ascending=False)
            .head(8)
            .to_dict(orient="records")
        )

    # Optional train/test split evaluation if synthetic/ground-truth label exists
    evaluation_metrics = _evaluate_if_labeled(
        feature_df=feature_df,
        df=result_df,
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )

    return AnomalyDetectionResult(
        scored_df=result_df,
        total_flows=total_count,
        anomalous_flows=anomalous_count,
        anomaly_rate_pct=anomaly_rate,
        contamination=contamination,
        n_estimators=n_estimators,
        feature_columns=used_features,
        severity_breakdown=severity_breakdown,
        top_anomalous_sources=top_sources,
        top_anomalous_ports=top_ports,
        evaluation_metrics=evaluation_metrics,
    )


def _build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Construct numeric feature matrix for Isolation Forest."""
    available = [col for col in ML_NUMERIC_FEATURES if col in df.columns]
    feat_df = df[available].copy().astype(float)

    # Log-transform skewed volume features gently alongside raw ratios via log1p copy
    for skew_col in ("byte_count", "packet_count", "bytes_per_second"):
        if skew_col in feat_df.columns:
            feat_df[f"log_{skew_col}"] = np.log1p(np.maximum(feat_df[skew_col], 0.0))

    # Encode top protocols cleanly
    if "protocol" in df.columns:
        proto_dummies = pd.get_dummies(df["protocol"].astype(str), prefix="proto", dtype=float)
        feat_df = pd.concat([feat_df, proto_dummies], axis=1)

    feat_df = feat_df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return feat_df, list(feat_df.columns)


def _assign_severity_tiers(scores: pd.Series, is_anomaly: pd.Series) -> pd.Series:
    """Assign model-based severity tiers strictly as triage priorities."""
    tiers = []
    anomalous_scores = scores[is_anomaly]
    high_cut = float(anomalous_scores.quantile(0.75)) if len(anomalous_scores) >= 4 else 0.78
    med_cut = float(anomalous_scores.quantile(0.35)) if len(anomalous_scores) >= 4 else 0.62

    for score, flagged in zip(scores, is_anomaly):
        if not flagged:
            tiers.append("Baseline")
        elif score >= max(high_cut, 0.75):
            tiers.append("High")
        elif score >= med_cut:
            tiers.append("Medium")
        else:
            tiers.append("Low")
    return pd.Series(tiers, index=scores.index)


def _explain_anomalies(df: pd.DataFrame) -> pd.Series:
    """Produce concise statistical reasons why a flow stood out from baseline medians."""
    med_bytes = float(df["byte_count"].median())
    q95_bytes = float(df["byte_count"].quantile(0.95))
    q95_packets = float(df["packet_count"].quantile(0.95))
    q95_pps = float(df["packets_per_second"].quantile(0.95))
    q95_dur = float(df["duration"].quantile(0.95))

    unusual_ports = {21, 23, 135, 139, 445, 1433, 3306, 3389, 4444, 5900, 6667, 31337}
    reasons_list: list[str] = []

    for row in df.itertuples(index=False):
        if not row.is_anomaly:
            reasons_list.append("Within normal statistical baseline")
            continue

        reasons: list[str] = []
        if row.byte_count >= q95_bytes and row.byte_count > med_bytes * 5:
            reasons.append(f"High byte volume ({format_bytes(row.byte_count)})")
        if row.packet_count >= q95_packets:
            reasons.append(f"Elevated packet count ({row.packet_count:,})")
        if row.packets_per_second >= q95_pps:
            reasons.append(f"High packet rate ({row.packets_per_second:,.1f} pkt/s)")
        if row.duration >= q95_dur:
            reasons.append(f"Long flow duration ({row.duration:.1f}s)")
        if row.destination_port in unusual_ports:
            reasons.append(f"Sensitive/non-standard port ({row.destination_port}/{row.port_service})")
        if row.byte_count < 200 and row.packet_count <= 3 and row.duration < 0.1:
            reasons.append("Tiny rapid probe-like flow")

        if not reasons:
            reasons.append("Multivariate feature combination deviates from baseline")
        reasons_list.append("; ".join(reasons))

    return pd.Series(reasons_list, index=df.index)


def _evaluate_if_labeled(
    feature_df: pd.DataFrame,
    df: pd.DataFrame,
    contamination: float,
    n_estimators: int,
    random_state: int,
) -> dict[str, Any] | None:
    """Perform train/test split evaluation when a binary or normal/anomaly ground-truth label exists."""
    if "label" not in df.columns:
        return None

    normalized = df["label"].astype(str).str.strip().str.lower()
    valid_mask = ~normalized.isin({"", "unknown", "nan", "none"})
    if int(valid_mask.sum()) < 25:
        return None

    y_binary = (~normalized[valid_mask].isin({"normal", "benign", "0", "false"})).astype(int)
    # Need both classes to evaluate classification metrics meaningfully
    if y_binary.nunique() < 2:
        return None

    X_valid = feature_df.loc[valid_mask]
    X_train, X_test, y_train, y_test = train_test_split(
        X_valid,
        y_binary,
        test_size=0.30,
        random_state=random_state,
        stratify=y_binary,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Fit on training split (unsupervised Isolation Forest) and evaluate on held-out test split
    eval_model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,
    )
    eval_model.fit(X_train_scaled)
    test_preds = (eval_model.predict(X_test_scaled) == -1).astype(int)

    cm = confusion_matrix(y_test, test_preds, labels=[0, 1])
    return {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_positive_count": int(y_test.sum()),
        "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "note": "Evaluated with 70/30 stratified train/test split against dataset's simulated ground-truth labels.",
    }
