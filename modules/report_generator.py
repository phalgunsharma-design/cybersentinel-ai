"""Structured incident report generation and PDF / CSV export."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
from fpdf import FPDF
from pydantic import BaseModel, Field

from config.settings import REPORTS_DIR
from modules.anomaly_detector import AnomalyDetectionResult
from modules.llm_assistant import SecurityAnalysisOutput
from modules.rag_pipeline import RetrievedPassage
from utils.helpers import (
    format_bytes,
    generate_incident_id,
    get_utc_timestamp,
    sanitize_filename,
)


class IncidentReportData(BaseModel):
    """Pydantic schema for a structured cybersecurity incident report."""

    incident_id: str
    analysis_timestamp: str
    dataset_name: str
    llm_provider_used: str
    network_traffic_summary: dict[str, Any] = Field(default_factory=dict)
    detected_anomalies_summary: dict[str, Any] = Field(default_factory=dict)
    statistical_observations: list[str] = Field(default_factory=list)
    potential_risk_classification: str = "Medium"
    supporting_evidence: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_documentation: list[dict[str, Any]] = Field(default_factory=list)
    ai_narrative_summary: str = ""
    evidence_vs_assessment: str = ""
    recommended_defensive_steps: list[str] = Field(default_factory=list)


def build_incident_report(
    dataset_name: str,
    network_summary: dict[str, Any],
    anomaly_result: AnomalyDetectionResult,
    passages: list[RetrievedPassage],
    ai_analysis: SecurityAnalysisOutput,
    llm_provider_used: str,
) -> IncidentReportData:
    """Assemble a complete structured incident report from all pipeline stages."""
    incident_id = generate_incident_id()
    timestamp = get_utc_timestamp()

    observations = [
        f"Total network flows analyzed: {network_summary.get('total_flows', 0):,}",
        f"Unique source IPs: {network_summary.get('unique_source_ips', 0)} | Unique destination IPs: {network_summary.get('unique_dest_ips', 0)}",
        f"Total volume transferred: {format_bytes(network_summary.get('total_bytes', 0))} across {network_summary.get('total_packets', 0):,} packets",
        f"Average flow duration: {network_summary.get('avg_duration', 0):.3f}s (median {network_summary.get('median_duration', 0):.3f}s)",
        "Protocol mix: "
        + ", ".join(
            f"{k} ({v})" for k, v in network_summary.get("protocol_distribution", {}).items()
        ),
    ]
    if network_summary.get("multi_port_sources"):
        for src in network_summary["multi_port_sources"][:3]:
            observations.append(
                f"Multi-port fan-out observed from {src['source_ip']}: {src['distinct_dest_ports']} distinct destination ports."
            )

    anom_df = anomaly_result.scored_df[anomaly_result.scored_df["is_anomaly"]].sort_values(
        "anomaly_score", ascending=False
    )
    evidence_rows: list[dict[str, Any]] = []
    for row in anom_df.head(15).itertuples(index=False):
        evidence_rows.append(
            {
                "timestamp": str(row.timestamp),
                "source_ip": row.source_ip,
                "destination_ip": row.destination_ip,
                "destination_port": int(row.destination_port),
                "protocol": row.protocol,
                "packet_count": int(row.packet_count),
                "byte_count": int(row.byte_count),
                "duration": round(float(row.duration), 3),
                "anomaly_score": round(float(row.anomaly_score), 4),
                "severity_tier": row.severity_tier,
                "reasons": row.anomaly_reasons,
            }
        )

    retrieved_docs = [
        {
            "source": p.source,
            "page": p.page,
            "similarity_score": p.similarity_score,
            "excerpt": p.content[:350].replace("\n", " "),
        }
        for p in passages
    ]

    anomalies_summary = {
        "anomalous_flows": anomaly_result.anomalous_flows,
        "total_flows": anomaly_result.total_flows,
        "anomaly_rate_pct": anomaly_result.anomaly_rate_pct,
        "contamination": anomaly_result.contamination,
        "severity_breakdown": anomaly_result.severity_breakdown,
        "evaluation_metrics": anomaly_result.evaluation_metrics,
        "disclaimer": anomaly_result.disclaimer,
    }

    return IncidentReportData(
        incident_id=incident_id,
        analysis_timestamp=timestamp,
        dataset_name=dataset_name,
        llm_provider_used=llm_provider_used,
        network_traffic_summary={
            "total_flows": network_summary.get("total_flows", 0),
            "unique_source_ips": network_summary.get("unique_source_ips", 0),
            "unique_dest_ips": network_summary.get("unique_dest_ips", 0),
            "total_bytes": network_summary.get("total_bytes", 0),
            "total_packets": network_summary.get("total_packets", 0),
            "protocol_distribution": network_summary.get("protocol_distribution", {}),
            "time_range": network_summary.get("time_range", {}),
        },
        detected_anomalies_summary=anomalies_summary,
        statistical_observations=observations,
        potential_risk_classification=ai_analysis.potential_risk_classification,
        supporting_evidence=evidence_rows,
        retrieved_documentation=retrieved_docs,
        ai_narrative_summary=ai_analysis.executive_summary,
        evidence_vs_assessment=ai_analysis.evidence_vs_assessment,
        recommended_defensive_steps=ai_analysis.defensive_recommendations,
    )


def _safe_pdf_text(text: Any) -> str:
    """Normalize text for FPDF core Latin-1 fonts without raising encoding errors."""
    s = str(text)
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2022": "*",
        "\u2192": "->",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", errors="replace").decode("latin-1")


class _SOCReportPDF(FPDF):
    """Custom PDF layout for Cybersecurity Incident Reports."""

    def header(self) -> None:
        self.set_fill_color(10, 20, 42)
        self.rect(0, 0, 210, 20, "F")
        self.set_xy(10, 6)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(0, 212, 255)
        self.cell(0, 8, "AI-POWERED CYBER THREAT INTELLIGENCE - INCIDENT REPORT", align="L")
        self.ln(16)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            8,
            f"Defensive Educational SOC Report | Page {self.page_no()}",
            align="C",
        )


def export_report_to_pdf(
    report: IncidentReportData,
    save_to_disk: bool = True,
) -> tuple[bytes, Path | None]:
    """Render an IncidentReportData object into a formatted PDF and optionally save under reports/."""
    pdf = _SOCReportPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    def section_title(title: str) -> None:
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_fill_color(19, 32, 56)
        pdf.set_text_color(226, 232, 240)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(pdf.epw, 8, _safe_pdf_text(f"  {title}"), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 10)

    def write_para(text: str, height: float = 5.5) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, height, _safe_pdf_text(text), new_x="LMARGIN", new_y="NEXT")

    # Metadata box
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(15, 23, 42)
    meta_lines = [
        f"Incident ID: {report.incident_id}    |    Risk Classification (Preliminary): {report.potential_risk_classification}",
        f"Timestamp: {report.analysis_timestamp}    |    Dataset: {report.dataset_name}",
        f"Analysis Engine: {report.llm_provider_used}",
    ]
    for line in meta_lines:
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 6, _safe_pdf_text(line), new_x="LMARGIN", new_y="NEXT")

    section_title("1. Executive Summary")
    write_para(report.ai_narrative_summary)

    section_title("2. Network Traffic & Statistical Observations")
    for obs in report.statistical_observations:
        write_para(f"- {obs}")

    section_title("3. Isolation Forest Anomaly Detection Summary")
    anom_sum = report.detected_anomalies_summary
    write_para(
        f"Flagged {anom_sum.get('anomalous_flows', 0)} anomalous flows out of "
        f"{anom_sum.get('total_flows', 0)} ({anom_sum.get('anomaly_rate_pct', 0)}%). "
        f"Severity Breakdown: {anom_sum.get('severity_breakdown', {})}"
    )
    pdf.ln(1)
    pdf.set_font("Helvetica", "I", 9)
    write_para(f"Note: {anom_sum.get('disclaimer', '')}", height=5.0)
    pdf.set_font("Helvetica", "", 10)

    section_title("4. Supporting Evidence (Top Flagged Flows)")
    if not report.supporting_evidence:
        write_para("No anomalous flows flagged.", height=6.0)
    else:
        for idx, ev in enumerate(report.supporting_evidence[:10], start=1):
            line = (
                f"{idx}. {ev['source_ip']} -> {ev['destination_ip']}:{ev['destination_port']} "
                f"({ev['protocol']}) | {format_bytes(ev['byte_count'])}, {ev['packet_count']} pkts | "
                f"Score: {ev['anomaly_score']} [{ev['severity_tier']}] | {ev['reasons']}"
            )
            write_para(line, height=5.2)

    section_title("5. Evidence vs. Model Assessment Distinction")
    write_para(report.evidence_vs_assessment)

    section_title("6. Retrieved Threat Intelligence Citations")
    if not report.retrieved_documentation:
        write_para("No RAG documents retrieved.", height=6.0)
    else:
        for doc in report.retrieved_documentation:
            pdf.set_font("Helvetica", "B", 9.5)
            write_para(
                f"- {doc['source']} (Page {doc['page']}, Similarity {doc['similarity_score']})",
                height=5.5,
            )
            pdf.set_font("Helvetica", "", 9)
            write_para(f"  {doc['excerpt']}...", height=5.0)

    section_title("7. Recommended Defensive Investigation Steps")
    pdf.set_font("Helvetica", "", 10)
    for step in report.recommended_defensive_steps:
        write_para(f"- {step}")

    pdf_bytes = bytes(pdf.output())
    saved_path: Path | None = None
    if save_to_disk:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        saved_path = REPORTS_DIR / f"{sanitize_filename(report.incident_id)}.pdf"
        saved_path.write_bytes(pdf_bytes)

    return pdf_bytes, saved_path


def export_report_to_csv(
    report: IncidentReportData,
    save_to_disk: bool = True,
) -> tuple[bytes, Path | None]:
    """Export incident metadata and supporting anomalous flow evidence as CSV."""
    rows: list[dict[str, Any]] = []
    if report.supporting_evidence:
        for ev in report.supporting_evidence:
            rows.append(
                {
                    "incident_id": report.incident_id,
                    "analysis_timestamp": report.analysis_timestamp,
                    "dataset_name": report.dataset_name,
                    "risk_classification": report.potential_risk_classification,
                    **ev,
                }
            )
    else:
        rows.append(
            {
                "incident_id": report.incident_id,
                "analysis_timestamp": report.analysis_timestamp,
                "dataset_name": report.dataset_name,
                "risk_classification": report.potential_risk_classification,
                "note": "No anomalous flows flagged",
            }
        )

    out_df = pd.DataFrame(rows)
    csv_buf = StringIO()
    out_df.to_csv(csv_buf, index=False)
    csv_bytes = csv_buf.getvalue().encode("utf-8")

    saved_path: Path | None = None
    if save_to_disk:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        saved_path = REPORTS_DIR / f"{sanitize_filename(report.incident_id)}.csv"
        saved_path.write_bytes(csv_bytes)

    return csv_bytes, saved_path
