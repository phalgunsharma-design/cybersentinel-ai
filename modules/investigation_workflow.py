"""LangGraph multi-stage cybersecurity investigation workflow."""

from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from config.settings import DEFAULT_CONTAMINATION, RETRIEVAL_TOP_K
from modules.anomaly_detector import AnomalyDetectionResult, detect_anomalies
from modules.data_preprocessing import PreprocessingReport, preprocess_network_logs
from modules.llm_assistant import SecurityAnalysisOutput, generate_structured_analysis
from modules.network_analyzer import analyze_network_traffic
from modules.rag_pipeline import RetrievedPassage, ThreatIntelRAG
from modules.report_generator import IncidentReportData, build_incident_report
from utils.validators import ValidationResult, validate_network_dataframe


class InvestigationState(TypedDict, total=False):
    """Shared state passed across the 6 LangGraph investigation stages."""

    raw_df: pd.DataFrame
    dataset_name: str
    contamination: float
    provider: str
    model_name: str | None
    api_key_override: str | None
    rag_engine: ThreatIntelRAG | None

    validation_result: ValidationResult
    cleaned_df: pd.DataFrame
    preprocessing_report: PreprocessingReport
    network_summary: dict[str, Any]
    anomaly_result: AnomalyDetectionResult
    retrieved_passages: list[RetrievedPassage]
    ai_analysis: SecurityAnalysisOutput
    used_llm: bool
    incident_report: IncidentReportData
    stage_logs: list[dict[str, str]]
    error: str | None


def _append_log(state: InvestigationState, stage: str, status: str, detail: str) -> list[dict[str, str]]:
    logs = list(state.get("stage_logs", []))
    logs.append({"stage": stage, "status": status, "detail": detail})
    return logs


def _stage_validate_dataset(state: InvestigationState) -> InvestigationState:
    raw_df = state["raw_df"]
    val = validate_network_dataframe(raw_df)
    if not val.is_valid:
        return {
            "validation_result": val,
            "error": "; ".join(val.errors),
            "stage_logs": _append_log(
                state, "1. Dataset Validation", "Failed", "; ".join(val.errors)
            ),
        }
    return {
        "validation_result": val,
        "error": None,
        "stage_logs": _append_log(
            state,
            "1. Dataset Validation",
            "Completed",
            f"Validated {val.row_count:,} rows and {val.column_count} columns.",
        ),
    }


def _stage_analyze_traffic(state: InvestigationState) -> InvestigationState:
    if state.get("error"):
        return {}
    cleaned_df, prep_report = preprocess_network_logs(state["raw_df"])
    summary = analyze_network_traffic(cleaned_df)
    return {
        "cleaned_df": cleaned_df,
        "preprocessing_report": prep_report,
        "network_summary": summary,
        "stage_logs": _append_log(
            state,
            "2. Network Traffic Analysis",
            "Completed",
            f"Cleaned {prep_report.cleaned_rows:,} flows; identified {summary['unique_source_ips']} source IPs.",
        ),
    }


def _stage_detect_anomalies(state: InvestigationState) -> InvestigationState:
    if state.get("error"):
        return {}
    contamination = float(state.get("contamination", DEFAULT_CONTAMINATION))
    anom_res = detect_anomalies(state["cleaned_df"], contamination=contamination)
    return {
        "anomaly_result": anom_res,
        "stage_logs": _append_log(
            state,
            "3. Anomaly Detection",
            "Completed",
            f"Isolation Forest flagged {anom_res.anomalous_flows} anomalous flows ({anom_res.anomaly_rate_pct}%).",
        ),
    }


def _stage_retrieve_threat_intel(state: InvestigationState) -> InvestigationState:
    if state.get("error"):
        return {}
    rag = state.get("rag_engine")
    passages: list[RetrievedPassage] = []
    if rag is not None:
        anom_res = state["anomaly_result"]
        flagged_ports = sorted(
            {int(p["destination_port"]) for p in anom_res.top_anomalous_ports[:5]}
        )
        query = (
            f"network traffic anomaly detection port scan data exfiltration "
            f"ports {' '.join(str(p) for p in flagged_ports)} defensive investigation"
        )
        passages = rag.retrieve(query, top_k=RETRIEVAL_TOP_K)

    return {
        "retrieved_passages": passages,
        "stage_logs": _append_log(
            state,
            "4. Threat Intelligence Retrieval",
            "Completed",
            f"Retrieved {len(passages)} relevant knowledge-base passage(s) from ChromaDB.",
        ),
    }


def _stage_llm_explanation(state: InvestigationState) -> InvestigationState:
    if state.get("error"):
        return {}
    provider = state.get("provider", "groq")
    ai_analysis, used_llm = generate_structured_analysis(
        network_summary=state["network_summary"],
        anomaly_result=state["anomaly_result"],
        passages=state.get("retrieved_passages", []),
        provider=provider,
        model_name=state.get("model_name"),
        api_key_override=state.get("api_key_override"),
    )
    mode_label = f"{provider.upper()} LLM" if used_llm else "Offline Deterministic Fallback"
    return {
        "ai_analysis": ai_analysis,
        "used_llm": used_llm,
        "stage_logs": _append_log(
            state,
            "5. AI Security Explanation",
            "Completed",
            f"Generated Pydantic-structured assessment via {mode_label} (Risk: {ai_analysis.potential_risk_classification}).",
        ),
    }


def _stage_generate_report(state: InvestigationState) -> InvestigationState:
    if state.get("error"):
        return {}
    provider = state.get("provider", "groq")
    engine_label = f"{provider.upper()} (GenAI)" if state.get("used_llm") else "Offline Deterministic Engine"
    report = build_incident_report(
        dataset_name=state.get("dataset_name", "network_logs.csv"),
        network_summary=state["network_summary"],
        anomaly_result=state["anomaly_result"],
        passages=state.get("retrieved_passages", []),
        ai_analysis=state["ai_analysis"],
        llm_provider_used=engine_label,
    )
    return {
        "incident_report": report,
        "stage_logs": _append_log(
            state,
            "6. Incident Report Generation",
            "Completed",
            f"Assembled structured report {report.incident_id}.",
        ),
    }


def build_investigation_graph():
    """Compile the 6-stage LangGraph investigation pipeline."""
    graph = StateGraph(InvestigationState)
    graph.add_node("validate_dataset", _stage_validate_dataset)
    graph.add_node("analyze_traffic", _stage_analyze_traffic)
    graph.add_node("detect_anomalies", _stage_detect_anomalies)
    graph.add_node("retrieve_threat_intel", _stage_retrieve_threat_intel)
    graph.add_node("llm_explanation", _stage_llm_explanation)
    graph.add_node("generate_report", _stage_generate_report)

    graph.add_edge(START, "validate_dataset")
    graph.add_edge("validate_dataset", "analyze_traffic")
    graph.add_edge("analyze_traffic", "detect_anomalies")
    graph.add_edge("detect_anomalies", "retrieve_threat_intel")
    graph.add_edge("retrieve_threat_intel", "llm_explanation")
    graph.add_edge("llm_explanation", "generate_report")
    graph.add_edge("generate_report", END)
    return graph.compile()


def run_investigation_workflow(
    raw_df: pd.DataFrame,
    dataset_name: str,
    contamination: float = DEFAULT_CONTAMINATION,
    provider: str = "groq",
    model_name: str | None = None,
    api_key_override: str | None = None,
    rag_engine: ThreatIntelRAG | None = None,
) -> InvestigationState:
    """Execute the full 6-stage LangGraph cybersecurity investigation workflow."""
    compiled = build_investigation_graph()
    initial_state: InvestigationState = {
        "raw_df": raw_df,
        "dataset_name": dataset_name,
        "contamination": contamination,
        "provider": provider,
        "model_name": model_name,
        "api_key_override": api_key_override,
        "rag_engine": rag_engine,
        "stage_logs": [],
    }
    return compiled.invoke(initial_state)
