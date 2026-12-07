"""Generative AI Cybersecurity Assistant integrating Groq / Gemini, Pydantic, and RAG."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from config.settings import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    get_api_key,
)
from modules.anomaly_detector import AnomalyDetectionResult
from modules.rag_pipeline import RetrievedPassage
from utils.helpers import format_bytes


class SecurityAnalysisOutput(BaseModel):
    """Structured Pydantic output for AI-assisted cybersecurity incident analysis."""

    executive_summary: str = Field(
        description="Concise summary of observed network activity and key ML findings."
    )
    key_anomalies_explained: list[str] = Field(
        default_factory=list,
        description="Bullet points explaining the most significant anomalous flows and why they stood out.",
    )
    potential_risk_classification: Literal["Low", "Medium", "High", "Critical"] = Field(
        default="Medium",
        description="Preliminary triage risk tier based on observed anomalies and port/volume behavior.",
    )
    evidence_vs_assessment: str = Field(
        description="Clear separation of observed log facts, ML anomaly scores, and general cybersecurity concepts."
    )
    defensive_recommendations: list[str] = Field(
        default_factory=list,
        description="Practical defensive investigation steps for a SOC analyst.",
    )


SYSTEM_PROMPT = """You are a senior defensive cybersecurity analyst and SOC assistant.
Your role is educational and defensive threat intelligence analysis.

STRICT GROUNDING RULES:
1. Never fabricate IP addresses, ports, timestamps, flow counts, statistics, or document citations.
2. Only cite values present in the provided NETWORK TELEMETRY, ML ANOMALY RESULTS, and RETRIEVED DOCUMENTS.
3. Explicitly distinguish between:
   - Observed Facts (raw counts, IPs, ports, byte volumes from logs)
   - Model-Generated Assessments (Isolation Forest anomaly scores and statistical outliers — NOT confirmed attacks)
   - General Cybersecurity Knowledge / Retrieved Threat Intel (citing document name and page number when used)
4. Only provide defensive, investigative, and remediation guidance. Never suggest offensive actions or exploitation.
"""


def build_llm_client(
    provider: str,
    model_name: str | None = None,
    api_key_override: str | None = None,
    temperature: float = 0.2,
):
    """Instantiate a LangChain ChatModel for Groq or Google Gemini."""
    provider_norm = provider.strip().lower()
    api_key = get_api_key(provider_norm, override_key=api_key_override)
    if not api_key:
        return None

    if provider_norm == "groq":
        chosen_model = model_name or DEFAULT_GROQ_MODEL
        return ChatGroq(
            model=chosen_model,
            api_key=api_key,
            temperature=temperature,
        )
    if provider_norm == "gemini":
        chosen_model = model_name or DEFAULT_GEMINI_MODEL
        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=api_key,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


def format_analytics_context(
    network_summary: dict[str, Any] | None,
    anomaly_result: AnomalyDetectionResult | None,
    passages: list[RetrievedPassage] | None,
) -> str:
    """Build a grounded context block combining log analytics, ML anomalies, and RAG passages."""
    sections: list[str] = []

    if network_summary:
        proto_str = ", ".join(
            f"{k}: {v}" for k, v in network_summary.get("protocol_distribution", {}).items()
        )
        top_ports = network_summary.get("top_destination_ports", [])[:6]
        ports_str = ", ".join(
            f"{p['destination_port']} ({p['service']}, {p['flows']} flows)" for p in top_ports
        )
        sens_ports = network_summary.get("sensitive_ports_summary", [])
        sens_str = (
            ", ".join(
                f"Port {s['destination_port']} ({s['service']}): {s['flows']} flows"
                for s in sens_ports[:6]
            )
            or "None observed"
        )
        scanners = network_summary.get("multi_port_sources", [])
        scanner_str = (
            ", ".join(
                f"{s['source_ip']} contacted {s['distinct_dest_ports']} distinct ports"
                for s in scanners[:5]
            )
            or "None observed"
        )
        sections.append(
            "=== OBSERVED NETWORK TELEMETRY ===\n"
            f"- Total Flows: {network_summary.get('total_flows', 0):,}\n"
            f"- Unique Source IPs: {network_summary.get('unique_source_ips', 0)} | Unique Dest IPs: {network_summary.get('unique_dest_ips', 0)}\n"
            f"- Total Traffic Volume: {format_bytes(network_summary.get('total_bytes', 0))} across {network_summary.get('total_packets', 0):,} packets\n"
            f"- Protocol Breakdown: {proto_str}\n"
            f"- Top Destination Ports: {ports_str}\n"
            f"- Sensitive/Non-Standard Ports Seen: {sens_str}\n"
            f"- High Port Fan-Out Sources: {scanner_str}"
        )
    else:
        sections.append("=== OBSERVED NETWORK TELEMETRY ===\nNo network dataset currently loaded.")

    if anomaly_result is not None:
        anom_df = anomaly_result.scored_df[anomaly_result.scored_df["is_anomaly"]].sort_values(
            "anomaly_score", ascending=False
        )
        top_rows = anom_df.head(8)
        flow_lines = []
        for row in top_rows.itertuples(index=False):
            flow_lines.append(
                f"  * {row.source_ip}:{row.source_port} -> {row.destination_ip}:{row.destination_port} "
                f"({row.protocol}) | {format_bytes(row.byte_count)}, {row.packet_count} pkts, {row.duration:.2f}s | "
                f"Score={row.anomaly_score:.3f} [{row.severity_tier}] | Reason: {row.anomaly_reasons}"
            )
        flows_text = "\n".join(flow_lines) if flow_lines else "  No flows flagged as anomalous."
        sections.append(
            "=== ML ANOMALY DETECTION (ISOLATION FOREST) ===\n"
            f"- Flagged Anomalous Flows: {anomaly_result.anomalous_flows} / {anomaly_result.total_flows} ({anomaly_result.anomaly_rate_pct}%)\n"
            f"- Contamination Parameter: {anomaly_result.contamination}\n"
            f"- Severity Breakdown: {anomaly_result.severity_breakdown}\n"
            f"- Top Flagged Flows:\n{flows_text}\n"
            f"- Note: {anomaly_result.disclaimer}"
        )
    else:
        sections.append("=== ML ANOMALY DETECTION ===\nAnomaly detection has not been executed yet.")

    if passages:
        doc_lines = []
        for idx, p in enumerate(passages, start=1):
            doc_lines.append(
                f"[{idx}] Source: {p.source} (Page {p.page}, Similarity {p.similarity_score:.2f})\n"
                f"Excerpt: {p.content}"
            )
        sections.append("=== RETRIEVED THREAT INTELLIGENCE DOCUMENTS ===\n" + "\n\n".join(doc_lines))
    else:
        sections.append("=== RETRIEVED THREAT INTELLIGENCE DOCUMENTS ===\nNo matching knowledge-base passages retrieved.")

    return "\n\n".join(sections)


def answer_security_question(
    question: str,
    network_summary: dict[str, Any] | None,
    anomaly_result: AnomalyDetectionResult | None,
    passages: list[RetrievedPassage] | None,
    provider: str = "groq",
    model_name: str | None = None,
    api_key_override: str | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Answer a cybersecurity question using LLM + RAG + telemetry, with non-LLM fallback."""
    context_block = format_analytics_context(network_summary, anomaly_result, passages)
    llm = build_llm_client(provider=provider, model_name=model_name, api_key_override=api_key_override)

    if llm is None:
        fallback_text = _build_deterministic_answer(
            question=question,
            network_summary=network_summary,
            anomaly_result=anomaly_result,
            passages=passages,
            provider=provider,
        )
        return {
            "answer": fallback_text,
            "used_llm": False,
            "provider": provider,
            "citations": [
                {"source": p.source, "page": p.page, "similarity": p.similarity_score}
                for p in (passages or [])
            ],
        }

    history_text = ""
    if chat_history:
        recent = chat_history[-4:]
        history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent)
        history_text = f"\n=== RECENT CONVERSATION ===\n{history_text}\n"

    user_prompt = (
        f"{context_block}\n"
        f"{history_text}\n"
        f"=== ANALYST QUESTION ===\n{question}\n\n"
        "Provide a clear, structured, defensive SOC response grounded strictly in the context above. "
        "Cite retrieved document filenames and page numbers where relevant."
    )

    try:
        response = llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        return {
            "answer": content,
            "used_llm": True,
            "provider": provider,
            "citations": [
                {"source": p.source, "page": p.page, "similarity": p.similarity_score}
                for p in (passages or [])
            ],
        }
    except Exception as exc:  # noqa: BLE001
        fallback_text = _build_deterministic_answer(
            question=question,
            network_summary=network_summary,
            anomaly_result=anomaly_result,
            passages=passages,
            provider=provider,
            error_note=str(exc),
        )
        return {
            "answer": fallback_text,
            "used_llm": False,
            "provider": provider,
            "error": str(exc),
            "citations": [
                {"source": p.source, "page": p.page, "similarity": p.similarity_score}
                for p in (passages or [])
            ],
        }


def generate_structured_analysis(
    network_summary: dict[str, Any] | None,
    anomaly_result: AnomalyDetectionResult | None,
    passages: list[RetrievedPassage] | None,
    provider: str = "groq",
    model_name: str | None = None,
    api_key_override: str | None = None,
) -> tuple[SecurityAnalysisOutput, bool]:
    """Generate a Pydantic-validated structured security analysis using LLM or deterministic fallback."""
    llm = build_llm_client(provider=provider, model_name=model_name, api_key_override=api_key_override)
    if llm is None:
        return _build_deterministic_structured_output(network_summary, anomaly_result, passages), False

    context_block = format_analytics_context(network_summary, anomaly_result, passages)
    prompt = (
        f"{context_block}\n\n"
        "Generate a structured defensive security assessment based strictly on the observed data and retrieved documentation."
    )

    try:
        structured_llm = llm.with_structured_output(SecurityAnalysisOutput)
        result = structured_llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        if isinstance(result, SecurityAnalysisOutput):
            return result, True
        return SecurityAnalysisOutput.model_validate(result), True
    except Exception:  # noqa: BLE001
        return _build_deterministic_structured_output(network_summary, anomaly_result, passages), False


def _build_deterministic_structured_output(
    network_summary: dict[str, Any] | None,
    anomaly_result: AnomalyDetectionResult | None,
    passages: list[RetrievedPassage] | None,
) -> SecurityAnalysisOutput:
    """Create a deterministic SecurityAnalysisOutput when no LLM key is available."""
    total_flows = network_summary.get("total_flows", 0) if network_summary else 0
    anom_count = anomaly_result.anomalous_flows if anomaly_result else 0
    anom_rate = anomaly_result.anomaly_rate_pct if anomaly_result else 0.0

    risk: Literal["Low", "Medium", "High", "Critical"] = "Low"
    if anomaly_result:
        high_count = anomaly_result.severity_breakdown.get("High", 0)
        if high_count >= 5 or anom_rate >= 12.0:
            risk = "High"
        elif anom_count > 0:
            risk = "Medium"

    anomalies_list: list[str] = []
    if anomaly_result and anomaly_result.anomalous_flows > 0:
        top_df = anomaly_result.scored_df[anomaly_result.scored_df["is_anomaly"]].sort_values(
            "anomaly_score", ascending=False
        ).head(5)
        for row in top_df.itertuples(index=False):
            anomalies_list.append(
                f"{row.source_ip} -> {row.destination_ip}:{row.destination_port} ({row.protocol}) | "
                f"Score {row.anomaly_score:.3f} [{row.severity_tier}] — {row.anomaly_reasons}"
            )
    else:
        anomalies_list.append("No anomalous flows currently flagged.")

    recommendations = [
        "Verify flagged source IPs against internal asset inventory and authorized maintenance windows.",
        "Inspect firewall and endpoint logs for hosts contacting non-standard or administrative ports (e.g., 22, 445, 3389, 4444, 31337).",
        "Correlate high-byte outbound transfers with authorized backup/API activity before escalating.",
        "Review DNS query logs for any anomalous UDP/53 flows with unusually high packet or byte counts.",
    ]

    doc_note = (
        f"Referenced {len(passages)} knowledge-base passage(s)."
        if passages
        else "No knowledge-base passages retrieved."
    )

    return SecurityAnalysisOutput(
        executive_summary=(
            f"Analyzed {total_flows:,} network flows using Pandas statistical profiling and Scikit-learn Isolation Forest. "
            f"The model flagged {anom_count} flow(s) ({anom_rate}%) as statistical outliers requiring analyst triage. "
            f"(Deterministic offline summary; configure a Groq or Gemini API key for full GenAI synthesis.)"
        ),
        key_anomalies_explained=anomalies_list,
        potential_risk_classification=risk,
        evidence_vs_assessment=(
            f"Observed telemetry covers {total_flows:,} flows. Isolation Forest scores indicate statistical deviation "
            f"from baseline distributions and are not confirmed security breaches. {doc_note}"
        ),
        defensive_recommendations=recommendations,
    )


def _build_deterministic_answer(
    question: str,
    network_summary: dict[str, Any] | None,
    anomaly_result: AnomalyDetectionResult | None,
    passages: list[RetrievedPassage] | None,
    provider: str,
    error_note: str | None = None,
) -> str:
    """Provide an informative offline response when API keys are missing or an API call fails."""
    header = (
        f"> **LLM Notice:** `{provider.upper()}` API error ({error_note}). Showing deterministic telemetry + RAG synthesis."
        if error_note
        else f"> **Offline Analytical Mode:** No `{provider.upper()}` API key configured in `.env` or sidebar. "
        "Non-LLM analytics and ChromaDB retrieval remain fully operational. Configure `GROQ_API_KEY` or `GOOGLE_API_KEY` for generative synthesis."
    )

    lines = [header, "", f"### Analytical Summary for: *{question}*", ""]

    if network_summary:
        lines.append("**Observed Network Facts:**")
        lines.append(
            f"- Analyzed **{network_summary.get('total_flows', 0):,}** flows across "
            f"**{network_summary.get('unique_source_ips', 0)}** source IPs and "
            f"**{network_summary.get('unique_dest_ips', 0)}** destination IPs "
            f"({format_bytes(network_summary.get('total_bytes', 0))} total)."
        )
        if network_summary.get("multi_port_sources"):
            scanners = ", ".join(
                f"`{s['source_ip']}` ({s['distinct_dest_ports']} ports)"
                for s in network_summary["multi_port_sources"][:4]
            )
            lines.append(f"- Multi-port fan-out sources observed: {scanners}.")
        lines.append("")

    if anomaly_result is not None:
        lines.append("**Model-Generated Anomaly Assessment (Isolation Forest):**")
        lines.append(
            f"- Flagged **{anomaly_result.anomalous_flows}** of **{anomaly_result.total_flows}** flows "
            f"({anomaly_result.anomaly_rate_pct}%) as statistical anomalies (requires analyst verification)."
        )
        top_df = anomaly_result.scored_df[anomaly_result.scored_df["is_anomaly"]].sort_values(
            "anomaly_score", ascending=False
        ).head(5)
        for row in top_df.itertuples(index=False):
            lines.append(
                f"  - `{row.source_ip}` → `{row.destination_ip}:{row.destination_port}` ({row.protocol}) "
                f"| Score `{row.anomaly_score:.3f}` [{row.severity_tier}] — {row.anomaly_reasons}"
            )
        lines.append("")

    if passages:
        lines.append("**Retrieved Threat Intelligence References:**")
        for p in passages:
            snippet = p.content[:280].replace("\n", " ")
            lines.append(f"- **{p.source}** (Page {p.page}, Similarity {p.similarity_score:.2f}): {snippet}...")
        lines.append("")

    lines.append("**Recommended Defensive Next Steps:**")
    lines.append("- Validate flagged hosts against authorized asset and service baselines.")
    lines.append("- Inspect firewall, DNS, and authentication logs around the flagged timestamps.")
    return "\n".join(lines)
