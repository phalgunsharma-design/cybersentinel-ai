"""Streamlit SOC-style web application for AI-Powered Cyber Threat Intelligence & Log Analysis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config.settings import (
    DEFAULT_CONTAMINATION,
    DEFAULT_N_ESTIMATORS,
    GEMINI_MODELS,
    GROQ_MODELS,
    KNOWLEDGE_BASE_DIR,
    THEME,
    get_api_key,
)
from modules.anomaly_detector import AnomalyDetectionResult, detect_anomalies
from modules.data_loader import load_csv_from_upload, load_sample_dataset
from modules.data_preprocessing import PreprocessingReport, preprocess_network_logs
from modules.investigation_workflow import run_investigation_workflow
from modules.llm_assistant import answer_security_question
from modules.network_analyzer import analyze_network_traffic
from modules.rag_pipeline import ThreatIntelRAG
from modules.report_generator import (
    IncidentReportData,
    export_report_to_csv,
    export_report_to_pdf,
)
from modules.visualizations import (
    plot_anomaly_score_distribution,
    plot_bytes_vs_packets_scatter,
    plot_protocol_distribution,
    plot_suspicious_traffic_trends,
    plot_top_ips_distribution,
    plot_traffic_volume_over_time,
)
from utils.helpers import format_bytes, format_number
from utils.validators import ValidationResult, validate_network_dataframe, validate_uploaded_document

st.set_page_config(
    page_title="CyberSentinel AI | Threat Intelligence & Log Analysis",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SOC_CSS = f"""
<style>
    .stApp {{
        background: linear-gradient(180deg, {THEME['bg_primary']} 0%, #0A1426 100%);
        color: {THEME['text_primary']};
    }}
    section[data-testid="stSidebar"] {{
        background-color: #091120;
        border-right: 1px solid {THEME['border']};
    }}
    .soc-banner {{
        background: linear-gradient(135deg, #0E1C36 0%, #13284A 100%);
        border: 1px solid {THEME['border']};
        border-left: 4px solid {THEME['accent_cyan']};
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1.2rem;
    }}
    .soc-banner h1 {{
        margin: 0;
        font-size: 1.55rem;
        color: {THEME['text_primary']};
        letter-spacing: 0.3px;
    }}
    .soc-banner p {{
        margin: 0.35rem 0 0 0;
        color: {THEME['text_secondary']};
        font-size: 0.92rem;
    }}
    .soc-kpi-card {{
        background-color: {THEME['bg_card']};
        border: 1px solid {THEME['border']};
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }}
    .soc-kpi-label {{
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {THEME['text_secondary']};
        margin-bottom: 0.25rem;
    }}
    .soc-kpi-value {{
        font-size: 1.55rem;
        font-weight: 700;
        color: {THEME['accent_cyan']};
    }}
    .soc-kpi-sub {{
        font-size: 0.78rem;
        color: {THEME['text_secondary']};
        margin-top: 0.2rem;
    }}
    .soc-notice {{
        background-color: rgba(0, 212, 255, 0.08);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.88rem;
        color: {THEME['text_primary']};
        margin-bottom: 1rem;
    }}
    .badge-high {{
        background-color: rgba(255, 77, 109, 0.18);
        color: #FF758F;
        border: 1px solid #FF4D6D;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.82rem;
    }}
    .badge-medium {{
        background-color: rgba(245, 158, 11, 0.18);
        color: #FBBF24;
        border: 1px solid #F59E0B;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.82rem;
    }}
    .badge-low {{
        background-color: rgba(16, 185, 129, 0.18);
        color: #34D399;
        border: 1px solid #10B981;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.82rem;
    }}
</style>
"""
st.markdown(SOC_CSS, unsafe_allow_html=True)

NAV_PAGES = [
    "Overview Dashboard",
    "Network Log Analyzer",
    "Anomaly Detection",
    "Threat Intelligence Knowledge Base",
    "AI Cybersecurity Chatbot",
    "Incident Reports",
    "About Project",
]


@st.cache_resource(show_spinner=False)
def get_rag_engine() -> ThreatIntelRAG:
    """Initialize and cache the ChromaDB + SentenceTransformer RAG pipeline."""
    rag = ThreatIntelRAG()
    stats = rag.get_collection_stats()
    if stats["total_chunks"] == 0 and KNOWLEDGE_BASE_DIR.exists():
        rag.ingest_directory(KNOWLEDGE_BASE_DIR)
    return rag


def _render_kpi_card(label: str, value: str, sub: str = "", value_color: str | None = None) -> None:
    color = value_color or THEME["accent_cyan"]
    st.markdown(
        f"""
        <div class="soc-kpi-card">
            <div class="soc-kpi-label">{label}</div>
            <div class="soc-kpi-value" style="color: {color};">{value}</div>
            <div class="soc-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _run_full_data_pipeline(
    raw_df: pd.DataFrame,
    dataset_name: str,
    contamination: float = DEFAULT_CONTAMINATION,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
) -> bool:
    """Validate, preprocess, analyze, and detect anomalies for a loaded DataFrame."""
    validation = validate_network_dataframe(raw_df)
    st.session_state["validation_result"] = validation
    st.session_state["raw_df"] = raw_df
    st.session_state["dataset_name"] = dataset_name

    if not validation.is_valid:
        st.session_state["cleaned_df"] = None
        st.session_state["network_summary"] = None
        st.session_state["anomaly_result"] = None
        return False

    cleaned_df, prep_report = preprocess_network_logs(raw_df)
    summary = analyze_network_traffic(cleaned_df)
    anomaly_res = detect_anomalies(
        cleaned_df,
        contamination=contamination,
        n_estimators=n_estimators,
    )

    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["prep_report"] = prep_report
    st.session_state["network_summary"] = summary
    st.session_state["anomaly_result"] = anomaly_res
    return True


def _init_session_state() -> None:
    """Initialize default session state on first load using synthetic sample data."""
    if "initialized" in st.session_state:
        return
    st.session_state["initialized"] = True
    st.session_state["chat_history"] = []
    st.session_state["workflow_state"] = None
    st.session_state["contamination"] = DEFAULT_CONTAMINATION
    st.session_state["n_estimators"] = DEFAULT_N_ESTIMATORS
    st.session_state["llm_provider"] = "groq"
    st.session_state["llm_model"] = GROQ_MODELS[0]
    st.session_state["api_key_override"] = ""

    try:
        sample_df, meta = load_sample_dataset()
        _run_full_data_pipeline(sample_df, meta["filename"])
    except Exception:  # noqa: BLE001
        st.session_state["raw_df"] = None
        st.session_state["cleaned_df"] = None
        st.session_state["network_summary"] = None
        st.session_state["anomaly_result"] = None


def _render_sidebar() -> str:
    """Render sidebar navigation, LLM settings, and active telemetry status."""
    with st.sidebar:
        st.markdown("## 🛡️ CyberSentinel AI")
        st.caption("Defensive Threat Intelligence & Log Analytics SOC")
        st.divider()

        page = st.radio("SOC Navigation", NAV_PAGES, label_visibility="collapsed")
        st.divider()

        with st.expander("⚙️ LLM & API Configuration", expanded=False):
            provider = st.selectbox(
                "LLM Provider",
                ["groq", "gemini"],
                index=0 if st.session_state.get("llm_provider", "groq") == "groq" else 1,
            )
            st.session_state["llm_provider"] = provider
            models = GROQ_MODELS if provider == "groq" else GEMINI_MODELS
            st.session_state["llm_model"] = st.selectbox("Model", models)
            st.session_state["api_key_override"] = st.text_input(
                f"{provider.upper()} API Key (session only)",
                value=st.session_state.get("api_key_override", ""),
                type="password",
                help="Overrides .env for this session only. Never saved to disk.",
            )

        active_key = get_api_key(
            st.session_state["llm_provider"],
            st.session_state.get("api_key_override"),
        )
        if active_key:
            st.success(f"LLM Ready: {st.session_state['llm_provider'].upper()}")
        else:
            st.warning("Offline Analytical Mode (No API Key)")

        summary = st.session_state.get("network_summary")
        anom: AnomalyDetectionResult | None = st.session_state.get("anomaly_result")
        if summary and anom:
            st.markdown("---")
            st.caption(f"**Dataset:** `{st.session_state.get('dataset_name', 'N/A')}`")
            st.caption(
                f"**Flows:** {summary['total_flows']:,} | **Flagged:** {anom.anomalous_flows} ({anom.anomaly_rate_pct}%)"
            )

    return page


def _show_chart(fig: plt.Figure) -> None:
    """Render a Matplotlib figure cleanly in Streamlit and close it afterwards."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _page_overview(rag: ThreatIntelRAG) -> None:
    st.markdown(
        """
        <div class="soc-banner">
            <h1>🛡️ SOC Overview Dashboard</h1>
            <p>Unified defensive visibility combining Pandas flow analytics, Isolation Forest anomaly detection, and ChromaDB threat intelligence.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = st.session_state.get("network_summary")
    anom: AnomalyDetectionResult | None = st.session_state.get("anomaly_result")
    kb_stats = rag.get_collection_stats()

    if not summary or not anom:
        st.warning("No valid network dataset is currently loaded. Go to **Network Log Analyzer** to upload a CSV or load the sample dataset.")
        return

    st.markdown(
        f'<div class="soc-notice"><strong>Analytical Distinction:</strong> {anom.disclaimer}</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _render_kpi_card("Flows Analyzed", format_number(summary["total_flows"]), f"Dataset: {st.session_state.get('dataset_name')}")
    with c2:
        _render_kpi_card(
            "Flagged Anomalies",
            format_number(anom.anomalous_flows),
            f"{anom.anomaly_rate_pct}% of total flows",
            value_color=THEME["danger"] if anom.anomalous_flows > 0 else THEME["success"],
        )
    with c3:
        _render_kpi_card(
            "Total Volume",
            format_bytes(summary["total_bytes"]),
            f"{format_number(summary['total_packets'])} packets",
        )
    with c4:
        _render_kpi_card(
            "Unique Endpoints",
            f"{summary['unique_source_ips']} / {summary['unique_dest_ips']}",
            "Source IPs / Dest IPs",
        )
    with c5:
        _render_kpi_card(
            "Knowledge Base",
            f"{kb_stats['total_documents']} Docs",
            f"{kb_stats['total_chunks']} indexed chunks",
            value_color=THEME["accent_teal"],
        )

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        _show_chart(plot_traffic_volume_over_time(anom.scored_df))
    with col_right:
        _show_chart(plot_protocol_distribution(anom.scored_df))

    col_a, col_b = st.columns(2)
    with col_a:
        _show_chart(plot_anomaly_score_distribution(anom.scored_df))
    with col_b:
        _show_chart(plot_suspicious_traffic_trends(anom.scored_df))

    st.subheader("Top Flagged Anomalous Flows (Triage Queue)")
    top_anom = anom.scored_df[anom.scored_df["is_anomaly"]].sort_values("anomaly_score", ascending=False).head(10)
    if top_anom.empty:
        st.info("No anomalous flows flagged at the current contamination threshold.")
    else:
        display_cols = [
            "timestamp",
            "source_ip",
            "destination_ip",
            "destination_port",
            "port_service",
            "protocol",
            "packet_count",
            "byte_count",
            "anomaly_score",
            "severity_tier",
            "anomaly_reasons",
        ]
        st.dataframe(top_anom[display_cols], width="stretch", hide_index=True)


def _page_log_analyzer() -> None:
    st.markdown(
        """
        <div class="soc-banner">
            <h1>📊 Network Log Analyzer</h1>
            <p>Upload CSV flow logs, validate schema integrity, clean missing values with Pandas, and inspect traffic statistics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        uploaded = st.file_uploader(
            "Upload Network Traffic CSV",
            type=["csv"],
            help="Supports standard flow columns: timestamp, source_ip, destination_ip, source_port, destination_port, protocol, packet_count, byte_count, duration.",
        )
    with col_u2:
        st.markdown("<br>", unsafe_allow_html=True)
        load_sample_clicked = st.button("🔄 Load Synthetic Sample Dataset", width="stretch")

    if uploaded is not None:
        try:
            with st.spinner("Loading, validating, and analyzing uploaded CSV..."):
                raw_df, meta = load_csv_from_upload(uploaded)
                ok = _run_full_data_pipeline(
                    raw_df,
                    meta["filename"],
                    contamination=st.session_state["contamination"],
                    n_estimators=st.session_state["n_estimators"],
                )
            if ok:
                st.success(f"Loaded and analyzed `{meta['filename']}` ({meta['rows']:,} rows).")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to load uploaded CSV: {exc}")

    if load_sample_clicked:
        with st.spinner("Loading synthetic sample dataset..."):
            sample_df, meta = load_sample_dataset()
            _run_full_data_pipeline(
                sample_df,
                meta["filename"],
                contamination=st.session_state["contamination"],
                n_estimators=st.session_state["n_estimators"],
            )
        st.success(f"Loaded sample dataset `{meta['filename']}`.")

    validation: ValidationResult | None = st.session_state.get("validation_result")
    if validation:
        if validation.errors:
            for err in validation.errors:
                st.error(err)
            return
        if validation.warnings:
            with st.expander("⚠️ Validation Warnings", expanded=False):
                for w in validation.warnings:
                    st.warning(w)

    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    prep: PreprocessingReport | None = st.session_state.get("prep_report")
    summary = st.session_state.get("network_summary")

    if cleaned_df is None or summary is None:
        st.info("Upload a CSV dataset or load the synthetic sample dataset to begin.")
        return

    if prep:
        with st.expander("🧹 Pandas Data Cleaning & Feature Engineering Summary", expanded=True):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Original Rows", f"{prep.original_rows:,}")
            m2.metric("Cleaned Rows", f"{prep.cleaned_rows:,}")
            m3.metric("Duplicates Removed", f"{prep.duplicates_removed:,}")
            m4.metric("Missing Cells Handled", f"{prep.missing_values_handled:,}")
            if prep.notes:
                for note in prep.notes:
                    st.caption(f"• {note}")
            st.caption("Engineered features: `" + "`, `".join(prep.engineered_features) + "`")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Dataset Preview & Stats", "Top IPs & Ports", "Sensitive Ports & Fan-Out", "Visualizations"]
    )
    with tab1:
        st.subheader("Cleaned Network Flow Preview (First 100 Rows)")
        st.dataframe(cleaned_df.head(100), width="stretch", hide_index=True)
        st.subheader("Statistical Summary (Numeric Features)")
        st.dataframe(
            cleaned_df[["source_port", "destination_port", "packet_count", "byte_count", "duration", "bytes_per_packet", "packets_per_second"]].describe().round(2),
            width="stretch",
        )
    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Top Source IPs")
            st.dataframe(pd.DataFrame(summary["top_source_ips"]), width="stretch", hide_index=True)
        with c2:
            st.subheader("Top Destination IPs")
            st.dataframe(pd.DataFrame(summary["top_destination_ips"]), width="stretch", hide_index=True)
        st.subheader("Top Destination Ports")
        st.dataframe(pd.DataFrame(summary["top_destination_ports"]), width="stretch", hide_index=True)
    with tab3:
        st.subheader("Sensitive or Non-Standard Port Observations")
        sens = summary.get("sensitive_ports_summary", [])
        if sens:
            st.dataframe(pd.DataFrame(sens), width="stretch", hide_index=True)
        else:
            st.info("No sensitive or non-standard ports detected.")

        st.subheader("Multi-Port Fan-Out Sources (>= 6 Distinct Destination Ports)")
        fanout = summary.get("multi_port_sources", [])
        if fanout:
            st.dataframe(pd.DataFrame(fanout), width="stretch", hide_index=True)
        else:
            st.info("No high multi-port fan-out sources observed.")
    with tab4:
        _show_chart(plot_top_ips_distribution(cleaned_df))
        _show_chart(plot_bytes_vs_packets_scatter(st.session_state["anomaly_result"].scored_df))


def _page_anomaly_detection() -> None:
    st.markdown(
        """
        <div class="soc-banner">
            <h1>🧠 ML Anomaly Detection (Isolation Forest)</h1>
            <p>Unsupervised statistical outlier detection using Scikit-learn StandardScaler + Isolation Forest with optional train/test evaluation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    if cleaned_df is None:
        st.warning("Load a dataset in **Network Log Analyzer** first.")
        return

    with st.form("isolation_forest_params"):
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            contamination = st.slider(
                "Contamination (Expected Outlier Ratio)",
                min_value=0.02,
                max_value=0.25,
                value=float(st.session_state.get("contamination", DEFAULT_CONTAMINATION)),
                step=0.01,
            )
        with c2:
            n_estimators = st.slider(
                "Number of Isolation Trees",
                min_value=50,
                max_value=300,
                value=int(st.session_state.get("n_estimators", DEFAULT_N_ESTIMATORS)),
                step=25,
            )
        with c3:
            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("⚡ Run Anomaly Detection", width="stretch")

    if submitted:
        with st.spinner("Running Isolation Forest anomaly detection..."):
            st.session_state["contamination"] = contamination
            st.session_state["n_estimators"] = n_estimators
            st.session_state["anomaly_result"] = detect_anomalies(
                cleaned_df,
                contamination=contamination,
                n_estimators=n_estimators,
            )
        st.success("Isolation Forest scoring complete.")

    anom: AnomalyDetectionResult = st.session_state["anomaly_result"]
    st.markdown(
        f'<div class="soc-notice"><strong>Model Assessment Notice:</strong> {anom.disclaimer}</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card("Total Flows", format_number(anom.total_flows))
    with k2:
        _render_kpi_card("Flagged Outliers", format_number(anom.anomalous_flows), f"{anom.anomaly_rate_pct}% rate", value_color=THEME["danger"])
    with k3:
        _render_kpi_card("High Triage Tier", format_number(anom.severity_breakdown.get("High", 0)), "Top quantile outliers", value_color=THEME["warning"])
    with k4:
        _render_kpi_card("Features Used", str(len(anom.feature_columns)), f"{anom.n_estimators} trees")

    if anom.evaluation_metrics:
        ev = anom.evaluation_metrics
        with st.expander("📈 Train/Test Split Evaluation Metrics (Simulated Labels Present)", expanded=True):
            st.caption(ev["note"])
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Accuracy", f"{ev['accuracy']:.2%}")
            e2.metric("Precision", f"{ev['precision']:.2%}")
            e3.metric("Recall", f"{ev['recall']:.2%}")
            e4.metric("F1 Score", f"{ev['f1_score']:.2%}")
            st.caption(f"Train samples: {ev['train_samples']} | Held-out test samples: {ev['test_samples']} | Confusion Matrix: {ev['confusion_matrix']}")

    ch1, ch2 = st.columns(2)
    with ch1:
        _show_chart(plot_anomaly_score_distribution(anom.scored_df))
    with ch2:
        _show_chart(plot_bytes_vs_packets_scatter(anom.scored_df))

    st.subheader("Inspect Flagged Anomalous Flows")
    flagged_df = anom.scored_df[anom.scored_df["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    f1, f2 = st.columns(2)
    with f1:
        tier_filter = st.multiselect(
            "Filter by Triage Tier",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
    with f2:
        proto_options = sorted(flagged_df["protocol"].unique().tolist()) if not flagged_df.empty else []
        proto_filter = st.multiselect("Filter by Protocol", options=proto_options, default=proto_options)

    filtered = flagged_df[
        flagged_df["severity_tier"].isin(tier_filter) & flagged_df["protocol"].isin(proto_filter)
    ] if not flagged_df.empty else flagged_df

    cols = [
        "timestamp",
        "source_ip",
        "destination_ip",
        "source_port",
        "destination_port",
        "port_service",
        "protocol",
        "packet_count",
        "byte_count",
        "duration",
        "anomaly_score",
        "severity_tier",
        "anomaly_reasons",
    ]
    st.dataframe(filtered[cols], width="stretch", hide_index=True)


def _page_knowledge_base(rag: ThreatIntelRAG) -> None:
    st.markdown(
        """
        <div class="soc-banner">
            <h1>📚 Threat Intelligence Knowledge Base (RAG)</h1>
            <p>Upload cybersecurity PDFs or documentation, chunk and embed with Hugging Face sentence-transformers, and query ChromaDB with page citations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_up, col_act = st.columns([2, 1])
    with col_up:
        docs = st.file_uploader(
            "Upload Cybersecurity Reference Documents (PDF, TXT, MD)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if docs and st.button("📥 Ingest Uploaded Document(s)"):
            for doc in docs:
                raw_bytes = doc.getvalue()
                ok, msg = validate_uploaded_document(doc.name, len(raw_bytes))
                if not ok:
                    st.error(f"{doc.name}: {msg}")
                    continue
                with st.spinner(f"Extracting, chunking, and embedding {doc.name}..."):
                    res = rag.ingest_uploaded_bytes(doc.name, raw_bytes)
                if res.status == "success":
                    st.success(f"{res.filename}: {res.message}")
                else:
                    st.warning(f"{res.filename}: {res.message}")

    with col_act:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Re-index `data/knowledge_base/`", width="stretch"):
            with st.spinner("Indexing knowledge base directory..."):
                results = rag.ingest_directory(KNOWLEDGE_BASE_DIR)
            st.success(f"Processed {len(results)} document(s).")
        if st.button("🗑️ Clear Vector Store", width="stretch"):
            rag.clear_knowledge_base()
            st.info("ChromaDB collection cleared.")

    indexed = rag.list_indexed_documents()
    stats = rag.get_collection_stats()
    st.subheader(f"Indexed Documents ({stats['total_documents']} docs / {stats['total_chunks']} chunks)")
    if indexed:
        st.dataframe(pd.DataFrame(indexed), width="stretch", hide_index=True)
    else:
        st.info("Vector store is empty. Upload a PDF or click Re-index `data/knowledge_base/`.")

    st.divider()
    st.subheader("Semantic Retrieval & Citation Explorer")
    query = st.text_input(
        "Search threat intelligence knowledge base:",
        placeholder="e.g., What does port scanning or DNS tunneling look like in flow logs?",
    )
    top_k = st.slider("Passages to retrieve (Top-K)", min_value=1, max_value=8, value=4)
    if st.button("🔍 Retrieve Passages & Answer") and query.strip():
        with st.spinner("Querying ChromaDB..."):
            passages = rag.retrieve(query, top_k=top_k)
        if not passages:
            st.warning("No matching passages found. Ensure documents are indexed above.")
        else:
            for idx, p in enumerate(passages, start=1):
                with st.expander(
                    f"[{idx}] {p.source} — Page {p.page} (Similarity: {p.similarity_score:.2f})",
                    expanded=(idx == 1),
                ):
                    st.write(p.content)

            with st.spinner("Synthesizing grounded answer..."):
                res = answer_security_question(
                    question=query,
                    network_summary=st.session_state.get("network_summary"),
                    anomaly_result=st.session_state.get("anomaly_result"),
                    passages=passages,
                    provider=st.session_state["llm_provider"],
                    model_name=st.session_state["llm_model"],
                    api_key_override=st.session_state.get("api_key_override"),
                )
            st.markdown("### AI-Synthesized Answer (with Sources)")
            st.markdown(res["answer"])


def _page_chatbot(rag: ThreatIntelRAG) -> None:
    st.markdown(
        """
        <div class="soc-banner">
            <h1>💬 AI Cybersecurity Assistant</h1>
            <p>Conversational SOC analyst combining network telemetry, Isolation Forest anomalies, and RAG-retrieved threat intelligence.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_prompts = [
        "What unusual traffic patterns were identified?",
        "Explain the most significant anomalies.",
        "What does this network traffic pattern indicate?",
        "Explain the possible significance of unusual port activity.",
        "What defensive investigation steps should a security analyst consider?",
        "Find relevant threat intelligence from uploaded documents.",
        "Generate a security incident summary.",
    ]

    st.caption("Quick Analyst Prompts:")
    cols = st.columns(4)
    clicked_prompt: str | None = None
    for idx, prompt_text in enumerate(sample_prompts):
        if cols[idx % 4].button(prompt_text, key=f"quick_q_{idx}", width="stretch"):
            clicked_prompt = prompt_text

    if st.button("🧹 Clear Conversation"):
        st.session_state["chat_history"] = []
        st.rerun()

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander("📚 Sources & Citations", expanded=False):
                    for c in msg["citations"]:
                        st.caption(f"• {c['source']} (Page {c['page']}, Similarity {c['similarity']:.2f})")

    user_input = st.chat_input("Ask a cybersecurity question about the analyzed traffic or knowledge base...")
    active_question = clicked_prompt or user_input

    if active_question:
        st.session_state["chat_history"].append({"role": "user", "content": active_question})
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving threat intel & analyzing telemetry..."):
                passages = rag.retrieve(active_question, top_k=4)
                res = answer_security_question(
                    question=active_question,
                    network_summary=st.session_state.get("network_summary"),
                    anomaly_result=st.session_state.get("anomaly_result"),
                    passages=passages,
                    provider=st.session_state["llm_provider"],
                    model_name=st.session_state["llm_model"],
                    api_key_override=st.session_state.get("api_key_override"),
                    chat_history=st.session_state["chat_history"][:-1],
                )
            st.markdown(res["answer"])
            if res.get("citations"):
                with st.expander("📚 Sources & Citations", expanded=False):
                    for c in res["citations"]:
                        st.caption(f"• {c['source']} (Page {c['page']}, Similarity {c['similarity']:.2f})")

        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": res["answer"],
                "citations": res.get("citations", []),
            }
        )


def _page_incident_reports(rag: ThreatIntelRAG) -> None:
    st.markdown(
        """
        <div class="soc-banner">
            <h1>📄 AI Investigation Workflow & Incident Reports</h1>
            <p>Execute the 6-stage LangGraph pipeline with Pydantic structured outputs and export SOC reports as PDF or CSV.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    raw_df = st.session_state.get("raw_df")
    if raw_df is None:
        st.warning("Load a dataset in **Network Log Analyzer** first.")
        return

    if st.button("🚀 Run 6-Stage LangGraph Investigation & Generate Report", type="primary"):
        with st.spinner("Executing 6-stage LangGraph investigation workflow..."):
            wf_state = run_investigation_workflow(
                raw_df=raw_df,
                dataset_name=st.session_state.get("dataset_name", "network_logs.csv"),
                contamination=float(st.session_state.get("contamination", DEFAULT_CONTAMINATION)),
                provider=st.session_state["llm_provider"],
                model_name=st.session_state["llm_model"],
                api_key_override=st.session_state.get("api_key_override"),
                rag_engine=rag,
            )
        st.session_state["workflow_state"] = wf_state
        if wf_state.get("error"):
            st.error(f"Workflow halted: {wf_state['error']}")
        else:
            st.success(f"Generated Incident Report `{wf_state['incident_report'].incident_id}`.")

    wf_state = st.session_state.get("workflow_state")
    if not wf_state or wf_state.get("error"):
        st.info("Click **Run 6-Stage LangGraph Investigation & Generate Report** to generate a structured incident report.")
        return

    with st.expander("🔄 LangGraph Investigation Stage Execution Log", expanded=True):
        st.dataframe(pd.DataFrame(wf_state.get("stage_logs", [])), width="stretch", hide_index=True)

    report: IncidentReportData = wf_state["incident_report"]

    tier_class = {
        "High": "badge-high",
        "Critical": "badge-high",
        "Medium": "badge-medium",
        "Low": "badge-low",
    }.get(report.potential_risk_classification, "badge-medium")

    st.markdown(
        f"""
        ### Incident Report: `{report.incident_id}`
        **Timestamp:** {report.analysis_timestamp} &nbsp;|&nbsp;
        **Dataset:** `{report.dataset_name}` &nbsp;|&nbsp;
        **Engine:** {report.llm_provider_used} &nbsp;|&nbsp;
        **Preliminary Risk:** <span class="{tier_class}">{report.potential_risk_classification}</span>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1. Executive Summary")
    st.write(report.ai_narrative_summary)

    st.subheader("2. Statistical Observations")
    for obs in report.statistical_observations:
        st.markdown(f"- {obs}")

    st.subheader("3. Supporting Evidence (Top Flagged Flows)")
    if report.supporting_evidence:
        st.dataframe(pd.DataFrame(report.supporting_evidence), width="stretch", hide_index=True)
    else:
        st.info("No anomalous flows flagged.")

    st.subheader("4. Observed Evidence vs. Model Assessment")
    st.info(report.evidence_vs_assessment)

    st.subheader("5. Retrieved Threat Intelligence Documentation")
    if report.retrieved_documentation:
        for doc in report.retrieved_documentation:
            st.markdown(
                f"- **{doc['source']}** (Page {doc['page']}, Similarity {doc['similarity_score']}): {doc['excerpt']}..."
            )
    else:
        st.caption("No knowledge-base passages retrieved.")

    st.subheader("6. Recommended Defensive Investigation Steps")
    for step in report.recommended_defensive_steps:
        st.markdown(f"- {step}")

    st.divider()
    pdf_bytes, pdf_path = export_report_to_pdf(report, save_to_disk=True)
    csv_bytes, csv_path = export_report_to_csv(report, save_to_disk=True)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ Download Incident Report (PDF)",
            data=pdf_bytes,
            file_name=f"{report.incident_id}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with d2:
        st.download_button(
            "⬇️ Download Evidence Table (CSV)",
            data=csv_bytes,
            file_name=f"{report.incident_id}.csv",
            mime="text/csv",
            width="stretch",
        )
    if pdf_path and csv_path:
        st.caption(f"Reports archived locally at `{pdf_path}` and `{csv_path}`.")


def _page_about() -> None:
    st.markdown(
        """
        <div class="soc-banner">
            <h1>ℹ️ About CyberSentinel AI</h1>
            <p>Educational & Defensive AI-Powered Cyber Threat Intelligence & Log Analysis Assistant</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### Project Purpose & Ethical Posture
        **CyberSentinel AI** is a defensive cybersecurity research and educational analytics platform designed to help students and junior SOC analysts:
        1. Clean and profile network traffic flow logs using **Pandas** and **NumPy**.
        2. Detect statistical traffic anomalies with **Scikit-learn Isolation Forest** while clearly separating outlier scores from confirmed threats.
        3. Ingest cybersecurity PDFs into **ChromaDB** using **Hugging Face `sentence-transformers/all-MiniLM-L6-v2`** embeddings for grounded **RAG** question answering with source and page citations.
        4. Orchestrate a 6-stage **LangGraph** investigation workflow producing **Pydantic**-validated incident reports exportable as **PDF** and **CSV**.

        > **Defensive Use Only:** This tool performs no active scanning, exploitation, or automated actions against external systems. All built-in datasets use fictional RFC 5737/RFC 1918 addresses.

        ### Architecture Overview
        - **Data & ML Layer:** `data_loader.py` → `data_preprocessing.py` → `network_analyzer.py` → `anomaly_detector.py`
        - **Visualization Layer:** `visualizations.py` (Matplotlib + Seaborn dark navy SOC charts)
        - **GenAI & RAG Layer:** `rag_pipeline.py` (PyPDF + RecursiveCharacterTextSplitter + ChromaDB) → `llm_assistant.py` (Groq / Gemini + offline deterministic fallback)
        - **Orchestration & Reporting:** `investigation_workflow.py` (6-stage LangGraph) → `report_generator.py` (Pydantic + FPDF2 / CSV)
        """
    )


def main() -> None:
    _init_session_state()
    rag = get_rag_engine()
    page = _render_sidebar()

    if page == "Overview Dashboard":
        _page_overview(rag)
    elif page == "Network Log Analyzer":
        _page_log_analyzer()
    elif page == "Anomaly Detection":
        _page_anomaly_detection()
    elif page == "Threat Intelligence Knowledge Base":
        _page_knowledge_base(rag)
    elif page == "AI Cybersecurity Chatbot":
        _page_chatbot(rag)
    elif page == "Incident Reports":
        _page_incident_reports(rag)
    elif page == "About Project":
        _page_about()


if __name__ == "__main__":
    main()
