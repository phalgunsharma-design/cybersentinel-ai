"""Application settings, paths, model defaults, and theme constants."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")

# Directory paths
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
SAMPLE_LOGS_PATH = DATA_DIR / "sample_network_logs.csv"
SAMPLE_KB_PDF_PATH = KNOWLEDGE_BASE_DIR / "cybersecurity_threat_intelligence_guide.pdf"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure key directories exist
for _directory in (DATA_DIR, KNOWLEDGE_BASE_DIR, VECTORSTORE_DIR, REPORTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# LLM & Embedding configuration
DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-pro",
]
DEFAULT_GROQ_MODEL = os.getenv("LLM_MODEL", GROQ_MODELS[0]) if DEFAULT_LLM_PROVIDER == "groq" else GROQ_MODELS[0]
DEFAULT_GEMINI_MODEL = os.getenv("LLM_MODEL", GEMINI_MODELS[0]) if DEFAULT_LLM_PROVIDER == "gemini" else GEMINI_MODELS[0]

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
CHROMA_COLLECTION_NAME = "cyber_threat_intelligence"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
RETRIEVAL_TOP_K = 4

# Anomaly Detection defaults
DEFAULT_CONTAMINATION = 0.08
DEFAULT_N_ESTIMATORS = 150
RANDOM_STATE = 42

# Canonical network log columns and accepted aliases
CANONICAL_COLUMNS = [
    "timestamp",
    "source_ip",
    "destination_ip",
    "source_port",
    "destination_port",
    "protocol",
    "packet_count",
    "byte_count",
    "duration",
]

COLUMN_ALIASES = {
    "timestamp": ["timestamp", "time", "datetime", "start_time", "flow_start", "ts"],
    "source_ip": ["source_ip", "src_ip", "srcip", "src_addr", "source_address", "sip"],
    "destination_ip": [
        "destination_ip",
        "dst_ip",
        "dest_ip",
        "dstip",
        "dst_addr",
        "destination_address",
        "dip",
    ],
    "source_port": ["source_port", "src_port", "sport", "srcport"],
    "destination_port": ["destination_port", "dst_port", "dest_port", "dport", "dstport"],
    "protocol": ["protocol", "proto", "ip_protocol", "l4_proto"],
    "packet_count": ["packet_count", "packets", "pkt_count", "tot_pkts", "pkts", "total_packets"],
    "byte_count": ["byte_count", "bytes", "tot_bytes", "total_bytes", "octets"],
    "duration": ["duration", "dur", "flow_duration", "duration_sec", "elapsed"],
    "label": ["label", "class", "attack_cat", "threat_label", "ground_truth"],
}

CORE_REQUIRED_COLUMNS = [
    "source_ip",
    "destination_ip",
    "destination_port",
    "protocol",
    "packet_count",
    "byte_count",
    "duration",
]

# Dark Navy Cybersecurity Theme Palette
THEME = {
    "bg_primary": "#070D19",
    "bg_secondary": "#0E172A",
    "bg_card": "#132038",
    "border": "#1E3252",
    "accent_cyan": "#00D4FF",
    "accent_blue": "#3B82F6",
    "accent_teal": "#14B8A6",
    "warning": "#F59E0B",
    "danger": "#FF4D6D",
    "success": "#10B981",
    "text_primary": "#E2E8F0",
    "text_secondary": "#94A3B8",
}


def get_api_key(provider: str, override_key: str | None = None) -> str | None:
    """Resolve an API key from an explicit override or environment variable."""
    if override_key and override_key.strip():
        return override_key.strip()
    provider_norm = provider.strip().lower()
    if provider_norm == "groq":
        key = os.getenv("GROQ_API_KEY", "").strip()
        return key if key and key != "your_groq_api_key" else None
    if provider_norm == "gemini":
        key = os.getenv("GOOGLE_API_KEY", "").strip()
        return key if key and key != "your_gemini_api_key" else None
    return None
