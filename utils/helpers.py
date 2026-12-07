"""General helper functions for formatting, timestamps, and port metadata."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

WELL_KNOWN_PORTS: dict[int, tuple[str, str]] = {
    20: ("FTP-Data", "File Transfer Data (unencrypted)"),
    21: ("FTP", "File Transfer Control (unencrypted)"),
    22: ("SSH", "Secure Shell remote administration"),
    23: ("Telnet", "Legacy unencrypted remote shell (high risk if exposed)"),
    25: ("SMTP", "Mail transfer"),
    53: ("DNS", "Domain Name System"),
    67: ("DHCP", "Dynamic Host Configuration"),
    80: ("HTTP", "Unencrypted Web traffic"),
    110: ("POP3", "Mail retrieval"),
    123: ("NTP", "Network Time Protocol"),
    135: ("MSRPC", "Microsoft RPC"),
    137: ("NetBIOS-NS", "NetBIOS Name Service"),
    139: ("NetBIOS-SSN", "NetBIOS Session Service"),
    143: ("IMAP", "Mail access"),
    161: ("SNMP", "Network management"),
    389: ("LDAP", "Directory service"),
    443: ("HTTPS", "Encrypted Web traffic (TLS)"),
    445: ("SMB", "Server Message Block file sharing (sensitive lateral-movement target)"),
    514: ("Syslog", "System logging"),
    1433: ("MSSQL", "Microsoft SQL Server"),
    3306: ("MySQL", "MySQL database"),
    3389: ("RDP", "Remote Desktop Protocol (frequent brute-force target)"),
    4444: ("Unusual/4444", "Non-standard port often associated with reverse shells in lab/threat studies"),
    5432: ("PostgreSQL", "PostgreSQL database"),
    5900: ("VNC", "Remote desktop"),
    6379: ("Redis", "In-memory data store"),
    6667: ("IRC", "Internet Relay Chat (historically seen in C2 studies)"),
    8080: ("HTTP-Alt", "Alternate HTTP / Proxy"),
    8443: ("HTTPS-Alt", "Alternate HTTPS"),
    9200: ("Elasticsearch", "Search/analytics API"),
    31337: ("Unusual/31337", "High non-standard port often flagged in anomaly research"),
}


def format_bytes(num_bytes: float | int) -> str:
    """Convert byte counts to a readable string."""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0:
            return f"{value:,.2f} {unit}" if unit != "B" else f"{int(value):,} B"
        value /= 1024.0
    return f"{value:,.2f} PB"


def format_number(value: int | float) -> str:
    """Format an integer or float with thousands separators."""
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.2f}"


def generate_incident_id() -> str:
    """Generate a unique incident identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"INC-{stamp}-{suffix}"


def get_utc_timestamp() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers without raising ZeroDivisionError."""
    if denominator == 0:
        return default
    return float(numerator) / float(denominator)


def sanitize_filename(name: str) -> str:
    """Sanitize a string for safe filesystem usage."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("_") or "file"


def classify_port(port: int) -> dict[str, str]:
    """Return service name and defensive context for a TCP/UDP port."""
    try:
        port_int = int(port)
    except (TypeError, ValueError):
        return {"service": "Unknown", "note": "Invalid or missing port value"}

    if port_int in WELL_KNOWN_PORTS:
        service, note = WELL_KNOWN_PORTS[port_int]
        return {"service": service, "note": note}
    if 0 <= port_int <= 1023:
        return {"service": f"System-{port_int}", "note": "Well-known system port range"}
    if 1024 <= port_int <= 49151:
        return {"service": f"Registered-{port_int}", "note": "Registered application port"}
    if 49152 <= port_int <= 65535:
        return {"service": f"Ephemeral-{port_int}", "note": "Dynamic/ephemeral port range"}
    return {"service": "Out-of-Range", "note": "Port outside valid 0-65535 range"}
