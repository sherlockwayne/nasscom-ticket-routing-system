import re

CATEGORIES = [
    "Infrastructure",
    "Application",
    "Security",
    "Database",
    "Network",
    "Access Management",
]

_DB_RE = re.compile(
    r"\b(sql|database|db|postgres|mysql|mongodb|oracle|timeout|connection pool|pool exhaustion|jdbc|odbc)\b",
    re.I,
)
_NET_RE = re.compile(
    r"\b(network|vpn|dns|latency|packet|firewall|router|switch|wifi|wi-fi|bandwidth|ssl|tls cert)\b",
    re.I,
)
_SEC_RE = re.compile(
    r"\b(security|breach|phish|malware|ransomware|vulnerability|cve|penetration|unauthorized access|intrusion)\b",
    re.I,
)
_INFRA_RE = re.compile(
    r"\b(server|vm|kubernetes|k8s|docker|host|disk|cpu|memory|storage|backup|outage|maintenance|patch|os update)\b",
    re.I,
)
_ACCESS_RE = re.compile(
    r"\b(access|permission|ldap|sso|oauth|password|reset|mfa|2fa|role|entitlement|account locked|login)\b",
    re.I,
)


def _text(queue: str, subject: str, body: str, tags: str) -> str:
    return f"{queue} {subject} {body} {tags}".lower()


def map_queue_to_category_hint(queue: str, subject: str, body: str, tags: str = "") -> str:
    """Deterministic routing hint for stabilizing LLM classification."""
    t = _text(queue or "", subject or "", body or "", tags or "")
    q = (queue or "").lower()

    if _SEC_RE.search(t):
        return "Security"
    if _DB_RE.search(t):
        return "Database"
    if _NET_RE.search(t):
        return "Network"
    if _INFRA_RE.search(t) or "service outage" in q or "infrastructure" in q:
        return "Infrastructure"
    if _ACCESS_RE.search(t) or "billing and payments" in q or "human resources" in q:
        return "Access Management"
    if "it support" in q:
        return "Infrastructure"
    if "technical support" in q or "product support" in q:
        return "Application"
    return "Application"
