"""Bounded failure policy and allowlisted local telemetry for review operations."""
import json
import os
import re
from enum import StrEnum

from .config import CURRENT, PRIOR, inside
from .memory import timestamp
from .planning import BLOCKERS, DATA, GUIDANCE, HISTORY, METRICS, QUESTIONS


class Outcome(StrEnum):
    SUCCESS = "success"
    EMPTY = "empty"
    UNKNOWN = "unknown"
    TRANSIENT = "transient"
    PERMANENT = "permanent"


class DemoFault(StrEnum):
    DATA_ONCE = "data_timeout_once"
    PINECONE = "pinecone_timeout"
    EMPTY = "empty_guidance"
    JSON = "invalid_writer_json"
    CITATION = "invalid_citation"


def classify(code):
    if code in {"ok", "grounded", "answered", "saved", "preview", "validated", "selected",
                "approved", "pending", "rejected", "canceled", "pass", "finish", "partial"}:
        return Outcome.SUCCESS
    if code in {"no_matches", "ungrounded", "missing_support", "empty"}:
        return Outcome.EMPTY
    if code in {"unknown", "missing_history", "clarification"}:
        return Outcome.UNKNOWN
    if code in {"transient", "transient_failure", "call_timeout", "rate_limited"}:
        return Outcome.TRANSIENT
    return Outcome.PERMANENT


def transient(exc):
    """Inspect status and typed causes only. Never interpret exception text."""
    from httpx import TransportError
    from httpx2 import TransportError as GoogleTransportError
    from pinecone.errors.exceptions import PineconeConnectionError
    from .live import _error
    for _ in range(4):
        status = (getattr(exc, "status_code", None) or getattr(exc, "code", None)
                  or getattr(getattr(exc, "response", None), "status_code", None))
        if status == 429:
            return _error(exc, gemini=type(exc).__module__.startswith("google.")) != "insufficient_quota"
        if isinstance(status, int):
            return status in (408, 500, 502, 503, 504)
        if isinstance(exc, (TimeoutError, ConnectionError, TransportError,
                            GoogleTransportError, PineconeConnectionError)):
            return True
        exc = exc.__cause__
        if exc is None:
            return False
    return False


def partial(state):
    """Only numeric observations from successful, validated reads. No model prose."""
    if state["errors"] and state["errors"][-1] in {
        "insufficient_evidence", "inconsistent_evidence", "save_blocked", "invalid_approval"
    }:
        return ""
    facts = state["facts"]
    lines = []
    for key, field, label in ((DATA, "candidates", "candidate rows"),
                              (BLOCKERS, "flagged", "flagged candidates"),
                              (HISTORY, "missing_prior", "studies missing prior data")):
        if key in facts and type(facts[key].get(field)) is int:
            lines.append(f"{facts[key][field]} {label}")
    if METRICS in facts:
        m = facts[METRICS]
        if type(m["verified"]) is int and type(m["target"]) is int:
            lines.append(f"{m['verified']}/{m['target']} verified handovers")
    return "Partial observations · " + " · ".join(lines) if lines else ""


def references(state):
    refs = []
    for key, result in state["results"].items():
        if key.startswith(GUIDANCE + ":"):
            refs.extend(e["chunk_id"] for e in result["evidence"]
                        if re.fullmatch(r"DEMO-[A-Z]{3}-[0-9]{2}-S[123]", e["chunk_id"]))
        elif key in (DATA, BLOCKERS):
            rows = result["rows" if key == DATA else "findings"]
            refs.extend(r["candidate_id"] for r in rows
                        if re.fullmatch(r"CAND-[0-9]{3}", r["candidate_id"]))
        elif key in (METRICS, HISTORY):
            rows = result["studies" if key == METRICS else "changes"]
            refs.extend(r["study_id"] for r in rows
                        if re.fullmatch(r"STU-[0-9]{3}", r["study_id"]))
    return sorted(set(refs))


def audit(root, state):
    """Project internal events. Never serialize prompts, arbitrary args, exceptions or responses."""
    scope = state["scope"]
    allowed = {DATA, BLOCKERS, METRICS, HISTORY} | {GUIDANCE + ":" + t for t in QUESTIONS}
    events = []
    for event in state["trace"]:
        item = {k: event[k] for k in ("node", "status", "elapsed_ms", "at", "outcome") if k in event}
        call = event.get("call", "")
        if call in allowed:
            item["tool"] = call.split(":")[0]
            if ":" in call:
                item["topic"] = call.split(":")[1]
        events.append(item)
    entry = dict(run_id=state["review_id"], at=timestamp(), mode=state["mode"],
                 scope=scope if re.fullmatch(r"STU-[0-9]{3}|portfolio", scope) else None,
                 as_of=state["as_of"] if state["as_of"] in {CURRENT, PRIOR} else None,
                 events=events, retry_count=sum(state["retries"].values()),
                 evidence_refs=references(state), latency_ms=round(state["active_ms"], 2),
                 terminal_state=state["status"], approval=state["approval_status"],
                 mock_fault=state.get("mock_fault"), outcome=state["outcome"])
    path = inside(root, "activity.jsonl")
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf8") as stream:
        stream.write(json.dumps(entry, separators=(",", ":")) + "\n")


def evidence_code(exc):
    allowed = {"unknown", "no_matches", "unavailable", "invalid_date", "invalid_scope",
               "invalid_observation", "ungrounded", "invalid_source", "invalid_citation",
               "scope_mismatch", "incomplete_source", "missing_metrics", "missing_history",
               "inconsistent_evidence", "missing_support", "unsupported_header", "missing_findings",
               "unsupported_citation", "unsupported_finding", "invalid_priority", "unsupported_summary", "transient"}
    return str(exc) if str(exc) in allowed else "invalid_observation"


def limitation(state):
    code = state["errors"][-1] if state["errors"] else ""
    if code in {"source_unavailable", "unavailable"}:
        if not state["key"].startswith(GUIDANCE + ":"):
            return "Required source unavailable. Check the local files and schema."
    if code in {"planner_limit", "tool_limit", "active_time_limit", "no_progress"}:
        return "The review reached its execution limit. Try a narrower request."
    if code in {"transient", "call_timeout"}:
        return "The operation did not recover within the retry budget."
    if code in {"invalid_citation", "unsupported_citation", "unsupported_finding", "unsupported_summary",
                "malformed_draft", "inconsistent_evidence", "insufficient_evidence"}:
        return "The draft or its supporting evidence could not be verified."
    if code == "unknown":
        return "The requested snapshot or comparison is unknown."
    return ""


def safe_request(request):
    if not isinstance(request, str) or len(request) > 600:
        return ""
    # Reject recognizable credential-bearing input before LangGraph checkpoints it.
    if re.search(r"(?i)\b(?:authorization\s*:|bearer\s+|(?:[a-z_]+_)?api[_ -]?key\b|"
                 r"password\s*[:=]|sk-[a-z0-9_-]{12,}|AIza[a-z0-9_-]{15,}|pcsk_[a-z0-9_-]+)", request):
        return "credentials"
    return request
