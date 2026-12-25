"""Validate tool observations and render factual responses without a generative writer."""
from dataclasses import asdict
from functools import lru_cache

from . import tools
from .guidance import Guidance, MANIFEST, NAMESPACE, rank
from .manifest import released_records
from .planning import BLOCKERS, DATA, GUIDANCE, HISTORY, METRICS, QUESTIONS, planner_view

EXPECTED = {DATA: tools.StudyData, METRICS: tools.Metrics, BLOCKERS: tools.Blockers,
            HISTORY: tools.History, GUIDANCE: Guidance}


class EvidenceError(Exception):
    pass


@lru_cache(maxsize=1)
def _corpus():
    return {r["id"]: r["metadata"] for r in released_records()}


def inspect_result(state, result):
    """Return only validated observations. Planner summaries contain no raw passages."""
    name = state["action"]["name"]
    if isinstance(result, tools.Failure):
        raise EvidenceError(result.status)
    if not isinstance(result, EXPECTED[name]):
        raise EvidenceError("invalid_observation")
    if name == GUIDANCE:
        if result.status == "unavailable" and result.reason == "transient_failure" and not result.retries:
            raise EvidenceError("transient")
        if result.status != "grounded" or not result.evidence:
            raise EvidenceError("ungrounded" if result.status == "ungrounded" else "unavailable")
        if result.mode != state["mode"] or result.manifest_sha256 != MANIFEST or result.namespace != NAMESPACE:
            raise EvidenceError("invalid_source")
        relevant = rank(QUESTIONS[state["action"]["args"]["topic"]], _corpus())
        for e in result.evidence:
            row = _corpus().get(e.chunk_id)
            if (not row or e.chunk_id not in relevant
                    or any(getattr(e, k) != row[k] for k in ("citation", "title", "section_title",
                                                              "source_file", "release_date", "version"))
                    or not e.snippet.strip() or e.snippet != row["text"].split("FICTIONAL TRAINING DATA.")[-1].strip()):
                raise EvidenceError("invalid_citation")
        return asdict(result), {"verified_sections": len(result.evidence)}
    if (result.scope, result.as_of) != (state["scope"], state["as_of"]):
        raise EvidenceError("scope_mismatch")
    if result.status != "ok" and not (result.status == "partial" and state["intent"] == "answer"):
        raise EvidenceError("incomplete_source")
    payload = asdict(result)
    if name == METRICS:
        if not result.studies or result.target <= 0 or not result.candidate_count:
            raise EvidenceError("missing_metrics")
        facts = {"verified": result.verified_complete, "target": result.target,
                 "at_risk": any(r.risk != "On Track" for r in result.studies)}
    elif name == HISTORY:
        if not result.changes:
            raise EvidenceError("missing_history")
        facts = {"studies": len(result.changes), "missing_prior": sum(
            item.change is None for item in result.changes)}
    else:
        field = "rows" if name == DATA else "findings"
        rows = payload[field]
        if state["candidate"]:
            rows = [r for r in rows if r["candidate_id"] == state["candidate"]]
            payload[field] = rows
        if not rows:
            raise EvidenceError("no_matches")
        if any(r["snapshot_date"] != state["as_of"] or
               (state["scope"] != "portfolio" and r["study_id"] != state["scope"]) for r in rows):
            raise EvidenceError("scope_mismatch")
        facts = {"candidates": len(rows)}
        if name == BLOCKERS:
            facts["flagged"] = sum(bool(r["issues"]) for r in rows)
    return payload, facts


def coverage(state):
    results = state["results"]
    if not results or planner_view(state)["remaining"]:
        return False
    if state["guidance"] and not any(k.startswith(GUIDANCE + ":") for k in results):
        return False
    if state["intent"] != "report":
        return True
    if not {DATA, METRICS, BLOCKERS, HISTORY}.issubset(results):
        return False
    rows = {(r["study_id"], r["candidate_id"]) for r in results[DATA]["rows"]}
    findings = results[BLOCKERS]["findings"]
    if rows != {(r["study_id"], r["candidate_id"]) for r in findings}:
        return False
    metrics = results[METRICS]
    history = {c["study_id"]: c for c in results[HISTORY]["changes"]}
    if (len(rows) != len(results[DATA]["rows"])
            or metrics["target"] != sum(m["target"] for m in metrics["studies"])
            or metrics["verified_complete"] != sum(m["verified_complete"] for m in metrics["studies"])
            or len(rows) != metrics["candidate_count"] or len(rows) != len(findings)
            or set(history) != {s for s, _ in rows}
            or set(history) != {m["study_id"] for m in metrics["studies"]}):
        return False
    for m in metrics["studies"]:
        verified = {r["candidate_id"] for r in findings
                    if r["study_id"] == m["study_id"] and r["verified_complete"]}
        h = history[m["study_id"]]
        if (set(m["verified_ids"]) != verified or len(verified) != m["verified_complete"]
                or set(h["current_ids"]) != verified or h["change"] != m["change"]):
            return False
    return True


def approved_summary(history):
    previous = history["approved"]
    if not previous:
        return "Approved history · No approved report for this scope and date or earlier."
    return (f"Latest approved report · {previous['report_id']} · {previous['scope']} · as of {previous['as_of']} · "
            f"version {previous['version']} · reviewed {previous['reviewed_at']} · "
            f"{previous['verified_summary']}")


def render(state):
    results = state["results"]
    lines = [f'{state["scope"]} · {state["as_of"]}']
    if METRICS in results:
        m = results[METRICS]
        lines.append(f'{m["verified_complete"]}/{m["target"]} verified handovers '
                     f'({m["progress_pct"]:.2f}%). Gap {m["target_gap"]}. '
                     f'{m["candidate_count"]} candidates.')
        for study in m["studies"]:
            previous = study["prior_verified"]
            change = (" · prior unknown" if previous is None else
                      f" · prior {previous} · change {study['change']:+d}")
            if study["stalled"]:
                change += " · stalled"
            lines.append(f'{study["study_id"]} · {study["risk"]} · '
                         f'{study["verified_complete"]}/{study["target"]} verified' + change)
        if m["enrollment"]:
            e = m["enrollment"]
            lines.append(f'{e["month"]} · {e["cumulative_enrolled"]} enrolled across {e["site_count"]} activated sites.')
            lines.extend(e["anomalies"])
    if HISTORY in results:
        history = results[HISTORY]
        lines.append(approved_summary(history))
        lines.append(f'Raw snapshots · Change in verified handovers since {history["comparison_date"]}')
        for change in history["changes"]:
            delta = change["change"]
            lines.append(change["study_id"] + (" · unknown prior" if delta is None else f' · {delta:+d}'))
    if DATA in results and state["intent"] == "answer" and not state["guidance"]:
        rows = results[DATA]["rows"]
        lines.append(f'{len(rows)} candidate records from the status and checklist snapshot.')
        lines.extend(f'{r["candidate_id"]} · {r["stage"]}' for r in rows)
    if BLOCKERS in results:
        found = []
        for f in results[BLOCKERS]["findings"]:
            d = f["deadline"]
            if state["focus"] == "contact" and state["intent"] == "answer":
                if not ((d and d["kind"] == "follow_up") or "unknown_contact" in f["issues"]):
                    continue
            elif not (f["issues"] or d or state["candidate"]):
                continue
            pieces = [f["study_id"], f["candidate_id"], f["stage"]]
            pieces.extend(i.replace("_", " ") for i in f["issues"])
            if f["failed_gates"]:
                pieces.append("unverified " + ", ".join(f["failed_gates"]))
            if d:
                pieces.append(f'{d["kind"].replace("_", " ")} due {d["due"]} ({d["status"]})')
            if f["sent_followups"] is not None:
                pieces.append(f'{f["sent_followups"]} sent follow-ups')
            pieces.extend(f["timing_notes"] + f["evidence_notes"])
            if f["return_reason"] == "Missing package attachment":
                pieces.append(f["return_reason"])
            if state["advice"] and f["next_action"] in {
                    "Verify handover gates", "Review feasibility", "Follow-up review",
                    "Correct returned package", "Await acceptance"}:
                pieces.append("Recorded next action · " + f["next_action"])
            found.append(" · ".join(pieces))
        if state["focus"] == "contact":
            overdue = sum("overdue_follow_up" in f["issues"] for f in results[BLOCKERS]["findings"])
            lines.append(f"{overdue} overdue follow-ups with known deadlines.")
        lines.extend(found or ["No matching blockers or open deadlines recorded."])
    for key, result in results.items():
        if key.startswith(GUIDANCE + ":"):
            selected = result["evidence"][:1]
            if key.endswith(":acceptance"):
                selected = [e for e in result["evidence"] if e["chunk_id"] in
                            {"DEMO-SOP-10-S2", "DEMO-SOP-10-S3"}]
                if not selected:
                    lines.append("Guidance unavailable for acceptance.")
            for e in selected:
                lines.append(f'Fictional guidance {e["chunk_id"]} {e["citation"]} · {e["snippet"]}')
    limits = dict.fromkeys(item for r in results.values() for item in r.get("limitations", []))
    lines.extend("Limitation · " + item for item in limits)
    return "\n".join(lines)
