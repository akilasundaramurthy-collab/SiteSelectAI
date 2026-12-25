"""Pure rules for the fictional selection exercise. All dates are ISO strings."""
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

Row = dict[str, str]
MANDATORY = {"Selected", "Handover Submitted", "Handover Returned", "Handover Complete"}
HIGH = {"blocked_or_unverified_gates", "invalid_complete", "overdue_acceptance",
        "returned", "escalation_review", "unknown_submission", "contradictory_handover"}


@dataclass(frozen=True)
class Deadline:
    kind: Literal["follow_up", "acceptance"]
    due: str
    status: Literal["overdue", "today", "upcoming"]
    overdue_business_days: int


@dataclass(frozen=True)
class Finding:
    study_id: str
    candidate_id: str
    snapshot_date: str
    stage: str
    verified_complete: bool
    ready_to_submit: bool
    issues: list[str]
    failed_gates: list[str]
    deadline: Deadline | None
    sent_followups: int | None
    latest_sent: str | None
    event_ids: list[str]
    evidence: Row
    return_reason: str
    next_action: str
    timing_notes: list[str]
    evidence_notes: list[str]


def business(day, holidays):
    return day.weekday() < 5 and day.isoformat() not in holidays


def advance(start: str, days: int, holidays: set[str]) -> str:
    day = date.fromisoformat(start)
    while days:
        day += timedelta(days=1)
        if business(day, holidays):
            days -= 1
    return day.isoformat()


def deadline(kind, due, as_of, holidays):
    status = "overdue" if due < as_of else "today" if due == as_of else "upcoming"
    day = date.fromisoformat(due)
    late = 0
    while day < date.fromisoformat(as_of):
        day += timedelta(days=1)
        late += business(day, holidays)
    return Deadline(kind, due, status, late)


def failed_gates(row: Row) -> list[str]:
    if row["stage"] not in MANDATORY:
        return []
    checks = {
        "decision": row["decision_recorded"] == "Yes" and row["decision_rationale_ref"].strip()
                    and row["decision_evidence_ref"].strip(),
        "cda": (row["cda_required"] == "No" and row["cda_status"] == "Not Required") or
               (row["cda_required"] == "Yes" and row["cda_status"] == "Executed"
                and row["cda_evidence_ref"].strip()),
        "critical_issue": row["critical_issue"] == "No",
        "noncritical_items": row["noncritical_items_open"] == "No" or
                             (row["noncritical_items_open"] == "Yes" and
                              row["noncritical_owner"].strip() and row["noncritical_action"].strip()),
    }
    for field, expected in (("siq", "Complete"), ("dd", "Clear"), ("coi", "Clear"),
                            ("eligibility", "Approved")):
        checks[field] = row[field + "_status"] == expected and row[field + "_evidence_ref"].strip()
    return [name for name, valid in checks.items() if not valid]


def assess(row: Row, events: list[Row], holidays: set[str]) -> Finding:
    as_of, stage = row["snapshot_date"], row["stage"]
    gates = failed_gates(row)
    issues = ["blocked_or_unverified_gates"] if gates else []
    due = latest = attempts = None
    submitted = row["handover_submitted_date"]
    accepted = row["handover_acceptance_date"]
    proof = row["acceptance_evidence_ref"].strip()
    if (submitted > as_of or (accepted and accepted < submitted)
            or ((accepted or proof) and stage != "Handover Complete")):
        issues.append("contradictory_handover")
    if stage == "Handover Complete":
        if not (accepted and accepted <= as_of and proof) or issues:
            issues.append("invalid_complete")
    elif stage == "Handover Returned":
        issues.append("returned")
    elif stage == "Handover Submitted":
        if not submitted or submitted > as_of:
            issues.append("unknown_submission")
        else:
            due = deadline("acceptance", advance(submitted, 2, holidays), as_of, holidays)
            if due.status == "overdue":
                issues.append("overdue_acceptance")

    history = sorted((e for e in events if e["event_date"] <= as_of),
                     key=lambda e: (e["event_date"], e["event_id"]))
    if row["outreach_request_open"] == "Yes" and row["outreach_status"] in {
        "Interested", "Awaiting Response"
    }:
        sent = [e for e in history if e["event_status"] == "Sent"]
        if not sent:
            issues.append("unknown_contact")
        else:
            last = sent[-1]
            latest = last["event_id"]
            attempts = 0
            for event in sent:
                attempts = 0 if event["event_type"] == "Initial" else attempts + 1
            if attempts >= 2:
                issues.append("escalation_review")
            day = advance(last["event_date"], 3, holidays)
            if last["requested_reply_date"]:
                day = max(day, advance(last["requested_reply_date"], 1, holidays))
            followup = deadline("follow_up", day, as_of, holidays)
            if followup.status == "overdue":
                issues.append("overdue_follow_up")
            if due is not None:
                issues.append("contradictory_handover")
            else:
                due = followup
    notes = []
    if due and due.kind == "acceptance":
        notes.append("submitted " + submitted)
    if due and due.kind == "follow_up":
        notes.append("last sent " + last["event_date"])
        if last["requested_reply_date"]:
            notes.append("requested reply " + last["requested_reply_date"])
        for holiday in sorted(holidays):
            if last["event_date"] < holiday <= due.due:
                notes.append("excluded team holiday " + holiday)
        for e in history:
            if e["event_status"] in {"Failed", "Planned"}:
                notes.append(f"{e['event_status']} {e['event_date']} excluded")
    if "unknown_contact" in issues:
        notes.append("no successful dispatch recorded, due date unknown")
    details = []
    if "invalid_complete" in issues:
        if not proof:
            details.append("missing acceptance evidence")
        if not accepted:
            details.append("missing acceptance date")
    if "cda" in gates and row["cda_status"] == "Executed" and not row["cda_evidence_ref"].strip():
        details.append("CDA labeled Executed with missing CDA evidence")
    if "eligibility" in gates and row["eligibility_status"] == "Unknown":
        details.append("eligibility Unknown")
    if stage == "Selected" and not issues:
        details.append("ready to submit for review")
        if row["cda_status"] == "Not Required":
            details.append("CDA Not Required")
        if row["noncritical_items_open"] == "Yes":
            details.append("noncritical owner and action recorded")
    refs = {k: v for k, v in row.items() if k.endswith("_ref") and v.strip()}
    return Finding(row["study_id"], row["candidate_id"], as_of, stage,
                   stage == "Handover Complete" and "invalid_complete" not in issues,
                   stage == "Selected" and not issues, issues, gates, due, attempts, latest,
                   [e["event_id"] for e in history], refs, row["return_reason"], row["next_action"], notes, details)
