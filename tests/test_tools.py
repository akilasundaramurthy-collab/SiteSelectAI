"""Independent examples and release checks. Tests use only synthetic data."""
import shutil
from dataclasses import asdict

import pytest

from siteselect import tools
from siteselect.config import CURRENT, PRIOR, ROOT
from siteselect.rules import advance, assess, deadline
from siteselect.tools import calculate_metrics, get_study_data, identify_blockers


@pytest.fixture(scope="module")
def metrics():
    return calculate_metrics("portfolio")


@pytest.fixture(scope="module")
def findings():
    return {r.candidate_id: r for r in identify_blockers("portfolio").findings}


def test_portfolio(metrics):
    assert len(metrics.studies) == 10
    assert (metrics.candidate_count, metrics.verified_complete, metrics.target,
            metrics.target_gap, metrics.progress_pct) == (100, 48, 70, 22, 68.57)
    assert metrics.risks == {"High": 5, "Medium": 4, "On Track": 1}
    assert [c for s in metrics.studies for c in s.flags.get("overdue_follow_up", [])] == [
        "CAND-017", "CAND-027", "CAND-088", "CAND-089"]
    assert metrics.enrollment is None and "Sites" not in metrics.source_counts


def test_target_changes_and_stalls(metrics):
    studies = {m.study_id: m for m in metrics.studies}
    healthy = studies["STU-001"]
    assert (healthy.verified_complete, healthy.target, healthy.change,
            healthy.progress_pct, healthy.risk) == (7, 7, 1, 100, "On Track")
    stalled = studies["STU-003"]
    assert stalled.stalled and stalled.prior_verified == stalled.verified_complete == 2
    assert stalled.risk == "High"
    unknown = studies["STU-005"]
    assert unknown.prior_verified is unknown.change is unknown.stalled is None
    assert unknown.risk == "Medium" and unknown.verified_complete == 3


def test_blockers_and_provenance(findings):
    for suffix, gate in [(15, "dd"), (16, "coi"), (23, "siq"), (24, "siq"),
                         (66, "cda"), (67, "eligibility")]:
        row = findings[f"CAND-{suffix:03}"]
        assert gate in row.failed_gates and not row.ready_to_submit
    assert findings["CAND-096"].ready_to_submit
    assert "invalid_complete" in findings["CAND-077"].issues
    assert not findings["CAND-077"].verified_complete
    assert findings["CAND-001"].evidence["acceptance_evidence_ref"]
    assert findings["CAND-046"].deadline is None
    assert "unknown_contact" in findings["CAND-046"].issues


def test_dispatch_filtering_and_deadlines(findings):
    planned = findings["CAND-017"]
    assert planned.sent_followups == 2 and "escalation_review" in planned.issues
    assert planned.latest_sent == "CONTACT-0004" and "CONTACT-0005" in planned.event_ids
    failed = findings["CAND-027"]
    assert failed.latest_sent == "CONTACT-0009" and failed.sent_followups == 0
    assert failed.deadline.due == "2026-12-22" and failed.deadline.overdue_business_days == 1
    assert findings["CAND-037"].deadline.status == "today"
    assert findings["CAND-038"].deadline.due == "2026-12-25"
    assert findings["CAND-039"].deadline.due == "2026-12-24"
    assert findings["CAND-009"].deadline is None


def test_acceptance_and_return(findings):
    submitted = findings["CAND-055"]
    assert submitted.deadline.due == "2026-12-18"
    assert submitted.deadline.overdue_business_days == 2
    assert "overdue_acceptance" in submitted.issues
    returned = findings["CAND-056"]
    assert "returned" in returned.issues and returned.return_reason
    assert not returned.verified_complete and returned.next_action == "Correct returned package"


def test_prior_scope():
    data = get_study_data("portfolio", PRIOR)
    assert data.status == "partial" and len(data.rows) == 90 and not data.prior_rows
    assert all(r["snapshot_date"] == PRIOR for r in data.rows)
    assert all(r["event_date"] <= PRIOR for r in data.events)
    prior = calculate_metrics("STU-001", PRIOR)
    assert prior.target == 6 and prior.comparison_date is None
    assert prior.studies[0].change is None
    assert calculate_metrics("STU-005", PRIOR).status == "unknown"


@pytest.mark.parametrize("scope,when,code", [
    ("STU-999", CURRENT, "no_matches"), ("SITE-001", CURRENT, "invalid_scope"),
    ("CAND-001", CURRENT, "invalid_scope"), ("", CURRENT, "invalid_scope"),
    (None, CURRENT, "invalid_scope"), ("STU-001", "2026-12-17", "invalid_date"),
    ("portfolio", "20261223", "invalid_date"), ("portfolio", None, "invalid_date"),
])
def test_invalid_inputs(scope, when, code):
    for tool in (get_study_data, identify_blockers, calculate_metrics):
        assert tool(scope, when).status == code


def test_enrollment_is_separate():
    report = calculate_metrics("portfolio", include_enrollment=True)
    context = report.enrollment
    assert (context.month, context.site_count, context.cumulative_enrolled) == ("2026-11", 100, 293)
    assert report.target == 70
    assert any("SITE-075/2026-07" in note for note in context.anomalies)
    assert calculate_metrics("STU-001", include_enrollment=True).enrollment.cumulative_enrolled == 39


def test_source_failure_is_not_zero(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    monkeypatch.setattr(tools, "ROOT", tmp_path)
    (tmp_path / "data/Sites.csv").unlink()
    assert calculate_metrics("STU-001").status == "ok"
    assert calculate_metrics("STU-001", include_enrollment=True).status == "unavailable"
    (tmp_path / "data/Handover_Checklist.csv").unlink()
    for tool in (get_study_data, identify_blockers, calculate_metrics):
        assert tool("portfolio").status == "unavailable"


def test_independent_calendar():
    holidays = {"2026-10-12"}
    assert advance("2026-10-09", 1, holidays) == "2026-10-13"
    assert deadline("acceptance", "2026-10-09", "2026-10-14", holidays).overdue_business_days == 2
    assert deadline("follow_up", "2026-10-09", "2026-10-09", holidays).status == "today"


def candidate():
    return dict(study_id="STU-999", candidate_id="CAND-999", snapshot_date=CURRENT,
                stage="Handover Complete", decision_recorded="Yes", decision_rationale_ref="r",
                decision_evidence_ref="d", cda_required="No", cda_status="Not Required",
                critical_issue="No", noncritical_items_open="No", dd_status="Clear",
                dd_evidence_ref="dd", coi_status="Clear", coi_evidence_ref="coi",
                eligibility_status="Approved", eligibility_evidence_ref="ok", siq_status="Complete",
                siq_evidence_ref="q", handover_acceptance_date=CURRENT, acceptance_evidence_ref="a",
                handover_submitted_date=PRIOR, outreach_request_open="No", return_reason="",
                next_action="None")


@pytest.mark.parametrize("change", [
    {"handover_acceptance_date": "2026-12-24"}, {"acceptance_evidence_ref": " "},
    {"decision_rationale_ref": ""}, {"decision_recorded": "No"}, {"critical_issue": "Unknown"},
    {"noncritical_items_open": "Yes", "noncritical_owner": "owner", "noncritical_action": ""},
    {"cda_required": "Unknown"}, {"siq_evidence_ref": ""}, {"handover_acceptance_date": "2026-12-15"},
])
def test_gate_boundary(change):
    assert assess(candidate(), [], set()).verified_complete
    assert not assess(candidate() | change, [], set()).verified_complete


def test_reset_and_tie_break():
    row = candidate() | dict(stage="Outreach", outreach_request_open="Yes",
                             outreach_status="Interested", handover_acceptance_date="",
                             acceptance_evidence_ref="", handover_submitted_date="")
    events = [dict(event_id=str(i), event_type=kind, event_status="Sent",
                   event_date=PRIOR if i < 4 else "2026-12-24", requested_reply_date="")
              for i, kind in enumerate(["Initial", "Follow-up", "Initial", "Follow-up", "Follow-up"])]
    result = assess(row, events[::-1], set())
    assert result.latest_sent == "3" and result.sent_followups == 1
    assert "escalation_review" not in result.issues and "4" not in result.event_ids


def test_progress_not_clamped():
    finding = assess(candidate(), [], set())
    second = assess(candidate() | {"candidate_id": "CAND-998"}, [], set())
    summary = tools._summarize("STU-999", 1, [finding, second], [finding])
    assert summary.target_gap == 0 and summary.progress_pct == 200
    assert asdict(summary)["risk"] == "On Track"


def test_json_command(tmp_path):
    import json
    import subprocess
    import sys

    cmd = [sys.executable, str(ROOT / "scripts/inspect_study.py"), "metrics"]
    success = subprocess.run(cmd + ["portfolio"], cwd=tmp_path, capture_output=True,
                             text=True, check=True)
    assert json.loads(success.stdout)["verified_complete"] == 48
    failure = subprocess.run(cmd + ["SITE-001"], cwd=tmp_path, capture_output=True, text=True)
    assert failure.returncode == 1 and json.loads(failure.stdout)["status"] == "invalid_scope"
