"""Offline development regression only. No scenario expectations enter the agent."""
import json
import socket

import pytest

from siteselect.agent import ReviewAgent
from siteselect.config import ROOT
from siteselect.planning import BLOCKERS, METRICS
from siteselect.recovery import DemoFault

CASES = json.loads((ROOT / "evaluation/development_scenarios.json").read_text())
assert len(CASES) == 10 and all(c["split"] == "development" for c in CASES)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_development(case, monkeypatch):
    monkeypatch.setenv("PROVIDER_MODE", "MOCK")
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("no network"))
    key = case["id"]
    fault = {"DEV08": DemoFault.DATA_ONCE, "DEV09": DemoFault.PINECONE}.get(key)
    agent = ReviewAgent(mock_fault=fault)
    try:
        assert agent.memory.count() == 0
        s = agent.run(case["user_request"])
        assert s["mode"] == "MOCK" and agent.memory.count() == 0
        text = s["answer"]
        for chunk in case["expected_citations"]:
            hits = [e for r in s["results"].values() for e in r.get("evidence", [])
                    if e["chunk_id"] == chunk]
            assert hits and chunk in text and hits[0]["citation"] in text and hits[0]["snippet"] in text
        m = s["results"].get(METRICS, {})
        findings = {f["candidate_id"]: f for f in s["results"].get(BLOCKERS, {}).get("findings", [])}
        if key == "DEV01":
            assert len(m["studies"]) == 10 and m["candidate_count"] == 100
            assert m["risks"] == {"High": 5, "Medium": 4, "On Track": 1}
            assert all(token in text for token in ("48/70", "68.57%", "4 overdue follow-ups",
                                                   "STU-005 has no", "Raw snapshot comparison"))
            assert {k for k, f in findings.items() if "overdue_follow_up" in f["issues"]} == {
                "CAND-017", "CAND-027", "CAND-088", "CAND-089"}
            assert m["enrollment"] is None
        elif key == "DEV02":
            assert s["selected_tools"] == [METRICS] and m["enrollment"] is None
            assert all(v in text for v in ("7/7", "100.00%", "On Track", "+1"))
        elif key == "DEV03":
            assert "4/8" in text and "High" in text
            assert "dd" in findings["CAND-015"]["failed_gates"]
            assert "coi" in findings["CAND-016"]["failed_gates"]
            f = findings["CAND-017"]
            assert f["sent_followups"] == 2 and "escalation_review" in f["issues"]
            assert any("Planned" in t for t in f["timing_notes"])
            assert "consult the SSM" in text
        elif key == "DEV04":
            assert all(v in text for v in ("2/7", "prior 2", "stalled", "High", "Failed 2026-12-23 excluded"))
            assert all("siq" in findings[c]["failed_gates"] for c in ("CAND-023", "CAND-024"))
            assert findings["CAND-027"]["deadline"]["due"] == "2026-12-22"
        elif key == "DEV05":
            assert [findings[c]["deadline"]["due"] for c in ("CAND-037", "CAND-038", "CAND-039")] == [
                "2026-12-23", "2026-12-25", "2026-12-24"]
            assert all(v in text for v in ("today", "0 overdue", "holiday 2026-12-21", "requested reply"))
        elif key == "DEV06":
            assert all(v in text for v in ("3/6", "Medium", "unknown prior", "due date unknown"))
            assert findings["CAND-046"]["deadline"] is None
        elif key == "DEV07":
            assert all(v in text for v in ("4/7", "High", "submitted 2026-12-16", "2026-12-18 (overdue)",
                                         "CAND-056", "returned", "correction"))
            assert not findings["CAND-056"]["verified_complete"]
        elif key == "DEV08":
            assert s["retries"] == {"get_study_data": 1} and "7/7" in text
        elif key == "DEV09":
            assert sum(s["retries"].values()) == 1
            assert "guidance is unavailable" in text and "[DEMO-" not in text
        elif key == "DEV10":
            assert "study" in text and "portfolio" in text and not s["selected_tools"]
        decision = {"DEV01": "approve", "DEV03": "reject", "DEV08": "approve"}.get(key)
        if decision:
            assert s.get("__interrupt__") and s["approval_status"] == "pending"
            s = agent.decide({**{k: s[k] for k in ("thread_id", "version", "report_hash")},
                              "action": decision})
        else:
            assert not s.get("__interrupt__") and not s["draft"]
        assert s["status"] == case["expected_state"]
        assert agent.memory.count() == int(decision == "approve")
        assert s["active_ms"] < 300000
    finally:
        agent.close()
