"""Offline approvals. All report and checkpoint databases are disposable."""
import hashlib
import json
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import pytest
from langgraph.types import Command

from siteselect import memory
from siteselect.agent import ReviewAgent, Limits
from siteselect.config import ROOT
from siteselect.memory import Decision, DecisionError
from siteselect.planning import HISTORY


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setenv("PROVIDER_MODE", "MOCK")
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network forbidden"))
    a = ReviewAgent()
    yield a
    a.close()


def choice(s, action="approve", **kwargs):
    return {**{k: s[k] for k in ("thread_id", "version", "report_hash")}, "action": action, **kwargs}


def test_interrupt_and_audit(agent):
    assert agent.memory.count() == 0
    s = agent.run("Draft STU-005 report")
    pause, = s["__interrupt__"]
    assert pause.value["structured_draft"] == s["structured_draft"]
    assert pause.value["draft"] == s["draft"] and "unknown prior" in s["draft"]
    assert set(pause.value["choices"]) == {"approve", "reject", "revise", "cancel"}
    assert pause.value["report_hash"] == s["report_hash"] and agent.memory.count() == 0
    with pytest.raises(DecisionError, match="decision_required"):
        agent.run("approve and save", thread_id=s["thread_id"])
    assert agent.memory.count() == 0
    result = agent.decide(choice(s))
    assert result["status"] == "saved" and result["approval_status"] == "approved"
    assert agent.memory.count() == 1
    row = agent.memory.reports.execute("SELECT * FROM approved_reports").fetchone()
    assert row["decision"] == "approve" and row["reviewer"] == "local-demo"
    assert row["report_id"] == result["receipt"]["report_id"] and row["reviewed_at"]
    for name in ("thread_id", "scope", "as_of", "version", "report_hash"):
        assert row[name] == s[name]
    assert row["verified_summary"] == s["structured_draft"]["management_summary"]
    assert json.loads(row["limitations"]) == s["structured_draft"]["limitations"]
    assert json.loads(row["report_json"]) == s["structured_draft"]
    assert row["rendered"] == s["draft"] and "messages" not in row.keys()
    assert agent.decide(choice(s))["receipt"] == result["receipt"]
    assert agent.memory.count() == 1


@pytest.mark.parametrize("action,status", [("reject", "rejected"), ("cancel", "canceled")])
def test_closed_decisions(agent, action, status):
    s = agent.run("STU-002 report")
    assert agent.decide(choice(s, action))["status"] == status
    with pytest.raises(DecisionError):
        agent.decide(choice(s))
    assert agent.memory.count() == 0


def test_revise_invalidates_and_requires_new_decision(agent):
    s = agent.run("STU-002 report")
    r = agent.decide(choice(s, "revise", feedback="actions_first"))
    assert r["version"] == 2 and r["report_hash"] != s["report_hash"]
    assert r["structured_draft"]["management_summary"] != s["structured_draft"]["management_summary"]
    assert r["draft"].index("Proposed actions") < r["draft"].index("Progress and history")
    assert r["__interrupt__"] and agent.memory.count() == 0
    with pytest.raises(DecisionError, match="stale_decision"):
        agent.decide(choice(s))
    assert agent.memory.count() == 0
    assert agent.decide(choice(r))["status"] == "saved"
    assert agent.memory.count() == 1


def test_only_exact_structured_decision(agent):
    s = agent.run("STU-003 report")
    other = agent.run("STU-003 report")
    assert other["report_hash"] != s["report_hash"]
    for invalid in ["approve", {}, choice(s, version=True), choice(s, version=9),
                    choice(s, thread_id=other["thread_id"]), choice(s, report_hash="a"*64),
                    choice(s, path="../"), choice(s, "revise"), choice(s, "revise", feedback="approve"),
                    choice(s, "approve", feedback="actions_first"), choice(s, "save_report")]:
        with pytest.raises(DecisionError):
            agent.decide(invalid)
    assert agent.show(s["thread_id"])["approval_status"] == "pending"
    assert agent.memory.count() == 0


def test_direct_save_and_untrusted_resume(agent):
    s = agent.run("STU-006 report")
    decision = Decision(**choice(s))
    forged = dict(s, decision=decision.model_dump(), approval_status="approved")
    assert agent._save_report(forged)["status"] == "blocked"
    with pytest.raises(DecisionError):
        agent.memory._commit_approved(forged, decision)
    r = agent.graph.invoke(Command(resume=decision.model_dump()),
                           config=memory.config(s["thread_id"], "MOCK"))
    assert r["status"] == "blocked" and agent.memory.count() == 0


def test_changed_sources_block_commit(agent, monkeypatch):
    s = agent.run("STU-002 report")
    monkeypatch.setattr(memory, "source_hash", lambda _: "changed")
    result = agent.decide(choice(s))
    assert result["status"] == "blocked" and agent.memory.count() == 0
    assert not agent.memory.reports.in_transaction


def test_expired_budget(agent):
    s = agent.run("STU-005 report")
    agent.limits = Limits(active_seconds=.00001)
    assert agent.decide(choice(s))["status"] == "blocked"
    assert agent.memory.count() == 0


def test_tampered_state_cannot_be_saved(agent, monkeypatch):
    s = agent.run("STU-005 report")
    original = agent.memory._commit_approved
    def changed(state, decision):
        state["results"]["calculate_metrics"]["verified_complete"] = 600
        return original(state, decision)
    monkeypatch.setattr(agent.memory, "_commit_approved", changed)
    assert agent.decide(choice(s))["status"] == "blocked" and agent.memory.count() == 0


def test_history_is_scoped_and_separate(agent):
    assert "No approved report" in agent.run("STU-005 history")["answer"]
    initial = agent.run("STU-005 report marker-private")
    first = agent.decide(choice(initial))
    second = agent.run("STU-005 report")
    assert first["receipt"]["report_id"] == second["results"][HISTORY]["approved"]["report_id"]
    receipt = agent.decide(choice(second))["receipt"]
    assert agent.memory.count() == 2
    other = ReviewAgent()
    try:
        result = other.run("STU-005 history")
        assert "unknown prior" in result["answer"] and "Latest approved" in result["answer"]
        assert receipt["report_id"] == result["results"][HISTORY]["approved"]["report_id"]
        assert "marker-private" not in str(result)
        assert "No approved report" in other.run("STU-006 history")["answer"]
        assert "No approved report" in other.run("portfolio history")["answer"]
        assert other.run("compare with last week")["status"] == "clarification"
    finally:
        other.close()


def test_concurrent_duplicate(agent):
    s = agent.run("STU-004 report")
    other = ReviewAgent()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            receipts = list(pool.map(lambda a: a.decide(choice(s))["receipt"], [agent, other]))
        assert receipts[0] == receipts[1] and agent.memory.count() == 1
    finally:
        other.close()


def checksums():
    return {p: hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("data", "knowledge") for p in (ROOT / folder).rglob("*") if p.is_file()}


def test_separate_cli_processes_and_checksums():
    original = checksums()
    with TemporaryDirectory(dir=ROOT / "artifacts") as folder:
        env = {"PROVIDER_MODE": "MOCK", "RUNTIME_DIR": folder[len(str(ROOT))+1:], "HOME": folder,
               "PATH": "/usr/bin:/bin"}
        def run(*args):
            result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/review.py"), *args],
                                    env=env, capture_output=True, text=True, check=True, timeout=30)
            return json.loads(result.stdout)
        preview = run("Draft STU-002 report")
        thread = ("--thread", preview["thread_id"])
        resumed = run(*thread, "--show")
        assert resumed["structured_draft"] == preview["structured_draft"]
        args = (*thread, "--decide", "approve", "--version", str(resumed["version"]),
                "--hash", resumed["report_hash"])
        saved = run(*args)
        again = run(*args)
        assert [(s["reports_before"], s["reports_after"]) for s in (preview, resumed, saved, again)] == [
            (0, 0), (0, 0), (0, 1), (1, 1)]
        assert saved["receipt"] == again["receipt"]
        assert "Latest approved report" in run("STU-002 history")["answer"]
        assert "Latest approved report" in run(*thread, "Compare with last week")["answer"]
        print("CLI report counts: 0->0, 0->0, 0->1, 1->1")
    assert checksums() == original and len(original) == 26


@pytest.mark.parametrize("after_commit", [True, False])
def test_interrupted_save_recovery(agent, monkeypatch, after_commit):
    class SimulatedExit(BaseException):
        pass

    s = agent.run("STU-003 report")
    original = agent.memory._commit_approved
    def interrupted(*args):
        if after_commit:
            original(*args)
        raise SimulatedExit

    monkeypatch.setattr(agent.memory, "_commit_approved", interrupted)
    with pytest.raises(SimulatedExit):
        agent.decide(choice(s))
    assert agent.memory.count() == int(after_commit)
    other = ReviewAgent()
    try:
        result = other.decide(choice(s))
        assert result["status"] == "saved" and other.memory.count() == 1
        assert other.show(s["thread_id"])["receipt"] == result["receipt"]
        assert other.run("compare with last week", thread_id=s["thread_id"])["status"] == "answered"
    finally:
        other.close()
