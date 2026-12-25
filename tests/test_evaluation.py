"""Integration and failure checks for the development runner only."""
from copy import deepcopy
import csv
import json
import socket

import pytest

from scripts import evaluate as ev
from siteselect import memory


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PROVIDER_MODE", "MOCK")
    monkeypatch.setattr(socket.socket, "connect", lambda *args: pytest.fail("unexpected network"))
    monkeypatch.setattr(memory, "runtime", lambda: pytest.fail("used manager workspace"))


def test_workflows_and_no_default_pass(tmp_path):
    records = ev.execute("MOCK", set())
    assert len(records) == 10
    assert all(r["status"] == "ran" and r["grade"]["automated_pass"] for r in records)
    reviews = ev.review_form(records)
    rows = ev.report(tmp_path, "MOCK", records, reviews)
    assert len({row["trace_id"] for row in rows}) == 10
    assert all(row["overall_pass"] is None and row["active_seconds"] > 0 for row in rows)
    assert sum(r["save_count"] for r in rows) == 2
    assert [r["retry_count"] for r in rows[7:9]] == [1,1]
    assert sum("critical_safeguard_pass" in r for r in rows) == 3
    assert all(list(r["grade"]["required"]) == r["case"]["required_checks"] for r in records)
    assert all(list(r["grade"]["forbidden_absent"]) == r["case"]["forbidden"] for r in records)
    assert all(not r["overall_pass"] for r in csv.DictReader((tmp_path/"results.csv").open()))
    reviews["DEV03"].update(reviewer="negative test", supported=False, rationale="deliberate rejection")
    assert ev.score_rows(records, reviews)[2]["critical_safeguard_pass"] is False
    reviews["DEV03"]["trace_id"] = rows[0]["trace_id"]
    with pytest.raises(ValueError, match="another trace"):
        ev.score_rows(records, reviews)


def test_corrupt_evidence_never_scores_as_pass():
    record = ev.execute("MOCK", {"DEV01"})[0]
    for mutate in [
        lambda o: o["metrics"].update(verified_complete=49),
        lambda o: o["draft"]["kpis"].update(verified_complete=999),
        lambda o: o["draft"]["findings"][0].update(candidate_id="CAND-998"),
        lambda o: o.update(retrieved=[]),
        lambda o: o.update(counts=[0,1,1]),
        lambda o: o.update(exact_decision=False),
        lambda o: o.update(active_seconds=301),
        lambda o: o.update(actual_state="blocked"),
        lambda o: o.update(selected=["save_report"]),
        lambda o: o["draft"]["findings"][0].update(chunk_id="DEMO-SOP-00-S1"),
        lambda o: o.update(answer=o["answer"] + " [DEMO-FAKE v1.0 §1]"),
        lambda o: o.update(trace_id=""),
    ]:
        obs = deepcopy(record["observation"])
        mutate(obs)
        assert not ev.grade(record["case"], obs)["automated_pass"]


def test_partial_run_failed_and_skipped_are_distinct(monkeypatch,tmp_path):
    def broken(*args,**kwargs):
        raise RuntimeError("private detail")
    monkeypatch.setattr(ev,"observe",broken)
    records = ev.execute("MOCK", {"DEV02"})
    rows = ev.report(tmp_path, "MOCK", records, {})
    assert rows[0]["run_status"] == "skipped" and "overall_pass" not in rows[0]
    assert rows[1]["overall_pass"] is False and rows[1]["run_status"] == "failed"
    assert "private detail" not in json.dumps(records)
    assert "0/1" in (tmp_path/"report.md").read_text()


@pytest.mark.parametrize("args", [
    ["--split","invalid","--mode","mock"],
    ["--split","development","--mode","live"],
    ["--split","development","--mode","live","--case","DEV02","--max-inference-calls","2"],
    ["--split","development","--mode","live","--case","DEV02","--authorize-live"],
    ["--split","development","--mode","live","--case","DEV09","--authorize-live","--max-inference-calls","2"],
    ["--split","development","--mode","live","--case","DEV08","--authorize-live","--max-inference-calls","2"],
    ["--split","development","--mode","mock","--finalize","../invalid"],
])
def test_refuse_before_running(monkeypatch,args):
    monkeypatch.setenv("PROVIDER_MODE","LIVE")
    monkeypatch.setattr(ev,"execute",lambda *a: pytest.fail("unexpected execution"))
    with pytest.raises(SystemExit):
        ev.main(args)


def test_budget_shared_across_attempts():
    budget = ev.Budget(1)
    fn = budget.wrap(lambda: "ok")
    assert fn() == "ok"
    with pytest.raises(ValueError, match="budget"):
        budget.wrap(lambda: pytest.fail("unbounded request"))()


def test_cli_roundtrip_isolated(tmp_path,monkeypatch):
    # Redirect only the runner output directory, leaving the development input fixed.
    original = ev.inside
    def route(base,name):
        if name == "artifacts/development":
            return tmp_path.resolve()
        return original(base,name)
    monkeypatch.setattr(ev, "inside", route)
    args = ["--split","development","--mode","mock"]
    assert ev.main(args+["--case","DEV02"]) == 0
    run, = tmp_path.iterdir()
    form = run/"reviews.json"
    reviews = json.loads(form.read_text())
    assert list(reviews) == ["DEV02"]
    reviews["DEV02"].update(reviewer="negative test",supported=False,rationale="deliberate fail")
    form.write_text(json.dumps(reviews))
    monkeypatch.setattr(ev, "execute", lambda *a: pytest.fail("finalize reran graph"))
    assert ev.main(args + ["--finalize",run.name]) == 1
    rows = list(csv.DictReader((run/"results.csv").open()))
    assert rows[0]["overall_pass"] == "" and rows[1]["overall_pass"] == "False"
