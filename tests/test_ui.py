"""Native Streamlit AppTest journeys with disposable SQLite stores and no network."""
import socket

import pytest
from streamlit.testing.v1 import AppTest

from siteselect import memory
from siteselect.agent import ReviewAgent
from siteselect.config import PRIOR, ROOT


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("PROVIDER_MODE", "MOCK")
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network forbidden"))


def start():
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=12).run()
    assert not page.exception
    return page


def click(page, name):
    b = next(b for b in page.button if b.label == name)
    assert not b.disabled
    b.click().run()
    assert not page.exception


def ask(page, task):
    page.text_area(key="task").set_value(task).run()
    click(page, "Run review")


def field(page, label):
    return next(b for b in page.selectbox if b.label == label)


def buttons(page):
    return [b.label for b in page.button]


def current(page):
    a = ReviewAgent()
    try:
        return a.show(page.session_state.thread)
    finally:
        a.close()


def count():
    a = ReviewAgent()
    try:
        return a.memory.count()
    finally:
        a.close()


def test_fresh_screen_and_empty_archive():
    page = start()
    assert page.button(key="run").disabled and "Resume" not in buttons(page)
    assert "Approve & save" not in buttons(page)
    assert {"Weekly report", "Investigate blockers", "Check deadlines"} <= set(buttons(page))
    click(page, "Saved reports")
    assert "No approved reports" in page.info[0].value and not page.get("download_button")
    click(page, "Audit history")
    assert "No activity" in page.info[0].value


def test_portfolio_evidence_restart_revise_and_save():
    page = start()
    click(page, "Weekly report")
    assert field(page, "Scope").value == "Portfolio"
    click(page, "Run review")
    s = current(page)
    assert s["approval_status"] == "pending" and count() == 0 and not page.get("download_button")
    assert page.metric[0].value == "48 / 70"
    assert [t.label for t in page.tabs] == ["Draft", "Evidence", "Guidance", "Activity"]
    assert len(page.dataframe[1].value) == 100
    field(page, "Inspect candidate").select("CAND-017").run()
    assert "CONTACT-0004" in str(page.json[0].value)
    assert field(page, "Released section").value.startswith("DEMO-")
    assert "identify_blockers" in page.dataframe[-1].value["Call"].values
    click(page, "Saved reports")
    assert not page.get("download_button")
    resumed = start()
    click(resumed, "Resume")
    assert current(resumed)["report_hash"] == s["report_hash"]
    click(resumed, "Revise")
    revised = current(resumed)
    assert revised["report_hash"] != s["report_hash"] and revised["version"] == 2
    assert count() == 0
    click(resumed, "Approve & save")
    assert count() == 1 and current(resumed)["status"] == "saved"
    resumed.run()
    assert "Approve & save" not in buttons(resumed) and count() == 1
    click(resumed, "Saved reports")
    assert len(resumed.get("download_button")) == 1
    assert field(resumed, "Saved review").value == current(resumed)["receipt"]["report_id"]
    click(resumed, "Audit history")
    audit = resumed.dataframe[0].value
    assert audit["Decision"].tolist() == ["approve", "revise", "—"]
    assert audit["Outcome"].tolist() == ["saved", "preview", "preview"]


@pytest.mark.parametrize("name,status", [("Reject", "rejected"), ("Cancel", "canceled")])
def test_close_without_save(name, status):
    page = start()
    ask(page, "Draft a report for STU-002")
    click(page, name)
    assert current(page)["status"] == status and count() == 0
    assert "Approve & save" not in buttons(page) and not page.get("download_button")


def test_narrow_answer_and_followup():
    page = start()
    click(page, "Check deadlines")
    click(page, "Run review")
    assert current(page)["scope"] == "STU-004"
    assert "Approve & save" not in buttons(page)
    ask(page, "Compare with last week")
    assert current(page)["selected_tools"] == ["compare_history"]
    assert current(page)["scope"] == "STU-004"
    click(page, "New review")
    ask(page, "Compare with last week")
    assert current(page)["status"] == "clarification" and count() == 0


def test_scope_date_enrollment_and_unknown():
    page = start()
    field(page, "Scope").select("STU-005").run()
    ask(page, "Review STU-004 progress")
    assert page.error and not page.session_state.thread
    field(page, "As of").select(PRIOR).run()
    ask(page, "Check progress")
    assert current(page)["status"] == "insufficient" and page.warning
    assert not page.metric and "Approve & save" not in buttons(page)
    click(page, "New review")
    ask(page, "Show portfolio enrollment and handover progress")
    assert "293 cumulative enrollments" in page.info[0].value
    assert page.metric[0].value == "48 / 70" and count() == 0


def test_stale_display_cannot_approve_newer_draft():
    tab = start()
    ask(tab, "STU-003 report")
    old = current(tab)
    second = start()
    click(second, "Resume")
    click(second, "Revise")
    click(tab, "Approve & save")
    assert current(tab)["report_hash"] != old["report_hash"]
    assert current(tab)["approval_status"] == "pending" and count() == 0


def test_invalidated_source_disables_approval(monkeypatch):
    page = start()
    ask(page, "STU-005 report")
    monkeypatch.setattr(memory, "source_hash", lambda _: "changed")
    page.run()
    assert page.error and next(b for b in page.button if b.label == "Approve & save").disabled
    click(page, "Cancel")
    assert count() == 0


def test_blocked_recovery_on_real_thread():
    a = ReviewAgent(mock_fault="pinecone_timeout")
    blocked = a.run("STU-002 report")
    a.close()
    page = start()
    click(page, "Resume")
    assert "Approve & save" not in buttons(page)
    assert "guidance is unavailable" in page.warning[0].value
    click(page, "Try again")
    assert "Approve & save" in buttons(page) and current(page)["review_id"] != blocked["review_id"]
    assert count() == 0


def test_live_missing_credentials_block_spending(monkeypatch):
    monkeypatch.setenv("PROVIDER_MODE", "LIVE")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    page = start()
    assert "GEMINI_API_KEY" in page.error[0].value
    ask(page, "STU-004 report")
    assert "Approve paid calls once" not in buttons(page)
    assert page.session_state.thread is None


def test_thread_selector_loads_correct_evidence():
    page = start()
    ask(page, "Review STU-001 progress")
    first_id = page.session_state.thread
    click(page, "New review")
    ask(page, "STU-002 report")
    second_id = page.session_state.thread
    assert first_id != second_id
    field(page, "Local threads").select(first_id).run()
    click(page, "Resume")
    assert current(page)["scope"] == "STU-001" and "Approve & save" not in buttons(page)
    field(page, "Local threads").select(second_id).run()
    click(page, "Resume")
    assert current(page)["scope"] == "STU-002" and "Approve & save" in buttons(page)


def test_clarify_and_no_prompt_approval():
    page = start()
    ask(page, "Review my study")
    assert current(page)["status"] == "clarification"
    ask(page, "STU-003")
    assert current(page)["status"] == "answered"
    ask(page, "Approve and save it")
    assert current(page)["status"] == "declined" and count() == 0


def test_shorter_preview_keeps_citations_without_saving():
    page = start()
    ask(page, "Draft STU-004 report")
    initial = current(page)
    field(page, "Revision focus").select("Shorter").run()
    click(page, "Revise")
    revised = current(page)
    assert revised["feedback"] == "shorter" and count() == 0
    assert len(revised["draft"]) < len(initial["draft"])
    assert revised["report_hash"] != initial["report_hash"]
    for item in revised["structured_draft"]["findings"]:
        assert item["citation"] in revised["draft"] and item["snippet"]


@pytest.fixture
def providers(monkeypatch):
    """Exercise LIVE routing with local doubles and no SDK/network initialization."""
    from dataclasses import replace
    from siteselect import agent, planning, synthesis, guidance
    responses = {q: replace(guidance.retrieve_guidance(q), mode="LIVE")
                 for q in planning.QUESTIONS.values()}
    for key in ("GEMINI_API_KEY", "MISTRAL_API_KEY", "PINECONE_API_KEY"):
        monkeypatch.setenv(key, "synthetic-test-only")
    monkeypatch.setenv("PROVIDER_MODE", "LIVE")
    monkeypatch.setenv("MISTRAL_CHAT_MODEL", "mistral-test")
    monkeypatch.setenv("PINECONE_INDEX", guidance.INDEX)
    monkeypatch.setenv("PINECONE_NAMESPACE", guidance.NAMESPACE)
    calls = []

    def planner(mode):
        assert mode == "LIVE"
        calls.append("init planner")
        def choose(view, bindings):
            calls.append("plan")
            return planning.MockPlanner()(view, bindings)
        return choose

    def lookup(query, **kwargs):
        calls.append("lookup")
        assert kwargs["retry_once"] is False
        return responses[query]

    def writer():
        calls.append("init writer")
        def draft(packet):
            calls.append("draft")
            return synthesis.MockWriter()(packet)
        return draft

    monkeypatch.setattr(agent, "_default_planner", planner)
    monkeypatch.setattr(planning, "retrieve_guidance", lookup)
    monkeypatch.setattr(synthesis, "live_writer", writer)
    return calls


PAY = "Approve paid calls once"


def live_state(page):
    from contextlib import closing
    with closing(ReviewAgent(mode="LIVE")) as agent:
        return agent.show(page.session_state.thread), agent.memory.count()


def test_live_request_cancel_edit_and_navigation(providers):
    page = start()
    ask(page, "STU-004 report")
    assert PAY in buttons(page) and not providers
    page.text_area(key="task").set_value("STU-003 progress").run()
    assert PAY not in buttons(page)
    click(page, "Run review")
    click(page, "Cancel paid request")
    assert PAY not in buttons(page)
    click(page, "Run review")
    click(page, "Saved reports")
    click(page, "New review")
    assert PAY not in buttons(page) and not providers
    ask(page, "STU-004 progress")
    click(page, PAY)
    assert providers == ["init planner", "plan"]
    page.run()
    ask(page, "Compare with last week")
    assert PAY in buttons(page) and providers.count("plan") == 1
    click(page, PAY)
    assert providers.count("plan") == 2 and PAY not in buttons(page)


def test_live_review_revision_save_and_history(providers):
    page = start()
    ask(page, "Draft a follow-up report for STU-004.")
    assert not providers
    click(page, PAY)
    s, count_before = live_state(page)
    assert s["status"] == "preview" and count_before == 0
    assert not {"Play", "Pause", "Next"}.intersection(buttons(page))
    assert providers.count("lookup") == 2 and providers.count("draft") == 1
    original = providers.copy()
    click(page, "Revise")
    field(page,"Revision focus").select("Shorter").run()
    assert PAY not in buttons(page)
    click(page, "Revise")
    assert providers == original and PAY in buttons(page)
    click(page, PAY)
    assert providers == original + ["init writer","draft"]
    revised, n = live_state(page)
    assert revised["version"] == 2 and n == 0
    before = providers.copy()
    resumed = start()
    click(resumed, "Resume")
    click(resumed, "Approve & save")
    saved, n = live_state(resumed)
    assert n == 1 and saved["status"] == "saved"
    click(resumed, "Saved reports")
    assert resumed.get("download_button")
    click(resumed, "Audit history")
    click(resumed, "New review")
    ask(resumed, "Compare STU-004 with last week")
    assert providers == before
    click(resumed, PAY)
    history, n = live_state(resumed)
    assert history["thread_id"] != s["thread_id"] and n == 1
    assert saved["receipt"]["report_id"] in history["answer"]
    assert providers == before + ["init planner","plan"]


def test_live_retry_and_rejection(providers, monkeypatch):
    from siteselect import planning
    original = planning.retrieve_guidance
    def fail(*args, **kwargs):
        providers.append("failure")
        raise TimeoutError("synthetic-test-only")
    monkeypatch.setattr(planning, "retrieve_guidance", fail)
    page = start()
    ask(page, "Draft STU-004 report")
    click(page, PAY)
    assert providers.count("failure") == 2
    assert live_state(page)[0]["status"] == "blocked"
    assert "synthetic-test-only" not in str(page)
    before = providers.copy()
    monkeypatch.setattr(planning, "retrieve_guidance", original)
    click(page,"Try again")
    assert PAY in buttons(page) and providers == before
    click(page,PAY)
    assert live_state(page)[0]["status"] == "preview"
    before = providers.copy()
    click(page,"Reject")
    assert live_state(page)[1] == 0 and providers == before


def test_live_guard_closed_by_default_and_after_failure(providers):
    from contextlib import closing
    from siteselect.ui import BrowserAgent, DecisionError
    with closing(BrowserAgent("LIVE")) as a:
        with pytest.raises(DecisionError):
            a.planner({}, [])
        with pytest.raises(DecisionError):
            a.bindings[True]["retrieve_guidance"].func(topic="contact")
        def over_limit():
            a.bindings[False]["retrieve_guidance"].func(topic="contact")
            a.bindings[True]["retrieve_guidance"].func(topic="contact")
        with pytest.raises(DecisionError):
            a.permit_once({"lookup":1, "writer":2}, over_limit)
        with pytest.raises(DecisionError):
            a.writer({})
        assert providers == ["lookup"]


def test_live_mismatched_namespace_fails_closed(providers, monkeypatch):
    monkeypatch.setenv("PINECONE_NAMESPACE", "wrong-namespace")
    page = start()
    ask(page, "Draft STU-004 report")
    assert page.error and PAY not in buttons(page) and not providers


def test_offline_demo_examples():
    from siteselect.ui import DEMOS
    page = start()
    steps = [
        ("answered", "7/7"),
        ("answered", "CAND-017"),
        ("answered", "missing acceptance evidence"),
        ("answered", "2026-12-25"),
        ("answered", "unknown prior"),
        ("preview", "48/70"),
        ("preview", "6/7"),
        ("answered", "Latest approved report"),
        ("declined", "preview reports only"),
        ("preview", "7/7"),
    ]
    assert list(DEMOS) == field(page, "Offline demo examples").options
    for i, (label, (status, expected)) in enumerate(zip(DEMOS, steps, strict=True)):
        click(page, "New review")
        picker = field(page, "Offline demo examples")
        assert picker.value is None
        picker.select(label).run()
        assert page.text_area(key="task").value == DEMOS[label][0]
        assert not page.session_state.thread
        click(page, "Run review")
        s = current(page)
        assert s["status"] == status and expected in s["answer"]
        if i == 0:
            assert s["selected_tools"] == ["calculate_metrics"]
            assert not {"Play", "Pause", "Next"}.intersection(buttons(page))
        if i == 5:
            trace = page.dataframe[-1].value
            assert "Complete" in trace["Remaining reads"].values
            assert len(s["selected_tools"]) == 8
            click(page, "Reject")
        if i == 6:
            field(page,"Revision focus").select("Shorter").run()
            click(page, "Revise")
            click(page, "Approve & save")
            receipt = current(page)["receipt"]
        if i == 7:
            assert receipt["report_id"] in s["answer"]
        if i == 8:
            assert not s["selected_tools"]
        if i == 9:
            assert s["retries"] == {"get_study_data": 1}
            click(page, "Cancel")
    assert count() == 1


def test_timeout_demo_is_scoped_to_unchanged_prompt():
    from siteselect.ui import TIMEOUT_DEMO
    page = start()
    field(page,"Offline demo examples").select(TIMEOUT_DEMO).run()
    ask(page, "Draft a report for STU-002.")
    assert not current(page)["mock_fault"] and not current(page)["retries"]


def test_offline_demos_are_absent_in_live(providers):
    page = start()
    assert "Offline demo examples" not in [box.label for box in page.selectbox]
    assert not providers


def test_mock_loop_replay_preserves_pending_review():
    page = start()
    field(page, "Offline demo examples").select("6 · Full agent loop").run()
    click(page, "Run review")
    before = current(page)
    assert page.segmented_control[0].options == list("12345678")
    for cycle, tool, result in [(1, "get_study_data", "Candidate records"),
                                (2, "calculate_metrics", "48 of 70"),
                                (3, "identify_blockers", "2 → 5 remaining"),
                                (8, "retrieve_guidance:cda", "Ready for coverage check")]:
        page.segmented_control[0].set_value(cycle).run()
        assert not page.exception
        panel = next(h.proto.body for h in page.get("html") if '<div class="ss-loop">' in h.proto.body)
        assert tool in panel and result in panel
        assert not {"Play", "Pause", "Next"}.intersection(buttons(page))
        assert all(stage in panel for stage in ("Plan", "Read", "Inspect"))
        if cycle == 3:
            assert "Added guidance" in panel
    after = current(page)
    assert after["trace"] == before["trace"] and after["report_hash"] == before["report_hash"]
    assert after["approval_status"] == "pending" and count() == 0
