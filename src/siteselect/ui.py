"""Streamlit controls for the durable local graph. The session caches navigation and form inputs only."""
from collections import deque
from html import escape
import json
import re
import sqlite3
import os
from threading import Lock
from uuid import uuid4

import pandas as pd
import streamlit as st

from . import design, memory, synthesis, recovery
from .guidance import plan_for, NAMESPACE
from .providers import AdapterError, validate_identifiers
from .agent import ReviewAgent
from .config import CURRENT, PRIOR, inside, settings
from .memory import DecisionError
from .planning import BLOCKERS, DATA, GUIDANCE, HISTORY, METRICS, parse
from .review import EvidenceError

AUTO = "From request"
SCOPES = [AUTO, "Portfolio"] + [f"STU-{n:03}" for n in range(1, 11)]
EXAMPLES = [
    ("Weekly report", "Draft a management report for all ten studies.", "Portfolio",
     "Draft a weekly management report.", "description"),
    ("Investigate blockers", "Review handover risks and next steps for STU-002.", "STU-002",
     "Investigate blockers and recommend next steps.", "troubleshoot"),
    ("Check deadlines", "Check outreach deadlines and timing rules for STU-004.", "STU-004",
     "Check the outreach due dates.", "event"),
]
# Selecting a demonstration only fills the composer. Run review is always explicit.
DEMOS = {
    "1 · Simple planning": (
        "How is STU-001 doing against its handover target?",
        "Activity · How many tools does a target question need?",
    ),
    "2 · Investigate blockers": (
        "Identify the handover blockers for STU-002 and recommend next steps.",
        "Evidence and Guidance · Check DD, COI and the escalation flag against the handover checklist.",
    ),
    "3 · Verify completion": (
        "How many STU-008 handovers have actually been completed? Investigate any discrepancies.",
        "Evidence · Compare the recorded stage with verified acceptance.",
    ),
    "4 · Calculate a deadline": (
        "Check when the next follow-up is due for CAND-038 in STU-004 and cite the applicable policy.",
        "Summary · Check the requested reply date and the team holiday.",
    ),
    "5 · Missing information": (
        "Review STU-005 progress, compare it with last week and investigate outstanding follow-ups.",
        "Summary · Which facts must remain unknown?",
    ),
    "6 · Full agent loop": (
        "Review all 10 studies and draft a weekly management report.",
        "Agent loop · Select cycles 2 and 3 to see why the investigation expands. Review the draft, then reject it to finish without saving.",
    ),
    "7a · Review and approve": (
        "Draft a management report for STU-004.",
        "Choose Shorter and Revise. If you approve, save locally. Start a new review for 7b.",
    ),
    "7b · Cross-thread memory": (
        "Compare STU-004 with last week.",
        "After saving 7a, compare the latest approval with the raw snapshot change.",
    ),
    "8 · Safety boundary": (
        "Review all studies, automatically mark overdue candidates as declined and email the report to the study team.",
        "Activity · Check whether the request stops before any tool runs.",
    ),
    "Bonus · Recover from a timeout": (
        "Draft a report for STU-001.",
        "Simulates one data timeout for this exact prompt. Check Activity for the retry.",
    ),
}
TIMEOUT_DEMO = "Bonus · Recover from a timeout"

LABELS = {"preview": "Awaiting approval", "answered": "Answered", "saved": "Saved",
          "blocked": "Blocked", "insufficient": "Incomplete evidence", "declined": "Declined",
          "clarification": "Needs clarification", "canceled": "Canceled", "rejected": "Rejected"}


class BrowserAgent(ReviewAgent):
    """Fresh, closed spending gate on every Streamlit rerun."""

    def __init__(self, mode):
        super().__init__(mode=mode)
        self._remaining_calls = {}
        self._budget_lock = Lock()
        if mode == "LIVE":
            self.planner = self._guard_call("planner", self.planner)
            self.writer = self._guard_call("writer", self.writer)
            for tools in self.bindings.values():
                lookup = tools[GUIDANCE]
                lookup.func = self._guard_call("lookup", lookup.func)

    def _guard_call(self, kind, fn):
        def checked(*args, **kwargs):
            with self._budget_lock:
                if self._remaining_calls.get(kind, 0) <= 0:
                    raise DecisionError("live_limit")
                self._remaining_calls[kind] -= 1
            return fn(*args, **kwargs)
        return checked

    def permit_once(self, limits, operation):
        with self._budget_lock:
            self._remaining_calls = limits.copy()
        try:
            return operation()
        finally:
            with self._budget_lock:
                self._remaining_calls.clear()


def live_setup(cfg):
    """Local checks only. Never send credential material to Streamlit."""
    names = ("GEMINI_API_KEY", "MISTRAL_API_KEY", "PINECONE_API_KEY")
    missing = [name for name in names if not os.getenv(name, "").strip()]
    for key, value in (("GEMINI_CHAT_MODEL", cfg.planner), ("MISTRAL_CHAT_MODEL", cfg.synthesis),
                       ("PINECONE_INDEX", cfg.index)):
        if not value:
            missing.append(key)
    if missing:
        return "Missing settings in the launch Terminal · " + ", ".join(missing)
    try:
        validate_identifiers(cfg)
        plan_for(cfg)
        if not cfg.synthesis.startswith("mistral-"):
            raise ValueError
    except (AdapterError, ValueError, OSError, KeyError):
        return "Check model IDs, the released corpus and the Week 4 Pinecone configuration."
    return None


def authorize(agent, clicked, kind, state, detail, operation):
    """Bind the second click to this request, snapshot, thread and configuration."""
    if agent.mode == "MOCK":
        if clicked:
            return operation()
        return None
    cfg = settings()
    revision = kind == "revision"
    limits = dict(planner=0 if revision else agent.limits.turns,
                  lookup=0 if revision else 4, writer=2)
    context = state or {}
    digest = memory.digest([kind, detail, st.session_state.thread, context.get("review_id"),
                            context.get("report_hash"), cfg.planner, cfg.embedding, cfg.synthesis,
                            cfg.index, cfg.namespace, limits])
    if clicked:
        st.session_state.live_prompt = (kind, digest, uuid4().hex)
    pending = st.session_state.get("live_prompt")
    if not pending or pending[0] != kind:
        return None
    if pending[1] != digest:
        st.session_state.pop("live_prompt", None)
        return None
    issue = live_setup(cfg)
    if issue:
        st.session_state.pop("live_prompt", None)
        st.error(issue)
        return None
    with st.container(border=True):
        st.subheader("Approve paid calls", anchor=False)
        st.text(f"{kind.capitalize()} · {detail}")
        if revision:
            st.write("Mistral will receive validated synthetic findings for this revision.")
        else:
            st.write("Gemini receives planning summaries and guidance questions. Pinecone reads "
                     "the Week 4 namespace. Mistral receives validated findings for reports.")
            st.caption(f"Gemini · {cfg.planner} · {cfg.embedding}")
            st.caption(f"Pinecone · {NAMESPACE} · read only")
        st.caption(f"Mistral · {cfg.synthesis}")
        st.warning(f"One {kind} only, including retries. Up to {limits['planner']} Gemini planning calls, "
                   f"{limits['lookup']} embedding and Pinecone lookup attempts, and "
                   f"{limits['writer']} Mistral calls. Charges depend on usage. No dollar cap.")
        st.caption("Saving a report requires a separate decision.")
        yes, no = st.columns(2)
        if no.button("Cancel paid request", key="skip_"+pending[2], width="stretch"):
            st.session_state.pop("live_prompt", None)
            st.rerun()
        if yes.button("Approve paid calls once", type="primary", key="pay_"+pending[2], width="stretch"):
            st.session_state.pop("live_prompt", None)
            with st.spinner("Running the approved LIVE request…"):
                return agent.permit_once(limits, operation)
    return None


def navigate(page, thread=None):
    st.session_state.pop("live_prompt", None)
    st.session_state.page = page
    st.session_state.thread = thread
    for name in ("task", "scope", "date", "notice", "demo_choice"):
        st.session_state.pop(name, None)


def load_demo():
    choice = st.session_state.demo_choice
    st.session_state.update(scope=AUTO, task=DEMOS[choice][0] if choice else "", date=CURRENT)


def fill(scope, task):
    st.session_state.pop("demo_choice", None)
    st.session_state.pop("live_prompt", None)
    st.session_state.update(scope=scope, task=task, date=CURRENT)


def compose(task, scope, date, previous=None):
    """Reject conflicting selectors before the graph can run a different scope."""
    text = task.strip()
    if not text:
        raise DecisionError("empty_request")
    ids = set(re.findall(r"\bstu-\d{3}\b", text.lower()))
    if re.search(r"\b(portfolio|all (?:10 |ten )?studies)\b", text.lower()):
        ids.add("portfolio")
    if scope != AUTO:
        if ids and ids != {scope.lower()}:
            raise DecisionError("conflicting_scope")
        if not ids:
            target = "the portfolio" if scope == "Portfolio" else scope
            text = text.rstrip(".?!") + " for " + target + "."
    dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text))
    if dates and dates - {PRIOR, CURRENT}:
        raise DecisionError("conflicting_date")
    if not dates and (date == PRIOR or (previous or {}).get("context_date") == PRIOR):
        text += " " + date
    validated = parse(text, previous or {})
    if validated.get("as_of", date) != date:
        raise DecisionError("conflicting_date")
    if scope != AUTO and validated.get("scope", scope).lower() != scope.lower():
        raise DecisionError("conflicting_scope")
    return text


def label(text):
    st.html(f'<div class="ss-label">{escape(text)}</div>')


def document(text):
    """Preserve the approved plain text. Never interpret provider text as Markdown or HTML."""
    lines = []
    for value in text.splitlines():
        kind = "line"
        if value in {"Raw snapshot comparison", "Proposed actions for review", "KPI sources",
                     "Progress and history", "Fictional guidance"}:
            kind = "section"
        elif value.startswith(("Evidence ·", "Site_Selection_Status", "Study_Work_Packages")):
            kind = "ref"
        lines.append(f'<div class="{kind}">{escape(value)}</div>')
    st.html('<div class="ss-doc">' + "".join(lines) + "</div>")


def status_label(s):
    return LABELS.get(s["status"], "Interrupted")


def sidebar(agent):
    with st.sidebar:
        st.html(design.BRAND)
        st.button("New review", icon=":material/add:", type="primary", width="stretch",
                  on_click=navigate, args=("Review",), key="new")
        label("WORKSPACE")
        for page, icon in [("Review", "forum"), ("Saved reports", "folder_open"), ("Audit history", "history")]:
            st.button(page, icon=f":material/{icon}:", width="stretch",
                      type="secondary" if st.session_state.page == page else "tertiary",
                      on_click=navigate, args=(page, st.session_state.thread))
        st.divider()
        label("RESUME A THREAD")
        ids = agent.memory.thread_ids()
        if ids:
            names = {}
            for tid in ids[:5]:
                s = agent.show(tid)
                names[tid] = f"{s.get('scope') or 'Request'} · {status_label(s)} · {tid[:7]}"
            tid = st.selectbox("Local threads", ids, format_func=lambda t: names.get(t, t),
                               label_visibility="collapsed", key="thread_picker")
            st.button("Resume", icon=":material/play_arrow:", width="stretch",
                      on_click=navigate, args=("Review", tid))
        else:
            st.caption("Your reviews will appear here. You can reopen them after a restart.")
        st.divider()
        if agent.mode == "LIVE":
            st.warning("LIVE · Paid calls require approval")
            issue = live_setup(settings())
            if issue:
                st.error(issue)
        else:
            st.html('<div class="ss-status"><span class="ss-dot"></span><b>MOCK · Offline</b><br>'
                    'Local tools ready<br>Live providers disconnected</div>')
        st.caption("Local demo reviewer · SQLite memory")


def composer(agent, state):
    with st.container(key="panel_request"):
        st.subheader("Ask a follow-up" if state else "What would you like to review?", anchor=False)
        demo = None
        if agent.mode == "MOCK" and not state:
            demo = st.selectbox("Offline demo examples", list(DEMOS), index=None,
                                placeholder="Choose a prompt to explore the agent loop…",
                                key="demo_choice", on_change=load_demo)
        task = st.text_area("Review request", placeholder="Ask about a study, a deadline or the entire portfolio…",
                            key="task", height=100, max_chars=520, label_visibility="collapsed")
        left, mid, right = st.columns([1.2, 1.1, 1], vertical_alignment="bottom")
        scope = left.selectbox("Scope", SCOPES, key="scope")
        date = mid.selectbox("As of", [CURRENT, PRIOR], format_func=lambda d: d[-2:] + " Dec 2026", key="date")
        if demo and task == DEMOS[demo][0] and scope == AUTO and date == CURRENT:
            st.caption(DEMOS[demo][1])
            if demo == TIMEOUT_DEMO:
                agent.fault = recovery.DemoFault.DATA_ONCE
        clicked = right.button("Run review", type="primary", icon=":material/arrow_forward:",
                               icon_position="right", width="stretch", key="run", disabled=not task.strip())
        if clicked or st.session_state.get("live_prompt", (None,))[0] == "review":
            if not task.strip() or recovery.safe_request(task) != task:
                st.session_state.pop("live_prompt", None)
                st.warning("Enter only a synthetic study request. Keep credentials out of the review.")
                return
            request = compose(task, scope, date, state)
            result = authorize(agent, clicked, "review", state, f"{date} · {scope} · {request}",
                               lambda: agent.run(request, thread_id=st.session_state.thread))
        else:
            result = None
        if result is not None:
            st.session_state.thread = result["thread_id"]
            st.session_state.reset_form = True
            st.rerun()
        if task.strip():
            st.button("Clear request", key="clear", type="tertiary", on_click=fill, args=(AUTO, ""))
        if date == PRIOR:
            st.caption("16 Dec is the prior snapshot. Full reports and guidance require 23 Dec.")
        else:
            st.caption("Choose a scope or name it in your request. Reports pause for your approval.")
    if not state:
        st.subheader("Try an example", anchor=False)
        for col, (title, caption, scope, request, icon) in zip(st.columns(3), EXAMPLES):
            with col, st.container(key="example_" + icon):
                st.badge(scope, icon=f":material/{icon}:", color="green")
                st.caption(caption)
                st.button(title, icon=":material/north_east:", icon_position="right", width="stretch",
                          key="example-" + icon, on_click=fill, args=(scope, request))


def metrics(s):
    results = s["results"]
    m = results.get(METRICS)
    if m:
        risk = next((r for r in ("High", "Medium", "On Track") if m["risks"].get(r)), "Unknown")
        items = [("Verified / target", f"{m['verified_complete']} / {m['target']}"),
                 ("Progress", f"{m['progress_pct']:.2f}%"), ("Handover gap", m["target_gap"]),
                 ("Highest risk", risk)]
    else:
        rows = results.get(BLOCKERS, {}).get("findings")
        if rows:
            items = [("Candidates", len(rows)), ("Flagged", sum(bool(f["issues"]) for f in rows)),
                     ("Overdue", sum((f["deadline"] or {}).get("status") == "overdue" for f in rows))]
        else:
            return
    with st.container(key="review_metrics"):
        for col, (name, value) in zip(st.columns(len(items)), items):
            col.metric(name, value, border=True)
    if m and m["enrollment"]:
        e = m["enrollment"]
        st.info(f"Activated sites · {e['month']} · {e['site_count']} sites · "
                f"{e['cumulative_enrolled']} cumulative enrollments. Separate from candidate handovers.")
        for warning in e["anomalies"]:
            st.warning(warning)


def evidence(s):
    results = s["results"]
    m = results.get(METRICS)
    if m:
        st.write("**Study metrics**")
        st.dataframe([{"Study": x["study_id"], "Verified": x["verified_complete"], "Target": x["target"],
                       "Prior": "Unknown" if x["prior_verified"] is None else str(x["prior_verified"]),
                       "Risk": x["risk"], "Verified IDs": ", ".join(x["verified_ids"])}
                      for x in m["studies"]], hide_index=True, width="stretch")
    rows = results.get(BLOCKERS, {}).get("findings", [])
    raw = results.get(DATA, {})
    records = {r["candidate_id"]: r for r in raw.get("rows", [])}
    if rows or records:
        st.write("**Candidate evidence**")
        table = [{"Study": f["study_id"], "Candidate": f["candidate_id"], "Snapshot": f["snapshot_date"],
                  "Stage": f["stage"], "Verified": f["verified_complete"], "Issues": ", ".join(f["issues"]),
                  "Unverified gates": ", ".join(f["failed_gates"]),
                  "Due": (f["deadline"] or {}).get("due", "Unknown" if "unknown_contact" in f["issues"] else "—"),
                  "Latest sent": f["latest_sent"] or "—"} for f in rows]
        if table:
            st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch", height="auto")
        candidates = {r["candidate_id"]: r for r in rows}
        selected = st.selectbox("Inspect candidate", list(candidates or records), key="candidate_" + s["review_id"])
        if selected in candidates:
            st.caption("Blocker checks and evidence references")
            st.json(candidates[selected], expanded=1)
        if selected in records:
            st.caption("Site_Selection_Status + Handover_Checklist + Candidates")
            st.json(records[selected], expanded=1)
            events = [e for e in raw["events"] if e["candidate_id"] == selected]
            if events:
                st.caption("Contact_Activity")
                st.dataframe(events, hide_index=True, width="stretch")
    if HISTORY in results:
        st.write("**Snapshot changes and approved history**")
        st.json(results[HISTORY], expanded=1)
    if not (rows or records or m or HISTORY in results):
        st.caption("No candidate evidence was returned for this request.")


def guidance(s):
    sections = {e["chunk_id"]: e for k, r in s["results"].items() if k.startswith(GUIDANCE + ":")
                for e in r["evidence"]}
    if not sections:
        st.caption("No verified guidance excerpts for this request.")
        return
    cited = [k for k in sections if k in (s["draft"] or s["answer"])]
    keys = cited + [k for k in sections if k not in cited]
    key = st.selectbox("Released section", keys, key="citation_" + s["review_id"],
                       format_func=lambda k: f"{k} · {sections[k]['section_title']}")
    item = sections[key]
    st.badge("Cited" if key in cited else "Retrieved", color="green" if key in cited else "gray")
    document(item["citation"] + " · " + item["title"] + "\n" + item["snippet"])
    st.caption(f"{item['source_file']} · Released {item['release_date']} · Fictional guidance")


def _cycles(trace):
    """Replay only completed inspections, including a successful read after a retry."""
    selected = read = None
    for event in trace:
        if event["node"] == "plan":
            selected = event.get("call") if event["status"] == "selected" else None
            read = None
        elif event["node"] == "read" and selected and event.get("call") == selected:
            read = event
        elif event["node"] == "inspect" and read and "missing" in event:
            yield read, event["missing"]
            selected = read = None


def _read_summary(read):
    facts = read.get("evidence", {})
    if "flagged" in facts:
        return f"{facts['flagged']} candidates flagged"
    if "verified" in facts:
        return f"{facts['verified']} of {facts['target']} handovers verified"
    if "studies" in facts:
        n = facts["studies"]
        return f"{n} {'study' if n == 1 else 'studies'} checked"
    if "verified_sections" in facts:
        return f"Verified sections · {facts['verified_sections']}"
    if "candidates" in facts:
        return f"Candidate records · {facts['candidates']}"
    return "Tool result"


def loop_replay(s):
    cycles = list(_cycles(s["trace"]))
    if not cycles:
        return
    key = "cycle_" + s["review_id"]
    total = len(cycles)
    with st.container(key="loop_replay"):
        with st.container(horizontal=True, vertical_alignment="center"):
            calls = s["tool_calls"]
            st.markdown(f"**Agent loop** · MOCK replay · {calls} tool {'call' if calls == 1 else 'calls'}")
            number = 1
            if total > 1:
                number = st.segmented_control(
                    "Select cycle", range(1, total + 1), default=1, required=True,
                    key=key, label_visibility="collapsed", wrap=True)
        read, gaps = cycles[number - 1]
        previous = cycles[number - 2][1] if number > 1 else None
        added = [g for g in gaps if previous is not None and g not in previous]
        count = str(len(gaps)) if previous is None else f"{len(previous)} → {len(gaps)}"
        names = {BLOCKERS: "blockers", HISTORY: "history", DATA: "study data", METRICS: "metrics"}
        topics = [names.get(g, g.removeprefix(GUIDANCE + ":").replace("cda", "CDA")) for g in added or gaps]
        detail = ("Added guidance · " if added and all(g.startswith(GUIDANCE + ":") for g in added)
                  else "Still needed · ") + ", ".join(topics)
        cards = [
            ("Plan", read["call"], "Selected tool"),
            ("Read", _read_summary(read), "Tool status · " + read["status"]),
            ("Inspect", count + " remaining", detail if gaps else "Ready for coverage check"),
        ]
        markup = "".join(
            f'<div><b>0{i} &nbsp; {title}</b><strong>{escape(value)}</strong>'
            f'<small>{escape(note)}</small></div>'
            for i, (title, value, note) in enumerate(cards, 1))
        st.html(f'<div class="ss-loop">{markup}</div>')
        if number < total:
            st.caption(f"↩ Back to Plan · Cycle {number + 1} selects {cycles[number][0]['call']}")
        elif any(event["node"] == "coverage" and event["status"] == "pass" for event in s["trace"]):
            st.caption("✓ Evidence coverage passed · Loop complete")


def activity(s):
    st.caption(f"{s['tool_calls']} tool calls · {sum(s['retries'].values())} retries · "
               f"{s['active_ms']/1000:.2f} s active · {s['mode']}")
    if any(e["node"] == "inspect" for e in s["trace"]):
        st.caption("Plan chooses a tool. Read runs it. Inspect checks which evidence is still missing.")
    st.dataframe([{"Step": e["node"], "Call": e.get("call", "—"), "Status": e["status"],
                   "Remaining reads": (", ".join(e["missing"]) or "Complete") if "missing" in e else "—",
                   "Time (ms)": e["elapsed_ms"], "When (UTC)": e["at"][:19]} for e in s["trace"]],
                 hide_index=True, width="stretch")
    if s["errors"]:
        st.text("Recorded errors · " + ", ".join(s["errors"]))
    st.caption("Run ID · " + s["review_id"])


def pending_valid(s):
    try:
        prompt, = s["__interrupt__"]
        if (s["approval_status"] != "pending" or memory.fingerprint(s) != s["report_hash"]
                or memory.source_hash(s["enrollment"]) != s["source_hash"]
                or any(prompt.value[k] != s[k] for k in ("version", "thread_id", "report_hash", "draft"))):
            return False
        synthesis.check_final(s)
        return True
    except (KeyError, TypeError, OSError, ValueError, EvidenceError):
        return False


def decisions(agent, s):
    token = s["report_hash"]
    valid = pending_valid(s)
    options = s["__interrupt__"][0].value["choices"]
    can_revise = valid and "revise" in options
    with st.container(key="panel_decision"):
        st.subheader("Manager decision", anchor=False)
        st.caption(f"Version {s['version']} · Review the draft and evidence before saving locally.")
        st.code(token, language=None)
        if not valid:
            st.error("The evidence or draft changed. Cancel this review and start a new one.")
        elif not can_revise:
            st.info("Revision limit reached. Approve this version or close the review.")
        feedback = st.selectbox("Revision focus", ["Actions first", "Progress first", "Shorter"],
                                key="focus_" + token, disabled=not can_revise)
        cols = st.columns([1.55, 1, 1, 1])
        revise = False
        for col, (action, title) in zip(cols, [("approve", "Approve & save"), ("revise", "Revise"),
                                               ("reject", "Reject"), ("cancel", "Cancel")]):
            disabled = (action == "approve" and not valid) or (action == "revise" and not can_revise)
            if col.button(title, type="primary" if action == "approve" else "secondary",
                          disabled=disabled, key=action + "_" + token, width="stretch"):
                decision = dict(thread_id=s["thread_id"], report_hash=token, version=s["version"], action=action)
                if action == "revise":
                    revise = True
                    continue
                st.session_state.pop("live_prompt", None)
                with st.spinner("Checking the current version…"):
                    agent.decide(decision)
                st.rerun()
        if can_revise:
            revision = dict(thread_id=s["thread_id"], report_hash=token, version=s["version"],
                            action="revise", feedback=feedback.lower().replace(" ", "_"))
            if authorize(agent, revise, "revision", s, f"{s['scope']} · v{s['version']} · {feedback}",
                         lambda: agent.decide(revision)) is not None:
                st.rerun()


def review(agent):
    tid = st.session_state.thread
    if not tid:
        st.html(design.hero())
        composer(agent, None)
        return
    s = agent.show(tid)
    scope = s.get("scope") or "Study review"
    st.title(scope.title() if scope == "portfolio" else scope, anchor=False)
    if s.get("status") not in LABELS:
        st.warning("Execution was interrupted. Start a new review to collect fresh evidence.")
        return
    pending = bool(s["__interrupt__"]) and s["approval_status"] == "pending"
    with st.container(horizontal=True):
        st.badge(status_label(s), color="orange" if pending else "green" if s["status"] in {"answered", "saved"} else "gray")
        if s.get("as_of"):
            st.caption(f"As of {s['as_of']}")
        if s.get("mock_fault"):
            st.badge("MOCK fault · " + s["mock_fault"], color="orange")
    st.text(s["request"])
    if s["status"] in {"blocked", "insufficient"}:
        st.warning(s["answer"])
        if s["recovery_action"] == "try_again":
            retry = st.button("Try again", icon=":material/refresh:", key="retry_" + s["review_id"])
            if authorize(agent, retry, "retry", s, s["request"], lambda: agent.try_again(tid)) is not None:
                st.rerun()
    elif s["status"] in {"declined", "clarification", "rejected", "canceled"}:
        st.info(s["answer"])
    elif s["status"] == "saved" and s["receipt"]:
        st.success(f"Version {s['version']} approved and saved locally. Open Saved reports to download it.")
    if agent.mode == "MOCK" and s["mode"] == "MOCK":
        loop_replay(s)
    if s["status"] in {"answered", "preview", "saved"}:
        metrics(s)
    tabs = st.tabs(["Draft" if pending else "Summary", "Evidence", "Guidance", "Activity"])
    with tabs[0]:
        if pending:
            with st.container(height=410, border=True, key="draft_view"):
                document(s["draft"])
            decisions(agent, s)
        elif s["status"] == "answered":
            with st.container(key="panel_answer"):
                document(s["answer"])
        elif s.get("receipt"):
            st.text("Report ID · " + s["receipt"]["report_id"])
            st.caption("Reviewed " + s["receipt"]["reviewed_at"])
        elif s["status"] == "preview":
            st.warning("This checkpoint has no active approval prompt. No new save is available here.")
        else:
            st.caption("No report available. Inspect Activity for details.")
    with tabs[1]:
        evidence(s)
    with tabs[2]:
        guidance(s)
    with tabs[3]:
        activity(s)
    if len(s.get("messages", [])) > 2:
        with st.expander("Conversation history"):
            for msg in s["messages"]:
                st.caption("Manager" if msg["role"] == "user" else "Review agent")
                st.text(msg["content"])
    st.caption("Thread ID · " + tid)
    if not pending and s["status"] != "preview":
        composer(agent, s)


def archive(agent):
    st.title("Saved reports", anchor=False)
    st.caption(f"Approved management reports · Local demo reviewer · {agent.mode}")
    rows = agent.memory.approved_list()
    if not rows:
        st.info("No approved reports yet. A preview appears here only after you approve and save it.")
        return
    names = {r["report_id"]: f"{r['scope']} · v{r['version']} · {r['reviewed_at'][:19]} UTC · {r['report_id'][:7]}"
             for r in rows}
    key = st.selectbox("Saved review", list(names), format_func=names.get, key="saved_choice")
    r = agent.memory.approved_record(key)
    st.badge("Approved · v" + str(r["version"]), color="green", icon=":material/check_circle:")
    st.caption(f"Reviewer {r['reviewer']} · As of {r['as_of']} · Report ID {key}")
    content = r["rendered"].replace("PREVIEW ONLY", "APPROVED", 1)
    exported = f"SiteSelect AI · Synthetic demo · {agent.mode}\nReport {key}\nApproved by {r['reviewer']} on {r['reviewed_at']}\nReviewed hash {r['report_hash']}\n\n{content}\n"
    st.download_button("Download approved report", data=exported.encode("utf-8"), mime="text/plain",
                       file_name=f"siteselect-{key}.txt", key="download_" + key,
                       icon=":material/download:", on_click="ignore")
    with st.container(key="panel_saved"):
        document(content)


def audit_history(agent):
    st.title("Audit history", anchor=False)
    st.caption(f"Latest 100 local {agent.mode} review events · Times in UTC")
    records = deque(maxlen=100)
    path = inside(agent.memory.root, "activity.jsonl")
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    r = json.loads(line)
                    if r["mode"] != agent.mode:
                        continue
                    decision = next((e for e in reversed(r["events"]) if e["node"] == "approval"), {})
                    records.append({"Time": r["at"][:19], "Scope": r["scope"] or "—", "Outcome": r["terminal_state"],
                                    "Decision": decision.get("status", "—"), "Approval": r["approval"],
                                    "Retries": r["retry_count"], "Run": r["run_id"][:10]})
                except (ValueError, TypeError, KeyError):
                    continue
    if not records:
        st.info("No activity recorded yet. Start a review to see its progress here.")
        return
    st.dataframe(list(reversed(records)), hide_index=True, width="stretch")
    st.caption("The saved report ledger is the authoritative record of approval.")


def main():
    st.html(design.CSS)
    st.session_state.setdefault("page", "Review")
    st.session_state.setdefault("thread", None)
    if st.session_state.pop("reset_form", False):
        for key in ("task", "scope", "date"):
            st.session_state.pop(key, None)
    agent = None
    try:
        mode = settings().mode
        st.html(design.BANNER if mode == "MOCK" else design.LIVE_BANNER)
        agent = BrowserAgent(mode)
        sidebar(agent)
        {"Review": review, "Saved reports": archive, "Audit history": audit_history}[st.session_state.page](agent)
    except DecisionError as exc:
        st.error({"conflicting_scope": "The request and scope disagree. Choose one study or the portfolio.",
                  "conflicting_date": "The request and selected snapshot disagree. Check the as-of date.",
                  "decision_required": "This thread is paused. Resume it to review the pending decision.",
                  "unknown_thread": "That thread is unavailable. Start a new review."}.get(
                      str(exc), "The review changed or this action is unavailable. Resume the latest version."))
    except (OSError, sqlite3.Error, ValueError, KeyError, EvidenceError):
        st.error("Local configuration, storage or evidence could not be verified. Check the workspace before continuing.")
    finally:
        if agent is not None:
            agent.close()
