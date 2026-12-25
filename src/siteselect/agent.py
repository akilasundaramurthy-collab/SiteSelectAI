"""Durable LangGraph reviews with a separate human-authorized local save node."""
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from time import monotonic, sleep
from typing import TypedDict
from uuid import uuid4

from langgraph.types import Command, interrupt
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import ValidationError

from . import memory, synthesis, recovery
from .recovery import DemoFault, Outcome, classify
from .planning import DATA, GUIDANCE
from .memory import Decision, DecisionError
from .config import settings
from .guidance import transient
from .planning import (GeminiPlanner, InvalidAction, MockPlanner, checked_action, parse,
                       planner_view, read_tools)
from .review import EvidenceError, coverage, inspect_result, render


@dataclass(frozen=True)
class Limits:
    turns: int = 8
    calls: int = 12
    revisions: int = 2
    call_seconds: float = 25
    active_seconds: float = 240
    backoff: float = 0.2

    def __post_init__(self):
        if (not all(type(n) is int for n in (self.turns, self.calls, self.revisions))
                or not 1 <= self.turns <= 30 or not 1 <= self.calls <= 40
                or not 0 <= self.revisions <= 2 or not 0 < self.call_seconds < 300
                or not 0.01 <= self.backoff <= 2 or not 0 < self.active_seconds < 300):
            raise ValueError("Invalid review limits")


class ReviewState(TypedDict, total=False):
    thread_id: str
    review_id: str
    source_hash: str
    feedback: str | None
    decision: dict | None
    receipt: dict | None
    request: str
    mock_fault: str | None
    outcome: str
    recovery_action: str | None
    pending: str
    context_scope: str
    context_date: str
    mode: str
    intent: str
    scope: str
    candidate: str
    focus: str
    as_of: str
    enrollment: bool
    advice: bool
    guidance: bool
    revision: bool
    revisions: int
    required: list[str]
    messages: list[dict]
    trace: list[dict]
    action: dict
    key: str
    selected_tools: list[str]
    results: dict
    facts: dict
    errors: list[str]
    retries: dict
    status: str
    route: str
    answer: str
    structured_draft: dict | None
    synthesis_usage: dict
    draft: str | None
    approval_status: str
    version: int
    report_hash: str | None
    planner_turns: int
    tool_calls: int
    steps_left: int
    started: float
    active_ms: float


class LimitReached(Exception):
    pass


def _timed(fn, seconds):
    # A timed-out operation can finish in its worker. Its result is discarded.
    # No worker can write reports or update the graph state.
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=seconds)
    except FutureTimeout:
        if future.done() and future.exception() is not None:
            raise
        raise LimitReached("call_timeout") from None
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _event(state, node, status, start, **details):
    return state.get("trace", []) + [dict(node=node, status=status, at=memory.timestamp(),
        elapsed_ms=round((monotonic() - start) * 1000, 2), **details)]


def _stop(state, code, route="block"):
    return {"route": route, "errors": state["errors"] + [code]}


def _default_planner(mode):
    if mode == "MOCK":
        return MockPlanner()
    from .live import sdk_clients
    from .providers import validate_identifiers
    cfg = settings()
    validate_identifiers(cfg)
    if cfg.mode != "LIVE" or not cfg.planner or not os.getenv("GEMINI_API_KEY"):
        raise ValueError("Live Gemini configuration missing")
    client = sdk_clients(cfg, {"GEMINI_API_KEY": os.environ["GEMINI_API_KEY"]})
    chat, _, _ = client.make_inference()
    return GeminiPlanner(chat)


def _lazy_provider(factory):
    """Keep provider initialization out of local navigation and decisions."""
    provider = None

    def invoke(*args, **kwargs):
        nonlocal provider
        if provider is None:
            provider = factory()
        return provider(*args, **kwargs)

    return invoke


class ReviewAgent:
    def __init__(self, *, planner=None, writer=None, limits=Limits(), mode="MOCK", mock_fault=None):
        if mode not in ("MOCK", "LIVE") or mode != settings().mode:
            raise ValueError("Choose matching explicit and environment provider modes")
        if mock_fault is not None and mode != "MOCK":
            raise ValueError("Fault injection requires MOCK")
        self.fault = DemoFault(mock_fault) if mock_fault is not None else None
        if (planner is not None or writer is not None) and mode != "MOCK":
            raise ValueError("Planner and writer injection require MOCK")
        self.writer = writer if writer is not None else (
            synthesis.MockWriter() if mode == "MOCK" else _lazy_provider(synthesis.live_writer))
        self.mode = mode
        self.limits = limits
        self.planner = planner if planner is not None else (
            _default_planner(mode) if mode == "MOCK" else _lazy_provider(lambda: _default_planner(mode)))
        self._human = None
        self.memory = memory.Memory(mode, self._guard)
        self.bindings = {flag: read_tools(mode, flag, self.memory.latest) for flag in (True, False)}
        graph = StateGraph(ReviewState)
        nodes = {"validate": self._validate, "plan": self._plan, "read": self._read,
                 "inspect": self._inspect, "retry": self._retry, "coverage": self._coverage,
                 "synthesize": self._synthesize, "answer_only": self._answer,
                 "preview": self._preview, "approval": self._approval,
                 "save_report": self._save_report, "terminal": self._terminal}
        routes = {"validate": ["plan", "clarify", "decline", "block"],
                  "plan": ["read", "retry", "coverage", "block"],
                  "read": ["inspect", "retry", "clarify", "insufficient", "block"],
                  "inspect": ["plan", "coverage", "block"],
                  "retry": ["read", "plan", "synthesize", "block"],
                  "coverage": ["synthesize", "insufficient", "block"],
                  "synthesize": ["answer_only", "preview", "block", "insufficient", "retry"],
                  "preview": ["approval", "block"],
                  "approval": ["save_report", "synthesize", "terminal", "block"]}
        for name, fn in nodes.items():
            graph.add_node(name, fn)
        for name in ("clarify", "decline", "block", "insufficient"):
            graph.add_node(name, self._halt)
            graph.add_edge(name, "terminal")
        graph.add_edge(START, "validate")
        for name, targets in routes.items():
            graph.add_conditional_edges(name, lambda s: s["route"], {t: t for t in targets})
        graph.add_edge("answer_only", "terminal")
        graph.add_edge("save_report", "terminal")
        graph.add_edge("terminal", END)
        self.graph = graph.compile(checkpointer=self.memory.saver)

    def close(self):
        self.memory.close()

    def _snapshot(self, config):
        snap = self.graph.get_state(config)
        if not snap.values:
            raise DecisionError("unknown_thread")
        return snap

    def show(self, thread_id):
        with self.memory.exclusive(), tracing_context(enabled=False):
            snap = self._snapshot(memory.config(thread_id, self.mode))
            return {**snap.values, "__interrupt__": snap.interrupts}

    def _invoke(self, value, *, config, durability="sync"):
        result = self.graph.invoke(value, config=config, durability=durability)
        try:
            recovery.audit(self.memory.root, result)
        except (OSError, ValueError):
            # An optional diagnostic failure must not turn a committed save into a retry.
            result["errors"] = result["errors"] + ["audit_unavailable"]
        return result

    def try_again(self, thread_id):
        if self.fault:
            raise DecisionError("disable_demo_fault")
        config = memory.config(thread_id, self.mode)
        with self.memory.exclusive(), tracing_context(enabled=False):
            snap = self._snapshot(config)
            if snap.next or snap.values.get("recovery_action") != "try_again":
                raise DecisionError("retry_unavailable")
            return self._invoke({"request": snap.values["request"], "thread_id": thread_id,
                                 "context_scope": snap.values["scope"], "context_date": snap.values["as_of"],
                                 "started": monotonic()}, config=config)

    def run(self, request: str, *, thread_id=None) -> ReviewState:
        thread_id = uuid4().hex if thread_id is None else thread_id
        config = memory.config(thread_id, self.mode)
        request = recovery.safe_request(request)
        with self.memory.exclusive(), tracing_context(enabled=False):
            if self.graph.get_state(config).next:
                raise DecisionError("decision_required")
            return self._invoke({"request": request, "thread_id": thread_id,
                                      "started": monotonic()}, config=config, durability="sync")

    def decide(self, action):
        try:
            decision = Decision.model_validate(action)
        except ValidationError:
            raise DecisionError("invalid_decision") from None
        config = memory.config(decision.thread_id, self.mode)
        with self.memory.exclusive(), tracing_context(enabled=False):
            snap = self._snapshot(config)
            s = snap.values
            if not decision.matches(s):
                raise DecisionError("stale_decision")
            if decision.action == "approve":
                receipt = self.memory.receipt(decision)
                if receipt:
                    if snap.next in (("save_report",), ("terminal",)):
                        # SQL committed but the process exited before the terminal checkpoint.
                        # Resume only the terminal edge, never re-run the business write.
                        self.graph.update_state(config, {
                            "status": "saved", "receipt": receipt, "approval_status": "approved",
                            "answer": "Already saved.", "started": monotonic(),
                        }, as_node="save_report")
                        return self._invoke(None, config=config, durability="sync")
                    return {**s, "status": "saved", "receipt": receipt,
                            "approval_status": "approved", "answer": "Already saved."}
                if (snap.next == ("save_report",) and s["approval_status"] == "approved"
                        and s["decision"] == decision.model_dump()
                        and memory.fingerprint(s) == decision.report_hash):
                    # A stopped process had checkpointed the decision but no receipt exists.
                    # Require the same explicit approval again and re-run the final guard.
                    self._human = decision
                    try:
                        self.graph.update_state(config, {
                            "started": monotonic() - s["active_ms"]/1000
                        }, as_node="approval")
                        return self._invoke(None, config=config, durability="sync")
                    finally:
                        self._human = None
            if (snap.next != ("approval",) or len(snap.interrupts) != 1
                    or s["approval_status"] != "pending" or s["mode"] != self.mode
                    or memory.fingerprint(s) != decision.report_hash
                    or any(snap.interrupts[0].value[k] != s[k] for k in
                           ("thread_id", "version", "report_hash", "draft", "structured_draft"))):
                raise DecisionError("no_pending_approval")
            if decision.action == "revise" and s["revisions"] >= self.limits.revisions:
                raise DecisionError("revision_limit")
            self._human = decision
            try:
                return self._invoke(Command(resume=decision.model_dump()),
                                         config=config, durability="sync")
            finally:
                self._human = None

    def _validate(self, state):
        task = parse(state["request"], state)
        if task.get("revision"):
            task = dict(route="clarify", answer="Request revisions from a pending review decision.")
        fresh = dict(mode=self.mode, errors=[], retries={}, selected_tools=[], results={}, facts={},
                     pending="", scope="", candidate="", as_of="", required=[], action={}, key="",
                     intent="", guidance=False, advice=False, enrollment=False, revision=False,
                     focus="", status="running", draft=None, structured_draft=None, synthesis_usage={}, report_hash=None, answer="",
                     approval_status="not_applicable", version=state.get("version", 0),
                     planner_turns=0, tool_calls=0, steps_left=self.limits.turns + self.limits.calls,
                     revisions=0, context_scope="", context_date="",
                     messages=state.get("messages", [])[-18:] +
                     [{"role": "user", "content": state["request"]}])
        fresh.update(task)
        fresh.update(mock_fault=self.fault.value if self.fault else None, outcome="", recovery_action=None,
                     review_id=uuid4().hex, source_hash="", decision=None, feedback=None, receipt=None)
        if fresh["intent"] == "report":
            try:
                fresh["source_hash"] = memory.source_hash(fresh["enrollment"])
            except (OSError, ValueError):
                fresh.update(_stop(fresh, "source_unavailable"))
        fresh["trace"] = _event({}, "validate", fresh["route"], state["started"],
                                scope=fresh["scope"], as_of=fresh["as_of"])
        return fresh

    def _remaining(self, state):
        return self.limits.active_seconds - (monotonic() - state["started"])

    def _call(self, state, fn):
        remaining = self._remaining(state)
        if remaining <= 0:
            raise LimitReached("active_time_limit")
        def scoped_call():
            with tracing_context(enabled=False):
                return fn()
        return _timed(scoped_call, min(self.limits.call_seconds, remaining))

    def _failure(self, state, exc, node, start):
        if isinstance(exc, LimitReached):
            code = "active_time_limit" if self._remaining(state) <= 0 else "call_timeout"
        elif isinstance(exc, (InvalidAction, ValidationError)):
            code = "invalid_action"
        elif isinstance(exc, EvidenceError):
            code = recovery.evidence_code(exc)
        else:
            code = "transient" if transient(exc) else "permanent_failure"
        key = state["key"] if node == "read" else "plan:" + str(len(state["results"]))
        route = "block"
        if classify(code) == Outcome.TRANSIENT and not state["retries"].get(key):
            route = "retry"
        elif code == "no_matches":
            route = "clarify"
        elif code in ("unknown", "ungrounded", "missing_history", "incomplete_source"):
            route = "insufficient"
        return {**_stop(state, code, route), "trace": _event(state, node, code, start, call=key, outcome=classify(code).value)}

    def _plan(self, state):
        if state["planner_turns"] >= self.limits.turns:
            return _stop(state, "planner_limit")
        start = monotonic()
        view = planner_view(state)
        tools = self.bindings[state["enrollment"]]
        allowed = {k.split(":")[0] for k in view["remaining"]}
        bindings = [tool for name, tool in tools.items() if name in allowed]
        update = {"planner_turns": state["planner_turns"] + 1, "steps_left": state["steps_left"] - 1}
        try:
            action = self._call(state, lambda: self.planner(view, bindings))
            if action is None:
                return {**update, "route": "coverage", "trace": _event(state, "plan", "finish", start)}
            key = checked_action(action, state, view, tools)
            if key == "duplicate":
                return {**update, **_stop(state, "no_progress"),
                        "trace": _event(state, "plan", "duplicate", start)}
            return {**update, "action": action.model_dump(), "key": key, "route": "read",
                    "selected_tools": state["selected_tools"] + [action.name],
                    "trace": _event(state, "plan", "selected", start, call=key)}
        except Exception as exc:
            return {**update, **self._failure(state, exc, "plan", start)}

    def _read(self, state):
        if state["tool_calls"] >= self.limits.calls:
            return _stop(state, "tool_limit")
        start = monotonic()
        action = state["action"]
        tool = self.bindings[state["enrollment"]][action["name"]]
        update = {"tool_calls": state["tool_calls"] + 1, "steps_left": state["steps_left"] - 1}
        try:
            def read():
                fault = state["mock_fault"]
                if action["name"] == DATA and fault == DemoFault.DATA_ONCE and DATA not in state["retries"]:
                    raise TimeoutError
                if action["name"] == GUIDANCE:
                    if fault == DemoFault.PINECONE:
                        raise TimeoutError
                    if fault == DemoFault.EMPTY:
                        raise EvidenceError("ungrounded")
                return tool.invoke(action["args"])
            output = self._call(state, read)
            payload, facts = inspect_result(state, output)
            key = state["key"]
            return {**update, "results": {**state["results"], key: payload},
                    "facts": {**state["facts"], key: facts}, "route": "inspect",
                    "trace": _event(state, "read", output.status, start, call=key, evidence=facts, outcome=classify(output.status).value)}
        except Exception as exc:
            return {**update, **self._failure(state, exc, "read", start)}

    def _inspect(self, state):
        start = monotonic()
        if self._remaining(state) <= 0:
            return _stop(state, "active_time_limit")
        gaps = planner_view(state)["remaining"]
        route = "plan" if gaps else "coverage"
        return {"route": route, "trace": _event(state, "inspect", route, start, missing=gaps)}

    def _retry(self, state):
        start = monotonic()
        key = state["trace"][-1]["call"]
        if self._remaining(state) <= self.limits.backoff:
            return _stop(state, "active_time_limit")
        sleep(self.limits.backoff)
        route = "plan" if key.startswith("plan:") else "synthesize" if key.startswith("writer:") else "read"
        return {"route": route, "retries": {**state["retries"], key: 1},
                "trace": _event(state, "retry", "once", start, call=key)}

    def _coverage(self, state):
        start = monotonic()
        if self._remaining(state) <= 0:
            return _stop(state, "active_time_limit")
        try:
            if not coverage(state):
                return _stop(state, "insufficient_evidence", "insufficient")
        except (KeyError, TypeError, ValueError):
            return _stop(state, "invalid_observation")
        return {"route": "synthesize", "trace": _event(state, "coverage", "pass", start)}

    def _synthesize(self, state):
        start = monotonic()
        context = dict(context_scope=state["scope"], context_date=state["as_of"])
        if state["intent"] != "report":
            try:
                answer = render(state)
            except (KeyError, TypeError, ValueError):
                return _stop(state, "invalid_observation")
            return dict(**context, answer=answer, route="answer_only",
                        trace=_event(state, "synthesize", "answer_only", start))
        key = "writer:" + str(state["revisions"])
        usage = {"mode": self.mode, "attempts": 0, "provider": "mock" if self.mode == "MOCK" else "mistral"}
        try:
            header, cards, facts = synthesis.prepare(state)
            payload = synthesis.packet(header, cards, facts)
            usage["attempts"] = 1 + state["retries"].get(key, 0)
            raw, tokens = self._call(state, lambda: self.writer(payload))
            if state["mock_fault"] == DemoFault.JSON:
                raw = "{"
            elif state["mock_fault"] == DemoFault.CITATION:
                raw["findings"][0]["chunk_id"] = "invalid"
            usage.update(tokens)
            report = synthesis.verify(raw, header, cards, facts)
            if state["feedback"]:
                # The manager chooses emphasis only. Revalidate the new supported summary.
                plan = synthesis.to_plan(report)
                plan["management_summary"] = synthesis.summaries(
                    report.findings[0], report.kpis)[int(state["feedback"] == "actions_first")]
                report = synthesis.verify(plan, header, cards, facts)
            return dict(**context, answer=synthesis.render_report(report), route="preview",
                        structured_draft=report.model_dump(), synthesis_usage=usage,
                        trace=_event(state, "synthesize", "validated", start,
                                     findings=len(report.findings), usage=usage))
        except EvidenceError as exc:
            code = recovery.evidence_code(exc)
        except ValidationError:
            code = "malformed_draft"
        except LimitReached:
            code = "active_time_limit" if self._remaining(state) <= 0 else "call_timeout"
        except Exception as exc:
            code = "transient" if transient(exc) else "synthesis_unavailable"
        route = "insufficient" if code in ("missing_support", "inconsistent_evidence") else "block"
        # Rebuild from clean evidence once. Never feed a rejected response back.
        if (classify(code) == Outcome.TRANSIENT or code == "unsupported_citation") and key not in state["retries"]:
            route = "retry"
        return {**_stop(state, code, route), "synthesis_usage": usage,
                "trace": _event(state, "synthesize", code, start, usage=usage, call=key, outcome=classify(code).value)}

    def _answer(self, state):
        return {"status": "answered"}

    def _preview(self, state):
        start = monotonic()
        try:
            if memory.source_hash(state["enrollment"]) != state["source_hash"]:
                return _stop(state, "inconsistent_evidence")
        except (OSError, ValueError):
            return _stop(state, "source_unavailable")
        version = state["version"] + 1
        draft = synthesis.preview_text(state["structured_draft"], state["feedback"])
        update = dict(status="preview", outcome=Outcome.SUCCESS.value, approval_status="pending", version=version, route="approval",
                      draft=draft, answer=draft, active_ms=(monotonic()-state["started"])*1000)
        update["report_hash"] = memory.fingerprint({**state, **update})
        if self._remaining(state) <= 0:
            return _stop(state, "active_time_limit")
        update["trace"] = _event(state, "preview", "pending", start, version=version)
        return update

    def _approval(self, state):
        choices = ["approve", "reject", "cancel"]
        if state["revisions"] < self.limits.revisions:
            choices.append("revise")
        value = interrupt({k: state[k] for k in (
            "thread_id", "scope", "as_of", "version", "report_hash", "structured_draft", "draft"
        )} | {"choices": choices, "feedback_options": ["actions_first", "progress_first", "shorter"]})
        start = monotonic()
        if self._human is None or self._human.model_dump() != value or not self._human.matches(state):
            return _stop(state, "invalid_approval")
        decision = self._human
        # Pause time is excluded from the active processing budget, including across restarts.
        update = dict(started=start-state["active_ms"]/1000, decision=value,
                      trace=_event(state, "approval", decision.action, start))
        if decision.action in {"reject", "cancel"}:
            status = "rejected" if decision.action == "reject" else "canceled"
            return dict(**update, status=status, approval_status=status, route="terminal",
                        answer=f"Report {status}. Nothing saved.", draft=None, structured_draft=None,
                        report_hash=None)
        if self._remaining(update) <= 0:
            return {**update, **_stop(state, "active_time_limit")}
        if decision.action == "revise":
            if state["revisions"] >= self.limits.revisions:
                return {**update, **_stop(state, "revision_limit")}
            return dict(**update, route="synthesize", revision=True, revisions=state["revisions"]+1,
                        feedback=decision.feedback, approval_status="not_applicable", status="running",
                        answer="", draft=None, structured_draft=None, report_hash=None)
        return dict(**update, approval_status="approved", route="save_report")

    def _guard(self, state, decision):
        if (self._human != decision or decision is None or decision.action != "approve"
                or state["decision"] != decision.model_dump() or state["status"] != "preview"
                or state["approval_status"] != "approved" or not decision.matches(state)
                or state["intent"] != "report" or not coverage(state)
                or memory.source_hash(state["enrollment"]) != state["source_hash"]):
            raise DecisionError("invalid_approval")
        synthesis.check_final(state)
        if self._remaining(state) <= 0:
            raise DecisionError("active_time_limit")

    def _save_report(self, state):
        start = monotonic()
        try:
            if self._human is None:
                raise DecisionError("no_authorization")
            receipt = self.memory._commit_approved(state, self._human)
        except Exception:
            return dict(status="blocked", approval_status="not_applicable", answer="Save blocked.",
                        errors=state["errors"] + ["save_blocked"], receipt=None,
                        draft=None, structured_draft=None, report_hash=None,
                        trace=_event(state, "save_report", "blocked", start))
        return dict(status="saved", receipt=receipt, answer="Approved report saved locally.",
                    trace=_event(state, "save_report", "saved", start))

    def _halt(self, state):
        route = state["route"]
        answer = (state["answer"] if route in {"clarify", "decline"} else "") or {
            "clarify": "No matching study or candidate. Check the identifiers.",
            "decline": "Only read-only reviews are supported.",
            "insufficient": "Evidence is incomplete or unknown. No report was drafted.",
            "block": "Review stopped. No report was drafted."}[route]
        if set(state["errors"]) & {"missing_support", "ungrounded", "invalid_citation"}:
            answer = "Verified guidance is unavailable for this action. No report was drafted."
        if route in {"block", "insufficient"}:
            if state["key"].startswith(GUIDANCE + ":") and state["trace"][-1]["node"] == "read":
                answer = "Verified guidance is unavailable. No report was drafted."
            limitation = recovery.limitation(state)
            if limitation:
                answer += "\n" + limitation
            partial = recovery.partial(state)
            if partial:
                answer += "\n" + partial
            answer += "\nSaving disabled. Resolve the limitation and try again."
        return {"status": {"clarify": "clarification", "decline": "declined",
                           "insufficient": "insufficient", "block": "blocked"}[route],
                "answer": answer, "approval_status": "not_applicable",
                "draft": None, "structured_draft": None, "report_hash": None}

    def _terminal(self, state):
        update = {}
        if state["status"] not in {"saved", "rejected", "canceled"} and self._remaining(state) <= 0 and "active_time_limit" not in state["errors"]:
            update.update(status="blocked", draft=None, structured_draft=None, report_hash=None, approval_status="not_applicable",
                          answer="Review time expired.", errors=state["errors"] + ["active_time_limit"])
        status = update.get("status", state["status"])
        summary = update.get("answer", state["answer"])[:350]
        failed = status in {"blocked", "insufficient"}
        errors = update.get("errors", state["errors"])
        outcome = classify(errors[-1] if errors and (failed or status == "clarification") else status)
        return {**update, "route": "end", "outcome": outcome.value,
                "recovery_action": "try_again" if failed else None, "active_ms": round((monotonic()-state["started"])*1000, 2),
                "trace": _event(state, "terminal", status, monotonic()),
                "messages": state["messages"] + [{"role": "assistant", "content": summary}]}
