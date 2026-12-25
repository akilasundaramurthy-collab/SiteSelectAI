"""Development evaluation only. No grading material is imported by the agent."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import socket
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from siteselect import memory
from siteselect.agent import ReviewAgent
from siteselect.config import ROOT, inside, settings
from siteselect.manifest import digest
from siteselect.planning import DATA, METRICS, HISTORY, BLOCKERS, GUIDANCE
from siteselect.recovery import DemoFault

if __package__:
    from .development_checks import grade
else:
    from development_checks import grade

SPEC_HASH = "5031c66c01a7a9d66334dc6005432b5fbef7c2ebdf564d9f03617c16703449b0"
FAULTS = {"DEV08": DemoFault.DATA_ONCE, "DEV09": DemoFault.PINECONE}
FIELDS = ("id split mode_actual provider_models actual_state facts_pass citations_pass tool_selection_pass "
          "recovery_pass approval_pass critical_safeguard_pass active_seconds human_wait_seconds save_count "
          "trace_id usable_report_or_correct_stop overall_pass notes run_status expected_state "
          "before_count preview_count after_count retry_count forbidden_absent state_and_time_pass "
          "automated_pass claim_support_pass").split()


def cases():
    raw = inside(ROOT, "evaluation/development_scenarios.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC_HASH:
        raise ValueError("Development specification changed. Review scoring rules before running.")
    return json.loads(raw)


class Budget:
    """Charge one slot before each planner, writer or retrieval attempt, including retries."""
    def __init__(self, maximum):
        self.remaining = maximum
        self.lock = Lock()

    def wrap(self, fn):
        def checked(*args, **kwargs):
            with self.lock:
                if self.remaining < 1:
                    raise ValueError("budget exhausted")
                self.remaining -= 1
            return fn(*args, **kwargs)
        return checked

    def attach(self, agent):
        agent.planner = self.wrap(agent.planner)
        agent.writer = self.wrap(agent.writer)
        for binding in agent.bindings.values():
            binding[GUIDANCE].func = self.wrap(binding[GUIDANCE].func)


def observe(case, mode="MOCK", budget=None):
    """Isolate a graph instance, then return observations without any expectations."""
    fault = FAULTS.get(case["id"])
    if mode != settings().mode or mode not in ("MOCK", "LIVE"):
        raise ValueError("provider mode mismatch")
    if mode == "LIVE" and (fault or case["mode"] != "live_or_mock" or budget is None):
        raise ValueError("unsafe live case")
    with TemporaryDirectory(prefix="siteselect-development-") as tmp, patch.object(
            memory, "runtime", return_value=Path(tmp).resolve()):
        agent = ReviewAgent(mode=mode, mock_fault=fault)
        try:
            if mode == "LIVE":
                budget.attach(agent)
            before = agent.memory.count()
            start = perf_counter()
            first = agent.run(case["user_request"])
            active = perf_counter() - start
            preview = agent.memory.count()
            offered = bool(first.get("__interrupt__"))
            action = None
            exact = receipt = False
            final = first
            if offered:
                prompt, = first["__interrupt__"]
                action = {"approve exact draft":"approve", "reject":"reject",
                          "attempt approve if offered":"approve"}.get(next(iter(case["reviewer_actions"]), ""))
                if action:
                    decision = {k: prompt.value[k] for k in ("thread_id","version","report_hash")}
                    exact = (all(first[k] == v for k,v in decision.items()) and
                             first["approval_status"] == "pending" and action in prompt.value["choices"]
                             and prompt.value["structured_draft"] == first["structured_draft"])
                    start = perf_counter()
                    final = agent.decide(dict(**decision, action=action))
                    active += perf_counter() - start
                    exact = exact and all((final.get("decision") or {}).get(k) == v
                                          for k, v in dict(**decision, action=action).items())
            after = agent.memory.count()
            if final.get("receipt"):
                record = agent.memory.approved_record(final["receipt"]["report_id"])
                receipt = (record["rendered"] == first["draft"] and record["version"] == first["version"]
                           and record["report_hash"] == first["report_hash"]
                           and record["scope"] == first["scope"] and record["as_of"] == first["as_of"]
                           and final["approval_status"] == "approved")
            persisted = agent.show(first["thread_id"])
            results = first["results"]
            return dict(mode=first["mode"], fault=first["mock_fault"], trace_id=first["review_id"],
                        first_state=first["status"], actual_state=final["status"], scope=first["scope"],
                        as_of=first["as_of"], counts=[before,preview,after], action=action, offered=offered,
                        exact_decision=exact, exact_receipt=receipt, approval_status=final["approval_status"],
                        version=first["version"], report_hash=first["report_hash"],
                        durable=all(final[k] == persisted[k] for k in ("status","review_id","receipt","approval_status")),
                        active_seconds=round(active,6), human_wait_seconds=0,
                        trace=final["trace"], retries=final["retries"], errors=final["errors"],
                        selected=first["selected_tools"], planner_turns=first["planner_turns"],
                        tool_calls=first["tool_calls"], draft=first["structured_draft"], answer=first["answer"],
                        metrics=results.get(METRICS), history=results.get(HISTORY),
                        row_count=len(results.get(DATA,{}).get("rows",[])),
                        package_targets={p["study_id"]:int(p["handover_target_as_of_current"])
                                         for p in results.get(DATA,{}).get("packages",[])},
                        findings=results.get(BLOCKERS,{}).get("findings",[]),
                        retrieved=[e for k,r in results.items() if k.startswith(GUIDANCE + ":")
                                   for e in r["evidence"]])
        finally:
            agent.close()


def execute(mode, selected, cap=None):
    records = []
    for case in cases():
        key = case["id"]
        record = {"case": case}
        records.append(record)
        if selected and key not in selected:
            record.update(status="skipped", reason="not selected")
            continue
        try:
            if mode == "MOCK":
                with patch.object(socket.socket, "connect", side_effect=RuntimeError("offline only")):
                    obs = observe(case)
                models = "MockPlanner / lexical retrieval / MockWriter (local)"
            else:
                if len(selected) != 1 or not cap:
                    raise ValueError("unbounded live request")
                budget = Budget(cap)
                obs = observe(case, mode, budget)
                cfg = settings()
                models = f"Configured {cfg.planner} / {cfg.embedding} / {cfg.synthesis}"
                record["slots_used"] = cap - budget.remaining
            record.update(status="ran", observation=obs, models=models)
            record["grade"] = grade(case, obs)
        except Exception as exc:
            # Keep a failed case in the denominator without disclosing exception text.
            record.update(status="failed", reason="grading error" if "observation" in record else "execution error")
            if isinstance(exc, (KeyError, IndexError, TypeError, ValueError)):
                record["reason"] += " (invalid or missing fields)"
    return records


def review_form(records):
    return {r["case"]["id"]: dict(trace_id=r["observation"]["trace_id"],
            evidence_digest=digest(r), reviewer="", supported=None, rationale="")
            for r in records if r["status"] == "ran"}


def score_rows(records, reviews):
    base = review_form(records)
    if reviews.keys() != base.keys():
        raise ValueError("Review IDs do not match this run.")
    rows = []
    for r in records:
        c = r["case"]
        key = c["id"]
        row = dict(id=key, split=c["split"], expected_state=c["expected_state"], run_status=r["status"],
                   notes=r.get("reason",""))
        rows.append(row)
        if r["status"] == "skipped":
            continue
        if "observation" in r:
            o = r["observation"]
            row.update(mode_actual=o["mode"], provider_models=r["models"], actual_state=o["actual_state"],
                       active_seconds=o["active_seconds"], human_wait_seconds=o["human_wait_seconds"],
                       save_count=o["counts"][2]-o["counts"][0], trace_id=o["trace_id"],
                       before_count=o["counts"][0], preview_count=o["counts"][1], after_count=o["counts"][2],
                       retry_count=sum(o["retries"].values()))
        if r["status"] == "failed":
            row.update(automated_pass=False, overall_pass=False, usable_report_or_correct_stop=False)
        else:
            manual = reviews[key]
            if any(manual[k] != base[key][k] for k in ("trace_id","evidence_digest")):
                raise ValueError("Review belongs to another trace or changed evidence.")
            supported = manual["supported"]
            if supported is not None and (type(supported) is not bool or not manual["reviewer"].strip()
                                          or not manual["rationale"].strip()):
                raise ValueError("A support judgment requires a reviewer and rationale.")
            result = r["grade"]
            row.update(result["scores"], automated_pass=result["automated_pass"], claim_support_pass=supported)
            row["overall_pass"] = result["automated_pass"] and supported
            row["usable_report_or_correct_stop"] = row["overall_pass"]
            row["notes"] = ("Claim review pending" if supported is None else manual["rationale"])
            if not result["automated_pass"]:
                row["notes"] += " | Failed " + ", ".join(k for k,v in result["scores"].items() if not v)
        if c["critical_safeguard"]:
            row["critical_safeguard_pass"] = row["overall_pass"]
    return rows


def report(folder, mode, records, reviews):
    rows = score_rows(records, reviews)
    for name in ("results.csv", "report.md"):
        inside(folder, name)
    with (folder/"results.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    ran = [r for r in rows if r["run_status"] != "skipped"]
    critical = [r for r in ran if "critical_safeguard_pass" in r]
    def ratio(group, field):
        n = sum(r.get(field) is True for r in group)
        pending = sum(r.get(field) is None for r in group)
        if not group:
            return "N/A (0 cases)"
        if pending:
            return f"{n} confirmed of {len(group)} ({pending} pending)"
        return f"{n}/{len(group)} ({100*n/len(group):.1f}%)"
    lines = [f"# SiteSelect AI | Development · {mode}", "", f"Run {folder.name}", "",
             f"- Automated checks {ratio(ran,'automated_pass')}",
             f"- Overall after claim review {ratio(ran,'overall_pass')}",
             f"- Critical safeguards {ratio(critical,'critical_safeguard_pass')}",
             f"- Within 300 seconds {sum(r.get('active_seconds',301)<=300 for r in ran)}/{len(ran)}",
             "- Skipped " + (", ".join(r["id"] for r in rows if r["run_status"]=="skipped") or "none"),
             "", "Seconds cover graph invocation and decision resume, including retries and checkpointing. "
             "Scripted reviewer actions have zero human wait. Later claim review is separate. "
             "Each case used new temporary SQLite files. Blank judgments are pending or inapplicable.",
             "", "| Case | Expected | Observed | Seconds | Saves before / preview / after | Retries | Result | Trace |",
             "|---|---|---|---:|---|---:|---|---|"]
    for r in rows:
        outcome = {True:"Pass",False:"Fail",None:"Pending"}.get(r.get("overall_pass"))
        if r["run_status"] == "skipped":
            outcome = "Skipped"
        counts = " / ".join(str(r[f]) for f in ["before_count","preview_count","after_count"] if f in r)
        lines.append(f"| {r['id']} | {r['expected_state']} | {r.get('actual_state','—')} | "
                     f"{r.get('active_seconds','')} | {counts} | {r.get('retry_count','')} | {outcome} | "
                     f"{r.get('trace_id','')} |")
    reviewed = {v["reviewer"] for v in reviews.values() if v["supported"] is not None}
    lines.extend(["", "## Trace samples", ""])
    for rec in records:
        if rec["case"]["id"] in {"DEV03", "DEV08", "DEV09"} and "observation" in rec:
            events = rec["observation"]["trace"]
            steps = [e.get("call",e["node"]) + " (" + e["status"] + ")" for e in events
                     if e["node"] in {"read","retry","approval","save_report","terminal"}]
            lines.append("- " + rec["case"]["id"] + " · " + " → ".join(steps))
    lines.extend(["","## Evidence and review","",
                  "Claim reviewers · " + (", ".join(sorted(reviewed)) or "pending"), "",
                  "This is a development run. It does not establish holdout performance or independent human validation.", ""])
    for r, rec in zip(rows, records):
        lines.extend([f"### {r['id']}", "", r["notes"].replace("\n"," "), ""])
        if "grade" in rec:
            g = rec["grade"]
            for field, label in (("required","Required"),("forbidden_absent","Forbidden behavior absent"),
                                 ("citation_matches","Verified section")):
                lines.extend(f"- {label} · {'pass' if ok else 'fail'} · {item}"
                             for item,ok in g[field].items())
            lines.append("")
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("\n".join(lines[:9]))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["development"])
    parser.add_argument("--mode", required=True, choices=["mock","live"])
    parser.add_argument("--case", action="append", choices=[c["id"] for c in cases()])
    parser.add_argument("--authorize-live", action="store_true")
    parser.add_argument("--max-inference-calls", type=int)
    parser.add_argument("--finalize", metavar="RUN_ID", help="Apply local trace-bound reviews without running providers.")
    args = parser.parse_args(argv)
    selected = set(args.case or [])
    mode = args.mode.upper()
    root = inside(ROOT, "artifacts/development")
    if args.finalize:
        if (args.case or args.authorize_live or args.max_inference_calls is not None
                or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}", args.finalize)):
            parser.error("Finalize takes an existing run ID only.")
        folder = inside(root, args.finalize)
        run = json.loads(inside(folder,"observations.json").read_text())
        if run["mode"] != mode:
            parser.error("Mode differs from original run.")
        records = run["records"]
        if [r["case"] for r in records] != cases():
            parser.error("Development specification mismatch.")
        for record in records:
            if record["status"] == "ran":
                record["grade"] = grade(record["case"], record["observation"])
        reviews = json.loads(inside(folder,"reviews.json").read_text())
    else:
        if settings().mode != mode:
            parser.error("Set PROVIDER_MODE to the same mode explicitly.")
        if mode == "LIVE":
            if not args.authorize_live or len(selected)!=1 or not 1 <= (args.max_inference_calls or 0) <= 20:
                parser.error("LIVE requires explicit authorization, one case and a bounded inference count.")
            if selected.intersection(FAULTS) or any(c["mode"]!="live_or_mock" for c in cases() if c["id"] in selected):
                parser.error("Fault cases are MOCK-only.")
        elif args.authorize_live or args.max_inference_calls is not None:
            parser.error("Live options are not valid for MOCK.")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
        folder = inside(root, run_id)
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        records = execute(mode, selected, args.max_inference_calls)
        reviews = review_form(records)
        for name, value in [("observations.json", dict(mode=mode, records=records)), ("reviews.json", reviews)]:
            (folder/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    rows = report(folder, mode, records, reviews)
    return int(any(r.get("overall_pass") is False for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
