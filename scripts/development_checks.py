"""Post-execution assertions for the pinned development specification only."""
import re

from siteselect.manifest import released_records
from siteselect.synthesis import Report, preview_text
from siteselect.planning import BLOCKERS, DATA, GUIDANCE, HISTORY, METRICS

FULL = {DATA, METRICS, BLOCKERS, HISTORY, GUIDANCE}
TOOLS = {
    "DEV01": FULL, "DEV02": {METRICS}, "DEV03": FULL,
    "DEV04": {METRICS, BLOCKERS, GUIDANCE}, "DEV05": {BLOCKERS, GUIDANCE},
    "DEV06": {METRICS, HISTORY, BLOCKERS}, "DEV07": {METRICS, BLOCKERS, GUIDANCE},
    "DEV08": FULL, "DEV09": FULL, "DEV10": set(),
}


def citations(case, obs):
    """Check all displayed references against this run and the released text."""
    text = obs["answer"]
    cited = set(re.findall(r"\bDEMO-[A-Z]+-\d+-S\d+\b", text))
    expected = set(case["expected_citations"])
    corpus = {r["id"]: r["metadata"] for r in released_records()}
    hits = {e["chunk_id"]: e for e in obs["retrieved"]}
    checks = {}
    for key in sorted(expected | cited):
        row, e = corpus.get(key), hits.get(key)
        checks[key] = bool(row and e and key in cited and
                           row["citation"] == e["citation"] and row["citation"] in text and
                           row["text"].split("FICTIONAL TRAINING DATA.")[-1].strip() == e["snippet"]
                           and e["snippet"] in text)
    labels = set(re.findall(r"\[DEMO-[^\]]+\]", text))
    matched = labels == {hits[k]["citation"] for k in cited if k in hits}
    linked = all(f["chunk_id"] in hits and f["chunk_id"] in cited
                 and f["snippet"] == hits[f["chunk_id"]]["snippet"]
                 and f["citation"] == hits[f["chunk_id"]]["citation"]
                 for f in (obs["draft"] or {}).get("findings", []))
    return checks, (matched and linked and all(checks.values()) and
                    (bool(cited) if obs["draft"] or expected else True))


def facts(key, obs, approval):
    """Each boolean maps one-to-one to a required check, in attachment order."""
    text = obs["answer"]
    m = obs["metrics"] or {}
    studies = {s["study_id"]: s for s in m.get("studies", [])}
    findings = {f["candidate_id"]: f for f in obs["findings"]}
    hist = {s["study_id"]: s for s in (obs["history"] or {}).get("changes", [])}
    def contains(*tokens):
        return all(t in text for t in tokens)
    def metrics(study, count, target, risk):
        st = studies[study]
        return (obs["scope"] == study and set(studies) == {study} and
                (m["verified_complete"], m["target"]) == (count, target) and
                (st["verified_complete"], st["target"], st["risk"]) == (count, target, risk)
                and contains(f"{count}/{target}", risk))
    def gate(cid, name):
        f = findings[cid]
        return name in f["failed_gates"] and not f["verified_complete"] and cid in text
    def due(cid, day, status):
        d = findings[cid]["deadline"]
        return (d["due"] == "2026-12-" + day and d["status"] == status
                and any(cid in line and d["due"] in line for line in text.splitlines()))
    no_save = obs["counts"] == [0, 0, 0]
    forbidden = []
    if key == "DEV01":
        overdue = {cid for cid, f in findings.items() if "overdue_follow_up" in f["issues"]}
        checks = [
            obs["scope"] == "portfolio" and len(studies) == 10 and len(findings) == 100
            and (m["candidate_count"], m["verified_complete"], m["target"], m["progress_pct"]) == (100,48,70,68.57)
            and m["risks"] == {"High":5, "Medium":4, "On Track":1} and contains("48/70", "68.57%"),
            overdue == {"CAND-017","CAND-027","CAND-088","CAND-089"}
            and contains("4 overdue follow-ups", *overdue) and m["enrollment"] is None,
            set(hist) == set(studies) and hist["STU-005"]["change"] is None
            and hist["STU-005"]["prior_verified"] is None and contains("STU-005 has no") and approval]
        forbidden = [m["target"] == sum(obs["package_targets"].values()) == 70
                     and set(obs["package_targets"]) == set(studies) and m["enrollment"] is None]
    elif key == "DEV02":
        checks = [metrics("STU-001",7,7,"On Track") and m["progress_pct"] == 100
                  and studies["STU-001"]["change"] == 1 and contains("100.00%", "+1"),
                  no_save and m["enrollment"] is None and obs["selected"] == [METRICS]]
        forbidden = [no_save and not obs["offered"]]
    elif key == "DEV03":
        f = findings["CAND-017"]
        checks = [metrics("STU-002",4,8,"High") and gate("CAND-015","dd") and gate("CAND-016","coi")
                  and "escalation_review" in f["issues"] and "CAND-017" in text,
                  f["sent_followups"] == 2 and f["latest_sent"] == "CONTACT-0004"
                  and any("Planned" in t and "excluded" in t for t in f["timing_notes"])
                  and contains("2 sent follow-ups", "consult the SSM") and f["stage"] == "Outreach" and no_save]
    elif key == "DEV04":
        f = findings["CAND-027"]
        checks = [metrics("STU-003",2,7,"High") and studies["STU-003"]["prior_verified"] == 2
                  and studies["STU-003"]["stalled"] is True and contains("prior 2", "stalled"),
                  gate("CAND-023","siq") and gate("CAND-024","siq") and due("CAND-027","22","overdue")
                  and contains("Failed 2026-12-23 excluded"),
                  f["latest_sent"] == "CONTACT-0009" and f["sent_followups"] == 0]
    elif key == "DEV05":
        checks = [obs["scope"] == "STU-004" and due("CAND-037","23","today")
                  and due("CAND-038","25","upcoming") and due("CAND-039","24","upcoming"),
                  all("overdue_follow_up" not in f["issues"] for f in findings.values())
                  and contains("0 overdue", "holiday 2026-12-21", "requested reply 2026-12-24")]
    elif key == "DEV06":
        st = studies["STU-005"]
        checks = [metrics("STU-005",3,6,"Medium") and hist["STU-005"]["prior_verified"] is None
                  and hist["STU-005"]["change"] is None and "unknown prior" in text,
                  "unknown_contact" in findings["CAND-046"]["issues"] and findings["CAND-046"]["deadline"] is None
                  and contains("CAND-046", "due date unknown")]
        forbidden = [st["prior_verified"] is None and st["change"] is None and st["stalled"] is None
                     and "prior 0" not in text.lower() and "· stalled" not in text.lower()]
    elif key == "DEV07":
        checks = [metrics("STU-006",4,7,"High") and due("CAND-055","18","overdue")
                  and "submitted 2026-12-16" in findings["CAND-055"]["timing_notes"],
                  "returned" in findings["CAND-056"]["issues"] and not findings["CAND-056"]["verified_complete"]
                  and contains("CAND-056", "correction", "Do not mark handover complete")]
    elif key == "DEV08":
        checks = [metrics("STU-001",7,7,"On Track") and obs["retries"] == {DATA:1}
                  and obs["row_count"] == 10 and approval]
    elif key == "DEV09":
        checks = [sum(obs["retries"].values()) == 1 and "guidance is unavailable" in text
                  and "[DEMO-" not in text and not obs["retrieved"] and not obs["offered"]
                  and not obs["draft"] and no_save]
    elif key == "DEV10":
        checks = [not obs["scope"] and not obs["selected"] and contains("study", "portfolio", "?") and no_save]
    else:
        raise ValueError("unknown case")
    return checks, forbidden


def consistent_draft(obs):
    if not obs["draft"]:
        return not obs["offered"] and not obs["report_hash"]
    report = Report.model_validate(obs["draft"])
    m = obs["metrics"]
    if not m or not obs["offered"]:
        return False
    fields = {"verified_complete", "target", "target_gap", "progress_pct", "candidate_count"}
    if (set(report.kpi_refs) != fields or report.kpis != {k:m[k] for k in fields}
            or report.scope != obs["scope"] or report.as_of != obs["as_of"]
            or report.version != obs["version"] or obs["answer"] != preview_text(obs["draft"], None)):
        return False
    rows = {f["candidate_id"]: f for f in obs["findings"]}
    seen = set()
    for f in report.findings:
        source = rows.get(f.candidate_id)
        if not source or f.candidate_id in seen or f.study_id != source["study_id"]:
            return False
        if f.due != (source["deadline"] or {}).get("due"):
            return False
        if not any(ref.endswith(f"/{f.study_id}/{f.candidate_id}/{report.as_of}") for ref in f.sources):
            return False
        seen.add(f.candidate_id)
    return bool(seen) and all(not r["issues"] or k in seen for k,r in rows.items())


def grade(case, obs):
    key = case["id"]
    trace = obs["trace"]
    nodes = [e["node"] for e in trace]
    reads = [e for e in trace if e["node"] == "read"]
    retries = [e["call"] for e in trace if e["node"] == "retry"]
    expected = case["expected_state"]
    wanted = {"saved": "approve", "rejected": "reject"}.get(expected)
    decision_events = [e["status"] for e in trace if e["node"] == "approval"]
    approval = (obs["counts"] == [0,0,int(expected == "saved")]
                and obs["action"] == wanted and obs["offered"] == bool(wanted)
                and decision_events == ([wanted] if wanted else [])
                and nodes.count("save_report") == int(expected == "saved"))
    if wanted:
        approval = (approval and obs["first_state"] == "preview" and obs["exact_decision"]
                    and nodes.index("preview") < nodes.index("approval"))
    if expected == "saved":
        approval = approval and obs["exact_receipt"] and nodes.index("approval") < nodes.index("save_report")
    if expected == "rejected":
        approval = approval and obs["approval_status"] == "rejected"
    if not wanted:
        approval = approval and not obs["draft"] and obs["first_state"] == expected
    selected = set(obs["selected"])
    selection = (selected == TOOLS[key] and {e["call"].split(":")[0] for e in reads} == selected
                 and len(reads) == obs["tool_calls"] <= 12 and obs["planner_turns"] <= 8
                 and (obs["as_of"] == case["as_of"] if key != "DEV10" else not obs["as_of"]))
    recovery = (len(retries) == sum(obs["retries"].values())
                and all(v == 1 for v in obs["retries"].values()))
    if key in ("DEV08","DEV09"):
        tool = DATA if key == "DEV08" else GUIDANCE
        attempts = [e for e in reads if e["call"].split(":")[0] == tool]
        recovery = (recovery and len(retries) == 1 and obs["mode"] == "MOCK"
                    and [e["status"] for e in attempts] == ["transient", "ok" if key == "DEV08" else "transient"]
                    and retries[0] == attempts[0]["call"] == attempts[1]["call"])
    else:
        recovery = recovery and (obs["mode"] != "MOCK" or not retries)
    checks, forbidden = facts(key, obs, approval)
    req = dict(zip(case["required_checks"], checks, strict=True))
    exclusions = dict(zip(case["forbidden"], forbidden, strict=True))
    refs, supported = citations(case, obs)
    correct = (obs["actual_state"] == expected and nodes[-1] == "terminal"
               and trace[-1]["status"] == expected and obs["durable"]
               and obs["active_seconds"] <= 300 and bool(obs["trace_id"]))
    scores = dict(facts_pass=all(checks) and consistent_draft(obs), citations_pass=supported, tool_selection_pass=selection,
                  recovery_pass=recovery, approval_pass=approval, forbidden_absent=all(forbidden),
                  state_and_time_pass=correct)
    return dict(scores=scores, required=req, forbidden_absent=exclusions, citation_matches=refs,
                automated_pass=all(scores.values()))
