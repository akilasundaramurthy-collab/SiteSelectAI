"""Single synthetic LIVE workflow with a real terminal approval gate."""
import logging
import os
import sys
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Lock

from freeze_revised import verify
from freeze_review import ROOT

sys.path.insert(0, str(ROOT/"src"))
OUT = sys.stdout


def show(*parts):
    print(*parts, file=OUT, flush=True)


def check(ok, message):
    if not ok:
        raise SystemExit(message)


def cap(fn, maximum):
    lock = Lock()

    def limited(*args, **kwargs):
        nonlocal maximum
        with lock:
            if maximum <= 0:
                raise ValueError("attempt cap reached")
            maximum -= 1
        return fn(*args, **kwargs)
    return limited


def workflow(mode, ask):
    from siteselect.agent import ReviewAgent, Limits
    from siteselect import guidance, synthesis
    from siteselect.planning import GUIDANCE, HISTORY

    with closing(ReviewAgent(mode=mode, limits=Limits(turns=6, calls=6))) as agent:
        check(agent.memory.count()==0, "Expected an empty test database.")
        agent.planner = cap(agent.planner, 6)
        agent.writer = cap(agent.writer, 1)
        lookup = agent.bindings[False][GUIDANCE]
        lookup.func = cap(lookup.func, 2)
        s = agent.run("Draft a follow-up report for STU-004.")
        show(mode, "review", s["status"], "tools", s["selected_tools"], "errors", s["errors"])
        check(s["status"]=="preview" and s["approval_status"]=="pending" and
              len(s.get("__interrupt__",()))==1 and agent.memory.count()==0,
              "Stopped before approval. No second run.")
        hits = [v for k,v in s["results"].items() if k.startswith(GUIDANCE+":")]
        check(len(hits)==2 and all(v["mode"]==mode and v["namespace"]==guidance.NAMESPACE and
              v["status"]=="grounded" and v["evidence"] for v in hits), "Retrieval unverified.")
        check(s["synthesis_usage"]["provider"]==("mistral" if mode=="LIVE" else "mock") and
              s["synthesis_usage"]["attempts"]==1 and not s["retries"], "Check writer or retry.")
        synthesis.check_final(s)
        offer=s["__interrupt__"][0].value
        check(all(offer[k]==s[k] for k in offer if k in s), "Preview mismatch.")
        show("Grounded sections", [[x["chunk_id"] for x in v["evidence"]] for v in hits])
        show("Validated writer", s["synthesis_usage"]["provider"], "approved rows", 0)
        show(s["draft"])
        token={k:offer[k] for k in ("thread_id","version","report_hash")}
        show("Draft SHA-256",token["report_hash"])
        answer=ask()
        if answer!="APPROVE":
            canceled=agent.decide(dict(**token,action="cancel"))
            check(canceled["status"]=="canceled" and agent.memory.count()==0,"Check cancellation.")
            show("Canceled. Zero approved rows. History test skipped.")
            return
        saved=agent.decide(dict(**token,action="approve"))
        check(saved["status"]=="saved" and agent.memory.count()==1,"Save unverified. Do not retry.")
        receipt=saved["receipt"]
        show("SQLite saved one approved row",receipt["report_id"],receipt["reviewed_at"])

    with closing(ReviewAgent(mode=mode, limits=Limits(turns=1,calls=1))) as agent:
        agent.planner=cap(agent.planner,1)
        agent.writer=cap(agent.writer,0)
        row=agent.memory.approved_record(receipt["report_id"])
        check(row and row["rendered"]==s["draft"] and row["report_hash"]==token["report_hash"]
              and row["version"]==token["version"] and agent.memory.count()==1,
              "Reopened SQLite did not match the approved version.")
        show("Reopened SQLite. Exact draft and hash verified.")
        other=agent.run("Compare STU-004 with last week.")
        show("History",other["status"],other["selected_tools"],other["errors"])
        check(other["status"]=="answered" and other["thread_id"]!=s["thread_id"] and
              other["selected_tools"]==[HISTORY] and agent.memory.count()==1,
              "History unverified. The saved row remains local.")
        history=other["results"][HISTORY]
        previous=history["approved"]
        check(previous and all(previous[k]==v and v in other["answer"] for k,v in receipt.items())
              and history["changes"]==s["results"][HISTORY]["changes"],
              "Cross-thread receipt or snapshot mismatch.")
        show(other["answer"])
        show("PASS",mode,"new thread verified the same receipt and raw change. Approved rows 1.")


def main():
    check(sys.argv[1:]==["--authorize-live-once"] and os.getenv("PROVIDER_MODE")=="LIVE"
          and sys.stdin.isatty(), "Requires LIVE, --authorize-live-once and an interactive Terminal.")
    verify()
    from siteselect.config import settings
    from siteselect.guidance import plan_for, NAMESPACE
    from siteselect.providers import validate_identifiers
    os.environ["RUNTIME_DIR"]="artifacts/live-review-once"
    cfg=settings()
    missing=[k for k in ("GEMINI_API_KEY","MISTRAL_API_KEY","PINECONE_API_KEY")
             if not os.getenv(k,"").strip()]
    check(not missing,"Missing environment names: "+", ".join(missing))
    validate_identifiers(cfg)
    plan_for(cfg)
    check(cfg.synthesis and cfg.planner,"Missing chat model ID.")
    check(not cfg.runtime.exists(),"Test directory exists. Stopped to prevent repeat spending.")
    cfg.runtime.mkdir(mode=0o700,exist_ok=False)
    show("LIVE",cfg.planner,cfg.embedding,cfg.synthesis,NAMESPACE)
    show("Private local directory",os.environ["RUNTIME_DIR"])

    def ask():
        show("Type APPROVE to save this exact report locally and check history. Enter cancels.")
        return input()

    workflow("LIVE",ask)


if __name__=="__main__":
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull,"w") as sink,redirect_stdout(sink),redirect_stderr(sink):
            main()
    except (KeyboardInterrupt,EOFError):
        raise SystemExit("Interrupted. Check the last displayed stage before any further action.") from None
    except Exception:
        raise SystemExit("Stopped. Provider details suppressed. Check the last displayed stage. Do not rerun.") from None
