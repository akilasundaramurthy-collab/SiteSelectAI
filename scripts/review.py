"""Offline review CLI. A new thread is created unless --thread is supplied."""
import argparse
import json

from siteselect.agent import ReviewAgent
from siteselect.recovery import DemoFault
from siteselect.memory import DecisionError


def display(state, before, after):
    keys = ("mode", "mock_fault", "review_id", "outcome", "recovery_action", "thread_id", "status", "answer", "selected_tools", "approval_status",
            "version", "report_hash", "receipt", "planner_turns", "tool_calls", "synthesis_usage",
            "errors", "retries", "trace", "active_ms")
    result = {k: state.get(k) for k in keys}
    result.update(reports_before=before, reports_after=after)
    if state.get("__interrupt__"):
        prompt = state["__interrupt__"][0].value
        result.update(choices=prompt["choices"], feedback_options=prompt["feedback_options"],
                      structured_draft=prompt["structured_draft"])
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", nargs="*")
    parser.add_argument("--thread")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--diagram", action="store_true")
    parser.add_argument("--mock-fault", choices=[f.value for f in DemoFault],
                        help="MOCK demo only. Simulate a failure on this request.")
    options.add_argument("--try-again", action="store_true")
    options.add_argument("--show", action="store_true")
    options.add_argument("--decide", choices=["approve", "reject", "cancel", "revise"])
    parser.add_argument("--version", type=int)
    parser.add_argument("--hash", dest="report_hash")
    parser.add_argument("--feedback", choices=["actions_first", "progress_first", "shorter"])
    args = parser.parse_args()
    if args.mock_fault and not args.requests:
        parser.error("Demo faults require a fresh MOCK request.")
    if (args.show or args.decide or args.try_again) and not args.thread:
        parser.error("Supply the exact --thread from the preview.")
    if args.requests and (args.show or args.decide or args.diagram or args.try_again):
        parser.error("Review and decision commands must be separate.")
    if not args.decide and any(v is not None for v in (args.version, args.report_hash, args.feedback)):
        parser.error("Decision fields require --decide.")
    if not (args.requests or args.diagram or args.show or args.decide or args.try_again):
        parser.error("Provide a synthetic request, --show, --decide or --diagram.")
    agent = ReviewAgent(mode="MOCK", mock_fault=args.mock_fault)
    try:
        if args.diagram:
            print(agent.graph.get_graph().draw_mermaid())
            return
        before = agent.memory.count()
        if args.decide:
            state = agent.decide(dict(thread_id=args.thread, version=args.version,
                                      report_hash=args.report_hash, feedback=args.feedback,
                                      action=args.decide))
        elif args.try_again:
            state = agent.try_again(args.thread)
        elif args.show:
            state = agent.show(args.thread)
        else:
            thread = args.thread
            for request in args.requests:
                state = agent.run(request, thread_id=thread)
                thread = state["thread_id"]
                display(state, before, agent.memory.count())
                if state.get("__interrupt__"):
                    break
            return
        display(state, before, agent.memory.count())
    except DecisionError as exc:
        parser.error(str(exc))
    finally:
        agent.close()


if __name__ == "__main__":
    main()
