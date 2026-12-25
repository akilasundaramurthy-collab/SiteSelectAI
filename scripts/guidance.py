"""Offline guidance lookup by default. Setup and live query are separate scopes."""
import argparse
import json
import logging
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from siteselect.config import settings
from siteselect.guidance import PROBE_QUERY, error_code, provenance, require, retrieve_guidance


def run():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--publish-week4", action="store_true")
    action.add_argument("--verify-live", action="store_true")
    action.add_argument("--mock-query")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        cfg = settings()
        with open(os.devnull, "w") as sink, redirect_stderr(sink), redirect_stdout(sink):
            if args.publish_week4:
                from siteselect.publish import publish
                report = publish(cfg, authorized=True)
                passed = True
            else:
                require((cfg.mode == "LIVE") == args.verify_live, "approval_required")
                question = PROBE_QUERY if args.mock_query is None else args.mock_query
                result = retrieve_guidance(question, args.top_k)
                report = {**provenance(cfg), **asdict(result)}
                passed = result.status == "grounded"
                if args.verify_live:
                    passed = passed and any("handover" in e.title.lower() and
                                            "DD and COI clearance" in e.snippet for e in result.evidence)
                    report["probe_supported"] = passed
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if passed else 1
    except Exception as exc:
        print(json.dumps({"status": "blocked", "error": error_code(exc)}))
        return 1


if __name__ == "__main__":
    sys.exit(run())
