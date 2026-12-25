"""Offline by default. Live checks require LIVE mode and a scoped approval flag."""
import argparse
import logging
import os
from contextlib import redirect_stderr, redirect_stdout
import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from siteselect.config import ROOT, inside, settings
from siteselect.mock_providers import prepare
from siteselect.providers import AdapterError, safe_code, smoke


def run():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--manifest", action="store_true", help="Save the dry run under artifacts/")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--authorize-discovery", dest="approval", action="store_const",
                       const="discovery", help="List account models and describe the named index only")
    group.add_argument("--authorize-live-smoke", dest="approval", action="store_const",
                       const="smoke", help="Discovery plus one embedding and two short chat probes")
    group.add_argument("--authorize-gemini-only", dest="approval", action="store_const",
                       const="gemini", help="Gemini only: list models, one embedding, then one tool call")
    group.add_argument("--authorize-pinecone-only", dest="approval", action="store_const",
                       const="pinecone", help="Read only the index description and namespace statistics")
    args = parser.parse_args()
    if args.manifest and args.approval in {"gemini", "pinecone"}:
        parser.error("Scoped checks are report-only. Omit --manifest.")
    try:
        cfg = settings()
        if args.approval:
            from langsmith import tracing_context
            from siteselect.live import verify
            # Suppress SDK logging and tracing even if enabled in the invoking shell.
            logging.disable(logging.CRITICAL)
            with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink), \
                    tracing_context(enabled=False):
                report, plan = verify(cfg, os.environ, args.approval)
            passed = all(c["status"] == "pass" for c in report["checks"].values())
        else:
            plan, adapters = prepare(cfg)
            checks = smoke(*adapters)
            passed = all(c["status"] == "mock_pass" for c in checks.values())
            report = {"mode": "MOCK", "live_verified": False, "external_writes": 0,
                      "models_requested": {"gemini_chat": cfg.planner or None,
                                           "embedding": cfg.embedding,
                                           "mistral_chat": cfg.synthesis or None},
                      "checks": checks, "dry_run": {k: v for k, v in plan.items() if k != "entries"}}
        report["scope_passed"] = passed
        report["versions"] = {p: version(p) for p in ("langchain-google-genai", "google-genai",
                                                     "langchain-mistralai", "mistralai", "pinecone")}
        if args.manifest and plan is not None:
            name = "pinecone-gemini-manifest.json" if not args.approval else "pinecone-gemini-measured.json"
            path = inside(ROOT, "artifacts/" + name)
            path.parent.mkdir(exist_ok=True)
            content = json.dumps(plan, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                with path.open("x", encoding="utf-8") as out:
                    out.write(content)
            report["local_manifest"] = str(path.relative_to(ROOT))
        print(json.dumps(report, indent=2))
        return 0 if passed else 1
    except AdapterError as exc:
        code = safe_code(exc)
    except FileExistsError:
        code = "different_manifest_already_exists"
    except Exception:
        code = "configuration_or_manifest_error"
    print(json.dumps({"status": "blocked", "error": code}))
    return 1


if __name__ == "__main__":
    sys.exit(run())
