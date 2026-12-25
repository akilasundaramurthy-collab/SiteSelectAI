"""Print one read-only tool result as JSON. No provider setup is required."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from siteselect.config import CURRENT
from siteselect.tools import Failure, calculate_metrics, get_study_data, identify_blockers


def main():
    tools = {"metrics": calculate_metrics, "data": get_study_data, "blockers": identify_blockers}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=tools)
    parser.add_argument("scope", help="portfolio or STU-###")
    parser.add_argument("--as-of", default=CURRENT)
    parser.add_argument("--enrollment", action="store_true")
    args = parser.parse_args()
    if args.enrollment and args.tool == "blockers":
        parser.error("Enrollment is available for data and metrics only.")
    options = {"include_enrollment": True} if args.enrollment else {}
    result = tools[args.tool](args.scope, args.as_of, **options)
    print(json.dumps(asdict(result), indent=2, allow_nan=False))
    return 1 if isinstance(result, Failure) else 0


if __name__ == "__main__":
    sys.exit(main())
