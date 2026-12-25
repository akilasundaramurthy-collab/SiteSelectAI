"""Run from any working directory with the project interpreter."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from siteselect.config import CURRENT, PRIOR, settings
from siteselect.validate import SchemaError, validate

if __name__ == "__main__":
    try:
        config = settings()
        tables, (docs, chunks) = validate()
    except SchemaError as error:
        sys.exit(f"Invalid synthetic release: {error}")
    except (ValueError, OSError, csv.Error):
        sys.exit("Invalid configuration or unreadable source. Check local settings and files.")
    print(f"PASS | {config.mode} | offline validation only | {PRIOR} and {CURRENT}")
    for name, table in tables.items():
        print(name, len(table))
    print(f"{docs} registered documents, {chunks} released sections")
    print("Schema only. Missing evidence remains unknown. No gate clearance assessed.")
