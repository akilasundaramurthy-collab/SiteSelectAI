"""Separate archive for the revised MOCK implementation."""
import sys
import freeze_review as archive

BASE = archive.ROOT / "artifacts" / "revised_holdout"
archive.BASE = BASE
verify = archive.verify

if __name__ == "__main__":
    if sys.argv[1:] == ["--create"]:
        archive.freeze()
    elif sys.argv[1:] not in (["--verify"], ["--verify-snapshot"]):
        raise SystemExit("Use --create, --verify or --verify-snapshot")
    verify(snapshot_only=sys.argv[1:] == ["--verify-snapshot"])
