"""Local SHA-256 snapshot of the agent and its synthetic inputs, without Git operations."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts" / "prompt11"


def inventory():
    names = ["app.py", "pyproject.toml", ".streamlit/config.toml", "requirements.txt",
             "requirements-resolved.txt", "requirements-scaffold.txt", "docs/PROJECT_SCOPE.md",
             "docs/DATA_DICTIONARY.md", "docs/ARCHITECTURE.md", "scripts/freeze_review.py"]
    names.extend("scripts/" + name + ".py" for name in
                 ("development_checks", "evaluate", "guidance", "inspect_study", "provider_smoke",
                  "review", "validate"))
    for pattern in ("src/siteselect/**/*.py", "tests/**/*.py", "data/*.csv", "knowledge/**/*.txt",
                    "knowledge/*.json", "knowledge/*.csv"):
        names.extend(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    return sorted(names)


def version_info():
    return dict(python=platform.python_version(), packages={
        d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]})


def contents(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError("Unsafe snapshot input")
    return path.read_bytes()


def verify(*, snapshot_only=False):
    raw = contents(BASE / "freeze.json")
    info = json.loads(raw)
    if sha256(raw).hexdigest() != contents(BASE / "freeze.sha256").decode().strip():
        raise ValueError("Freeze manifest changed")
    if not snapshot_only and (info["versions"] != version_info() or inventory() != sorted(info["files"])):
        raise ValueError("Version or implementation inventory changed")
    for name, checksum in info["files"].items():
        for root in ([BASE / "snapshot"] if snapshot_only else [ROOT, BASE / "snapshot"]):
            if sha256(contents(root / name)).hexdigest() != checksum:
                raise ValueError("Frozen file mismatch: " + name)
    print("Verified", len(info["files"]), "files and", len(info["versions"]["packages"]),
          "packages | SHA-256", sha256(raw).hexdigest())
    return info


def freeze():
    if BASE.resolve() != BASE:
        raise ValueError("Invalid output directory")
    BASE.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = dict(created_utc=datetime.now(timezone.utc).isoformat(), mode="MOCK",
                versions=version_info(), files={})
    for name in inventory():
        data = contents(ROOT / name)
        path = BASE / "snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(0o400)
        info["files"][name] = sha256(data).hexdigest()
    if sum(k.startswith(("data/", "knowledge/")) for k in info["files"]) != 26:
        raise ValueError("Incomplete release")
    raw = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode()
    (BASE / "freeze.json").write_bytes(raw)
    (BASE / "freeze.sha256").write_text(sha256(raw).hexdigest()+"\n")
    for name in ("freeze.json", "freeze.sha256"):
        (BASE / name).chmod(0o400)
    print(info["created_utc"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--create"]:
        freeze()
    elif sys.argv[1:] == ["--verify-snapshot"]:
        verify(snapshot_only=True)
        sys.exit(0)
    elif sys.argv[1:] != ["--verify"]:
        raise SystemExit("Choose --create, --verify or --verify-snapshot.")
    verify()
