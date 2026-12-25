"""Read only non-secret process settings. No dotenv or SDK initialization."""
from dataclasses import dataclass
from os import environ
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CURRENT = "2026-12-23"
PRIOR = "2026-12-16"
EMBEDDING_DIMENSION = 1536
RELEASE = "2026-12-17"


def inside(base: Path, relative: str) -> Path:
    path = (base / relative).resolve()
    if Path(relative).is_absolute() or ".." in Path(relative).parts or base not in path.parents:
        raise ValueError("Unsafe local path")
    if path != base / relative:
        raise ValueError("Symlink redirection is disabled")
    return path


@dataclass(frozen=True)
class Settings:
    mode: str
    runtime: Path
    logs: Path
    reports: Path
    planner: str
    embedding: str
    synthesis: str
    index: str
    namespace: str


def settings(env=None):
    env = environ if env is None else env
    mode = env.get("PROVIDER_MODE", "MOCK")
    if mode not in ("MOCK", "LIVE") or env.get("APP_ENV", "local") != "local":
        raise ValueError("Expected local environment and MOCK or LIVE mode")

    def output(name, default):
        path = inside(ROOT, env.get(name, f"artifacts/{default}"))
        if ROOT / "artifacts" not in path.parents:
            raise ValueError("Output must stay under artifacts/")
        return path

    return Settings(
        mode, output("RUNTIME_DIR", "runtime"), output("LOG_DIR", "logs"),
        output("REPORT_DIR", "reports"), env.get("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite"),
        env.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"),
        env.get("MISTRAL_CHAT_MODEL", ""), env.get("PINECONE_INDEX", ""),
        env.get("PINECONE_NAMESPACE", ""),
    )
