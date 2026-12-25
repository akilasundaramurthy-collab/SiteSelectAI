"""Local, single-reviewer checkpoint and approved-history stores."""
import fcntl
import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import RLock
from typing import Literal
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import ROOT, inside, settings
from .manifest import digest
from .schema import TABLES

REVIEWER = "local-demo"


class DecisionError(ValueError):
    """Only fixed, public failure codes."""


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    thread_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    version: int = Field(gt=0)
    report_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    action: Literal["approve", "reject", "revise", "cancel"]
    feedback: Literal["actions_first", "progress_first", "shorter"] | None = None

    @model_validator(mode="before")
    @classmethod
    def short_revision(cls, fields):
        if isinstance(fields, dict) and fields.get("feedback") == "make the report shorter":
            return dict(fields, feedback="shorter")
        return fields

    @model_validator(mode="after")
    def feedback_for_revision(self):
        if (self.action == "revise") != (self.feedback is not None):
            raise ValueError("feedback_required_only_for_revision")
        return self

    def matches(self, s):
        return all(s.get(k) == getattr(self, k) for k in ("thread_id", "version", "report_hash"))


def runtime():
    return settings().runtime


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def source_hash(enrollment):
    files = ["data/" + t + ".csv" for t in TABLES
             if enrollment or t not in {"Sites", "Site_Metrics"}]
    files.append("knowledge/corpus_sections.json")
    return digest({name: hashlib.sha256(inside(ROOT, name).read_bytes()).hexdigest() for name in files})


def fingerprint(s):
    return digest({key: s[key] for key in (
        "mode", "thread_id", "review_id", "scope", "as_of", "version", "source_hash",
        "structured_draft", "draft", "feedback", "revisions")})


def config(thread_id, mode):
    if not isinstance(thread_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", thread_id):
        raise DecisionError("invalid_thread")
    return {"configurable": {"thread_id": f"{REVIEWER}:{mode}:{thread_id}"}, "recursion_limit": 250}


class Memory:
    def __init__(self, mode, guard):
        self._guard = guard
        self.mode = mode
        self.root = runtime()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = RLock()
        self.checkpoints = self._open("checkpoints.sqlite")
        self.saver = SqliteSaver(self.checkpoints)
        self.reports = self._open("reports.sqlite")
        self.reports.row_factory = sqlite3.Row
        with self.reports:
            self.reports.execute("""CREATE TABLE IF NOT EXISTS approved_reports (
                report_id TEXT PRIMARY KEY, reviewer TEXT NOT NULL, mode TEXT NOT NULL,
                thread_id TEXT NOT NULL, review_id TEXT NOT NULL, scope TEXT NOT NULL,
                as_of TEXT NOT NULL, reviewed_at TEXT NOT NULL, version INTEGER NOT NULL,
                report_hash TEXT NOT NULL UNIQUE, source_hash TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision='approve'), feedback TEXT,
                verified_summary TEXT NOT NULL, limitations TEXT NOT NULL,
                report_json TEXT NOT NULL, rendered TEXT NOT NULL,
                UNIQUE(reviewer,mode,thread_id,version), UNIQUE(reviewer,mode,review_id)
            )""")

    def _open(self, name):
        path = inside(self.root, name)
        path.touch(mode=0o600, exist_ok=True)
        return sqlite3.connect(path, timeout=5, check_same_thread=False)

    def close(self):
        self.checkpoints.close()
        self.reports.close()

    @contextmanager
    def exclusive(self):
        # Serialize local CLI processes only during graph execution, never during human review.
        with self.lock, inside(self.root, "review.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def latest(self, scope, as_of):
        row = self.reports.execute("""
            SELECT report_id,scope,as_of,reviewed_at,version,verified_summary,limitations
            FROM approved_reports WHERE reviewer=? AND mode=? AND scope=? AND as_of<=?
            ORDER BY reviewed_at DESC, rowid DESC LIMIT 1
        """, (REVIEWER, self.mode, scope, as_of)).fetchone()
        if row:
            return {**dict(row), "limitations": json.loads(row["limitations"])}

    def count(self):
        return self.reports.execute(
            "SELECT count(*) FROM approved_reports WHERE reviewer=? AND mode=?",
            (REVIEWER, self.mode)).fetchone()[0]

    def receipt(self, decision):
        row = self.reports.execute("""SELECT report_id,reviewed_at FROM approved_reports
            WHERE reviewer=? AND mode=? AND thread_id=? AND version=? AND report_hash=?""",
            (REVIEWER, self.mode, decision.thread_id, decision.version, decision.report_hash)).fetchone()
        return dict(row) if row else None

    def _commit_approved(self, state, decision):
        # Called solely by the guarded node. Recheck while holding the write transaction.
        with self.reports:
            self.reports.execute("BEGIN IMMEDIATE")
            if (decision.action != "approve" or not decision.matches(state)
                    or state["approval_status"] != "approved" or state["mode"] != self.mode
                    or fingerprint(state) != decision.report_hash):
                raise DecisionError("invalid_approval")
            self._guard(state, decision)
            existing = self.receipt(decision)
            if existing:
                return existing
            report = state["structured_draft"]
            receipt = dict(report_id=uuid4().hex, reviewed_at=timestamp())
            self.reports.execute("""INSERT INTO approved_reports
                (report_id, reviewer, mode, thread_id, review_id, scope, as_of, reviewed_at,
                 version, report_hash, source_hash, decision, feedback, verified_summary,
                 limitations, report_json, rendered)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (receipt["report_id"], REVIEWER, self.mode, decision.thread_id, state["review_id"],
                 state["scope"], state["as_of"], receipt["reviewed_at"], decision.version,
                 decision.report_hash, state["source_hash"], decision.action, state["feedback"],
                 report["management_summary"], json.dumps(report["limitations"]),
                 json.dumps(report, sort_keys=True), state["draft"]))
            return receipt

    def thread_ids(self):
        """List only this local reviewer's root threads, newest checkpoint first."""
        prefix = f"{REVIEWER}:{self.mode}:"
        with self.exclusive():
            if not self.checkpoints.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'").fetchone():
                return []
            rows = self.checkpoints.execute("""
                SELECT thread_id FROM checkpoints
                WHERE checkpoint_ns='' AND substr(thread_id, 1, ?) = ?
                GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC
            """, (len(prefix), prefix)).fetchall()
        return [row[0][len(prefix):] for row in rows
                if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", row[0][len(prefix):])]

    def approved_list(self):
        return [dict(row) for row in self.reports.execute("""
            SELECT report_id,scope,as_of,reviewed_at,version FROM approved_reports
            WHERE reviewer=? AND mode=? AND decision='approve' ORDER BY reviewed_at DESC
        """, (REVIEWER, self.mode))]

    def approved_record(self, report_id):
        row = self.reports.execute("""
            SELECT report_id,scope,as_of,reviewed_at,version,report_hash,rendered,reviewer
            FROM approved_reports WHERE reviewer=? AND mode=? AND decision='approve' AND report_id=?
        """, (REVIEWER, self.mode, report_id)).fetchone()
        if not row:
            raise DecisionError("unknown_report")
        return dict(row)
