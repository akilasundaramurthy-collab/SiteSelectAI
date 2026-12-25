"""Read-only contract checks for one fixed synthetic release."""
import csv
import json
from datetime import date
from pathlib import Path

import pandas as pd

from .config import CURRENT, PRIOR, RELEASE, ROOT, inside
from .schema import DOMAINS, OPTIONAL, POSITIVE, TABLES


class SchemaError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise SchemaError(message)


def read_table(path: Path, columns, count, key):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        require(sorted(header) == sorted(columns.split()), f"{path.name}: columns")
        records = list(rows)
    require(len(records) == count, f"{path.name}: row count")
    require(all(len(row) == len(header) for row in records), f"{path.name}: row width")
    frame = pd.DataFrame(records, columns=header)
    require(not frame.duplicated(key.split()).any(), f"{path.name}: duplicate key")
    return frame


def check_fields(name, frame):
    for column, values in frame.items():
        label = f"{name}.{column}"
        if column not in OPTIONAL and not column.endswith("_ref"):
            require(values.str.strip().ne("").all(), label + ": blank")
        if column in DOMAINS:
            require(values.isin(DOMAINS[column]).all(), label + ": domain")
        if column.endswith("_date") and column != "planned_cumulative_enrollment_to_date":
            for value in set(values) - {""}:
                try:
                    require(date.fromisoformat(value).isoformat() == value, label + ": format")
                except ValueError:
                    raise SchemaError(label + ": invalid date") from None
        if column in POSITIVE or column == "investigator_experience_years" or (
            name == "Site_Metrics" and column not in TABLES[name][1].split()
            and column != "last_enrollment_date"
        ):
            pattern = r"[0-9]+(\.[0-9]+)?" if column.startswith("planned_cumulative") else r"[0-9]+"
            require(values.str.fullmatch(pattern).all(), label + ": numeric domain")
            if column in POSITIVE:
                require(values.astype(float).gt(0).all(), label + ": positive target")
        for field, prefix in (("study_id", "STU"), ("site_id", "SITE"),
                              ("candidate_id", "CAND"), ("event_id", "CONTACT")):
            if column == field:
                require(values.str.fullmatch(prefix + r"-[0-9]+").all(), label + ": ID")


def keys(frame, columns):
    return set(frame[columns.split()].itertuples(index=False, name=None))


def check_links(tables):
    studies = set(tables["Studies"].study_id)
    packages = tables["Study_Work_Packages"]
    require(set(packages.study_id) == studies, "work package join")
    require(set(packages.review_calendar_id) == set(tables["Team_Holidays"].calendar_id),
            "calendar join")
    for name in ("Candidates", "Sites"):
        if name not in tables:
            continue
        require(set(tables[name].study_id) == studies, name + ": study join")
    if "Sites" in tables:
        check_site_links(tables)
    pair = "study_id candidate_id"
    candidates = keys(tables["Candidates"], pair)
    contacts = tables["Contact_Activity"]
    require(keys(contacts, pair) <= candidates, "contact join")
    require(contacts.event_date.le(CURRENT).all(), "future contact")
    expected = {(s, c, d) for s, c in candidates for d in (PRIOR, CURRENT)
                if d == CURRENT or s != "STU-005"}
    require(len(expected) == 190, "prior coverage")
    for name in ("Site_Selection_Status", "Handover_Checklist"):
        require(keys(tables[name], pair + " snapshot_date") == expected, name + ": snapshot join")


def check_site_links(tables):
    sites = keys(tables["Sites"], "study_id site_id")
    months = [f"2026-{m:02d}" for m in range(6, 12)]
    require(keys(tables["Site_Metrics"], TABLES["Site_Metrics"][1]) ==
            {(s, site, m) for s, site in sites for m in months}, "site-month join")


def check_corpus(folder):
    register = read_table(inside(folder, "document_register.csv"),
                          "document_id title version release_date document_type owner status file section_count",
                          15, "document_id")
    check_fields("register", register)
    docs = register.set_index("document_id").to_dict("index")
    sources = inside(folder, "knowledge_corpus")
    filenames = {p.name for p in sources.glob("*.txt") if p.is_file() and not p.is_symlink()}
    require(len(filenames) == 15 and filenames == set(register.file), "source file register")
    payload = json.loads(inside(folder, "corpus_sections.json").read_text(encoding="utf-8"))
    sections = payload.get("sections") if isinstance(payload, dict) else None
    require(isinstance(sections, list) and len(sections) == 45, "section count")
    seen = set()
    for row in sections:
        fields = ("chunk_id document_id title version section section_title status release_date "
                  "source_file citation text").split()
        require(isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k].strip()
                                              for k in fields), "section schema")
        doc, number = row["document_id"], row["section"]
        require(doc in docs and number in {"1", "2", "3"}, "section key")
        metadata = docs[doc]
        require(metadata["section_count"] == "3" and row["source_file"] == metadata["file"]
                and row["title"] == metadata["title"], "register mismatch")
        for field, expected in (("version", "1.0"), ("release_date", RELEASE), ("status", "released")):
            require(row[field] == metadata[field] == expected, "corpus " + field)
        require(row["chunk_id"] == f"{doc}-S{number}" and row["chunk_id"] not in seen,
                "chunk key")
        require(row["citation"] == f"[{doc} v1.0 §{number}]", "citation")
        seen.add(row["chunk_id"])
    return len(docs), len(seen)


def load_tables(root, *, enrollment):
    data = inside(root, "data")
    tables = {}
    for name, (count, key, columns) in TABLES.items():
        if not enrollment and name in {"Sites", "Site_Metrics"}:
            continue
        tables[name] = read_table(inside(data, name + ".csv"), columns, count, key)
        check_fields(name, tables[name])
    check_links(tables)
    return tables


def validate(root=ROOT):
    data = inside(root, "data")
    require({p.stem for p in data.glob("*.csv")} == set(TABLES), "CSV inventory")
    tables = load_tables(root, enrollment=True)
    return tables, check_corpus(inside(root, "knowledge"))
