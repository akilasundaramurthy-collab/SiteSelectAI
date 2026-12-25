import json
import shutil

import pytest

from siteselect.config import CURRENT, PRIOR, ROOT, settings
from siteselect.validate import SchemaError, check_fields, check_links, validate


@pytest.fixture(scope="module")
def release():
    return validate()


def test_inventory_and_joins(release):
    tables, corpus = release
    assert {k: len(v) for k, v in tables.items()} == {
        "Candidates": 100, "Sites": 100, "Studies": 10, "Site_Metrics": 600,
        "Site_Selection_Status": 190, "Handover_Checklist": 190,
        "Study_Work_Packages": 10, "Team_Holidays": 1, "Contact_Activity": 39,
    }
    assert corpus == (15, 45)
    joined = tables["Site_Selection_Status"].merge(
        tables["Handover_Checklist"], on=["study_id", "candidate_id", "snapshot_date"],
        validate="one_to_one",
    )
    assert joined.snapshot_date.value_counts().to_dict() == {CURRENT: 100, PRIOR: 90}


def test_gaps_are_preserved(release):
    tables, _ = release
    gates = tables["Handover_Checklist"]
    current = gates[gates.snapshot_date == CURRENT].set_index("candidate_id")
    assert current.at["CAND-066", "cda_evidence_ref"] == ""
    assert current.at["CAND-067", "eligibility_status"] == "Unknown"
    assert current.at["CAND-067", "eligibility_evidence_ref"] == ""
    assert current.at["CAND-077", "acceptance_evidence_ref"] == ""
    assert "STU-005" not in set(gates[gates.snapshot_date == PRIOR].study_id)
    assert "CAND-046" not in set(tables["Contact_Activity"].candidate_id)


@pytest.mark.parametrize("table,column,value,error", [
    ("Contact_Activity", "study_id", "STU-999", "contact join"),
    ("Site_Metrics", "reporting_month", "2026-12", "site-month join"),
    ("Handover_Checklist", "candidate_id", "CAND-999", "snapshot join"),
    ("Contact_Activity", "event_date", "2026-12-24", "future contact"),
    ("Contact_Activity", "event_date", "2026-02-30", "invalid date"),
    ("Site_Selection_Status", "stage", "Invented", "domain"),
    ("Study_Work_Packages", "handover_target_as_of_current", "0", "positive target"),
    ("Site_Metrics", "planned_cumulative_enrollment_to_date", "-0.5", "numeric domain"),
])
def test_invalid_fields_and_links(release, table, column, value, error):
    tables = release[0].copy()
    tables[table] = tables[table].copy()
    tables[table].loc[0, column] = value
    with pytest.raises(SchemaError, match=error):
        check_fields(table, tables[table])
        check_links(tables)


@pytest.mark.parametrize("failure", ["duplicate key", "CSV inventory", "row count", "columns", "corpus status"])
def test_broken_copy(tmp_path, failure):
    for folder in ("data", "knowledge"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    path = tmp_path / "data/Studies.csv"
    rows = path.read_text().splitlines()
    if failure == "CSV inventory":
        path.unlink()
    elif failure == "corpus status":
        path = tmp_path / "knowledge/corpus_sections.json"
        payload = json.loads(path.read_text())
        payload["sections"][0]["status"] = "draft"
        path.write_text(json.dumps(payload))
    else:
        if failure == "duplicate key":
            rows[2] = rows[1]
        elif failure == "row count":
            rows.pop()
        else:
            rows[0] = rows[0].replace("study_id", "other")
        path.write_text("\n".join(rows))
    with pytest.raises(SchemaError, match=failure):
        validate(tmp_path)


def test_local_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert settings({}).mode == "MOCK"
    assert settings({"PROVIDER_MODE": "LIVE"}).mode == "LIVE"
    assert settings({}).embedding == "gemini-embedding-2"
    assert validate()[1] == (15, 45)
    for env in ({"PROVIDER_MODE": "AUTO"}, {"REPORT_DIR": "artifacts/../data"},
                {"LOG_DIR": "/tmp"}, {"RUNTIME_DIR": "knowledge"}):
        with pytest.raises(ValueError):
            settings(env)


def test_source_redirect_blocked(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "data").symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="Symlink"):
        validate(tmp_path)
