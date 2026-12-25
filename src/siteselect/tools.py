"""Read-only synthetic study tools. No provider, prompt, index or evaluation dependencies."""
import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

from .config import CURRENT, PRIOR, ROOT
from .rules import HIGH, Finding, Row, assess
from .validate import SchemaError, load_tables

Risk = Literal["High", "Medium", "On Track"]


@dataclass(frozen=True)
class Failure:
    status: Literal["invalid_scope", "invalid_date", "no_matches", "unknown", "unavailable"]
    reason: str


@dataclass(frozen=True)
class Enrollment:
    month: str
    site_count: int
    cumulative_enrolled: int
    anomalies: list[str]


@dataclass(frozen=True)
class StudyData:
    status: Literal["ok", "partial"]
    scope: str
    as_of: str
    rows: list[Row]
    prior_rows: list[Row]
    packages: list[Row]
    events: list[Row]
    holidays: list[Row]
    enrollment: Enrollment | None
    source_counts: dict[str, int]
    limitations: list[str]


@dataclass(frozen=True)
class Blockers:
    status: Literal["ok", "partial"]
    scope: str
    as_of: str
    findings: list[Finding]
    limitations: list[str]
    sources: list[str]


@dataclass(frozen=True)
class StudyMetrics:
    study_id: str
    candidate_count: int
    verified_ids: list[str]
    verified_complete: int
    target: int
    target_gap: int
    progress_pct: float
    prior_verified: int | None
    prior_ids: list[str] | None
    change: int | None
    stalled: bool | None
    risk: Risk
    flags: dict[str, list[str]]
    ready_ids: list[str]


@dataclass(frozen=True)
class Metrics:
    status: Literal["ok", "partial"]
    scope: str
    as_of: str
    comparison_date: str | None
    candidate_count: int
    verified_complete: int
    target: int
    target_gap: int
    progress_pct: float
    risks: dict[str, int]
    studies: list[StudyMetrics]
    limitations: list[str]
    source_counts: dict[str, int]
    enrollment: Enrollment | None


def _enrollment(sites, metrics, as_of):
    month = max(m for m in metrics.reporting_month if m < as_of[:7])
    # Inspect history for anomalies, but aggregate just the latest complete month.
    history = metrics[metrics.reporting_month <= month].merge(
        sites, on=["study_id", "site_id"], validate="many_to_one")
    rows = history[history.reporting_month == month]
    anomalies = []
    for r in history.itertuples():
        ref = f"Site_Metrics/{r.study_id}/{r.site_id}/{r.reporting_month}"
        if (r.last_enrollment_date[:7] > r.reporting_month or
                (r.last_enrollment_date and r.last_enrollment_date < r.site_activation_date)
                or int(r.cumulative_patients_enrolled) > int(r.cumulative_patients_screened)):
            anomalies.append(f"{ref}: review enrollment date or cumulative totals")
        if (int(r.screen_failures_this_month) + int(r.patients_enrolled_this_month)
                > int(r.patients_screened_this_month)):
            anomalies.append(f"{ref}: monthly failures plus enrollments exceed screenings")
    return Enrollment(month, len(rows), int(rows.cumulative_patients_enrolled.astype(int).sum()),
                      sorted(anomalies))


def get_study_data(scope: str, as_of: str = CURRENT, *,
                   include_enrollment: bool = False) -> StudyData | Failure:
    """Use one exact STU identifier or explicit 'portfolio'. Missing data never means zero."""
    if not isinstance(scope, str) or not re.fullmatch(r"portfolio|STU-[0-9]{3}", scope):
        return Failure("invalid_scope", "Choose portfolio or one STU-### study.")
    if not isinstance(as_of, str) or as_of not in (CURRENT, PRIOR):
        return Failure("invalid_date", f"Choose {PRIOR} or {CURRENT}.")
    if type(include_enrollment) is not bool:
        return Failure("invalid_scope", "include_enrollment must be a boolean.")
    try:
        tables = load_tables(ROOT, enrollment=include_enrollment)
    except FileNotFoundError:
        return Failure("unavailable", "Required source file missing.")
    except SchemaError as error:
        return Failure("unavailable", str(error))
    except (ValueError, OSError, csv.Error):
        return Failure("unavailable", "Source unreadable or invalid.")

    def scoped(name):
        frame = tables[name]
        return frame if scope == "portfolio" else frame[frame.study_id == scope]

    if scoped("Studies").empty:
        return Failure("no_matches", "No matching study.")
    keys = ["study_id", "candidate_id", "snapshot_date"]
    status = scoped("Site_Selection_Status")
    joined = status.merge(scoped("Handover_Checklist"), on=keys, validate="one_to_one")
    joined = joined.merge(scoped("Candidates"), on=keys[:2], validate="many_to_one")
    joined = joined[joined.snapshot_date <= as_of].sort_values(keys)
    current = joined[joined.snapshot_date == as_of]
    if current.empty:
        return Failure("unknown", "Study exists but this snapshot is absent.")
    previous = joined[joined.snapshot_date < as_of]
    missing = sorted(set(scoped("Studies").study_id) - set(joined[joined.snapshot_date == PRIOR].study_id))
    limitations = [f"{s}: no {PRIOR} snapshot" for s in missing]
    if as_of == PRIOR:
        limitations.append("No earlier comparison snapshot. Changes and stalls are unknown.")
    events = scoped("Contact_Activity")
    events = events[events.event_date <= as_of].sort_values(["event_date", "event_id"])
    packages = scoped("Study_Work_Packages")
    holidays = tables["Team_Holidays"]
    enrollment = None
    counts = {"Studies": len(scoped("Studies")), "Study_Work_Packages": len(packages),
              "Candidates": len(scoped("Candidates")), "Site_Selection_Status": len(joined),
              "Handover_Checklist": len(joined), "Contact_Activity": len(events),
              "Team_Holidays": len(holidays)}
    if include_enrollment:
        enrollment = _enrollment(scoped("Sites"), scoped("Site_Metrics"), as_of)
        counts.update(Sites=enrollment.site_count, Site_Metrics=len(scoped("Site_Metrics")))
        if enrollment.anomalies:
            limitations.append("Enrollment anomalies found. Review the listed site IDs.")
    return StudyData("partial" if len(current.study_id.unique()) < len(packages) else "ok",
                     scope, as_of, current.to_dict("records"), previous.to_dict("records"),
                     packages.to_dict("records"), events.to_dict("records"),
                     holidays.to_dict("records"), enrollment, counts, limitations)


def snapshot_findings(data: StudyData, rows: list[Row]) -> list[Finding]:
    calendars = {r["study_id"]: r["review_calendar_id"] for r in data.packages}
    holidays = defaultdict(set)
    for holiday in data.holidays:
        holidays[holiday["calendar_id"]].add(holiday["holiday_date"])
    events = defaultdict(list)
    for event in data.events:
        events[event["study_id"], event["candidate_id"]].append(event)
    return [assess(row, events[row["study_id"], row["candidate_id"]],
                   holidays[calendars[row["study_id"]]]) for row in rows]


def identify_blockers(scope: str, as_of: str = CURRENT) -> Blockers | Failure:
    """Include clean candidates so a verified clear result is distinct from no matches."""
    data = get_study_data(scope, as_of)
    if isinstance(data, Failure):
        return data
    try:
        findings = snapshot_findings(data, data.rows)
    except OverflowError:
        return Failure("unavailable", "Date outside supported arithmetic range.")
    return Blockers(data.status, scope, as_of, findings,
                    data.limitations, list(data.source_counts))


def _summarize(study_id: str, target: int, current: list[Finding],
               prior: list[Finding]) -> StudyMetrics:
    verified = [r.candidate_id for r in current if r.verified_complete]
    prior_ids = [r.candidate_id for r in prior if r.verified_complete] if prior else None
    before = len(prior_ids) if prior_ids is not None else None
    count = len(verified)
    gap = max(0, target - count)
    change = None if before is None else count - before
    stalled = None if change is None else gap > 0 and change <= 0
    flags = defaultdict(list)
    for row in current:
        for issue in row.issues:
            flags[issue].append(row.candidate_id)
    if stalled or HIGH.intersection(flags):
        risk = "High"
    elif gap or before is None or {"overdue_follow_up", "unknown_contact"}.intersection(flags):
        risk = "Medium"
    else:
        risk = "On Track"
    return StudyMetrics(study_id, len(current), verified, count, target, gap,
                        round(100 * count / target, 2), before, prior_ids, change, stalled,
                        risk, dict(flags), [r.candidate_id for r in current if r.ready_to_submit])


def calculate_metrics(scope: str, as_of: str = CURRENT, *,
                      include_enrollment: bool = False) -> Metrics | Failure:
    data = get_study_data(scope, as_of, include_enrollment=include_enrollment)
    if isinstance(data, Failure):
        return data
    return snapshot_metrics(data)


def snapshot_metrics(data: StudyData) -> Metrics | Failure:
    """Derive metrics from the supplied snapshot without another file read."""
    scope, as_of = data.scope, data.as_of
    try:
        current = snapshot_findings(data, data.rows)
        prior = snapshot_findings(data, data.prior_rows)
    except OverflowError:
        return Failure("unavailable", "Date outside supported arithmetic range.")
    target_field = "handover_target_as_of_current" if as_of == CURRENT else "handover_target_as_of_prior"
    targets = {p["study_id"]: int(p[target_field]) for p in data.packages}
    studies = [_summarize(s, targets[s], [r for r in current if r.study_id == s],
                          [r for r in prior if r.study_id == s])
               for s in sorted({r.study_id for r in current})]
    done = sum(s.verified_complete for s in studies)
    target = sum(s.target for s in studies)
    return Metrics(data.status, scope, as_of, PRIOR if as_of == CURRENT else None,
                   len(current), done, target, max(0, target - done), round(100 * done / target, 2),
                   dict(Counter(s.risk for s in studies)), studies, data.limitations,
                   data.source_counts, data.enrollment)


@dataclass(frozen=True)
class SnapshotChange:
    study_id: str
    verified_complete: int
    prior_verified: int | None
    change: int | None
    stalled: bool | None
    current_ids: list[str]
    prior_ids: list[str] | None


@dataclass(frozen=True)
class History:
    status: Literal["ok", "partial"]
    scope: str
    as_of: str
    comparison_date: str
    changes: list[SnapshotChange]
    limitations: list[str]
    sources: list[str]
    approved: dict | None = None


def compare_history(scope: str, as_of: str = CURRENT, *, latest=None) -> History | Failure:
    """Keep the operational comparison separate from approved management history."""
    metrics = calculate_metrics(scope, as_of)
    if isinstance(metrics, Failure):
        return metrics
    history = snapshot_history(metrics)
    if latest is not None and isinstance(history, History):
        from dataclasses import replace
        return replace(history, approved=latest(scope, as_of))
    return history


def snapshot_history(metrics: Metrics) -> History | Failure:
    scope, as_of = metrics.scope, metrics.as_of
    if metrics.comparison_date is None:
        return Failure("unknown", "No earlier comparison snapshot.")
    changes = [SnapshotChange(m.study_id, m.verified_complete, m.prior_verified,
                               m.change, m.stalled, m.verified_ids, m.prior_ids)
               for m in metrics.studies]
    return History(metrics.status, scope, as_of, metrics.comparison_date, changes,
                   metrics.limitations, ["Site_Selection_Status", "Handover_Checklist"])
