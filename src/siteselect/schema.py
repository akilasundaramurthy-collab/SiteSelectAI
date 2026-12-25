"""Frozen contracts for the supplied synthetic release."""

TABLES = {
    "Candidates": (100, "study_id candidate_id",
        "candidate_id study_id candidate_name country owner"),
    "Contact_Activity": (39, "event_id",
        "event_id study_id candidate_id event_date event_type event_status channel requested_reply_date"),
    "Handover_Checklist": (190, "study_id candidate_id snapshot_date",
        "snapshot_date study_id candidate_id cda_required cda_status cda_evidence_ref siq_status siq_evidence_ref dd_status dd_evidence_ref coi_status coi_evidence_ref eligibility_status eligibility_evidence_ref critical_issue issue_description noncritical_items_open noncritical_owner noncritical_action handover_submitted_date handover_acceptance_date acceptance_evidence_ref return_reason"),
    "Site_Metrics": (600, "study_id site_id reporting_month",
        "site_id study_id reporting_month patients_screened_this_month screen_failures_this_month patients_enrolled_this_month cumulative_patients_screened cumulative_patients_enrolled planned_cumulative_enrollment_to_date last_enrollment_date"),
    "Site_Selection_Status": (190, "study_id candidate_id snapshot_date",
        "snapshot_date study_id candidate_id stage outreach_status outreach_request_open next_action decision_recorded decision_rationale_ref decision_evidence_ref"),
    "Sites": (100, "study_id site_id",
        "site_id study_id site_name country region therapeutic_area site_activation_date site_status site_enrollment_target investigator_experience_years"),
    "Studies": (10, "study_id",
        "study_id study_name therapeutic_area study_phase study_start_date study_status study_enrollment_target planned_recruitment_months"),
    "Study_Work_Packages": (10, "study_id",
        "study_id work_package review_calendar_id site_selection_priority handover_target_as_of_prior handover_target_as_of_current decision_due_date assigned_manager brief_approved"),
    "Team_Holidays": (1, "calendar_id holiday_date",
        "holiday_date calendar_id description"),
}

DOMAINS = {
    "stage": {"Feasibility", "Handover Complete", "Handover Returned", "Handover Submitted",
              "Not Selected", "Outreach", "Selected"},
    "outreach_status": {"Awaiting Response", "Declined", "Interested"},
    "event_type": {"Initial", "Follow-up"},
    "event_status": {"Failed", "Planned", "Sent"},
    "channel": {"Email"},
    "study_status": {"Active"}, "site_status": {"Active"},
    "study_phase": {"Phase II", "Phase III", "Phase IV"},
    "region": {"Asia-Pacific", "Europe", "North America"},
    "therapeutic_area": {"Cardiology", "Endocrinology", "Immunology", "Neurology", "Oncology"},
    "country": {"Japan", "Poland", "Spain", "United Kingdom", "United States"},
    "site_selection_priority": {"High", "Standard"},
    "cda_status": {"Executed", "Not Required", "Requested", "Unknown"},
    "siq_status": {"Clarification Required", "Complete", "Pending", "Unknown"},
    "dd_status": {"Clear", "Pending", "Unknown"},
    "coi_status": {"Clear", "Pending", "Unknown"},
    "eligibility_status": {"Approved", "Pending", "Unknown"},
    **{k: {"Yes", "No", "Unknown"} for k in (
        "brief_approved", "outreach_request_open", "decision_recorded",
        "cda_required", "critical_issue", "noncritical_items_open")},
}
POSITIVE = {"handover_target_as_of_current", "handover_target_as_of_prior",
            "planned_recruitment_months", "study_enrollment_target", "site_enrollment_target"}
OPTIONAL = {"last_enrollment_date", "requested_reply_date", "handover_submitted_date",
            "handover_acceptance_date", "issue_description", "noncritical_owner",
            "noncritical_action", "return_reason"}
