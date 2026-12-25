# SiteSelect AI — Intelligent Study Oversight Agent
**Week 4 (brief labeled Week 3) | Bring your own use case | Track 2**

**Status:** Local MOCK agent implemented. See [measured results and limitations](SUBMISSION.md). All study/site data and procedural documents are fictional training examples. No employer connection, patient information or real operational approval is implied.

## One-liner
My agent helps Site Selection Managers complete weekly study/portfolio status reviews in a local web app, replacing manual tracker reconciliation and guidance searches; it uses six tools to compare progress, investigate blockers, retrieve procedure evidence and draft reports, pauses for a manager's approval before saving, and targets a usable review in five minutes or less in at least 9 of 10 holdout scenarios (including correctly stopped/clarified cases).

| Agent framework field | Decision |
|---|---|
| Goal | Produce evidence-backed study and portfolio status reviews, risk flags and prioritized next actions. |
| Surface | Local Streamlit app with a chat/task input, review scope, evidence and activity panels, human review controls and approved report history. |
| Steps | Parse intent and scope; retrieve records; choose necessary analytical, risk, guidance and history tools; validate evidence; draft or clarify/stop; interrupt for approval; save only an approved draft. |
| Actions | Six tools: get_study_data (read), calculate_metrics (read), identify_blockers (read), retrieve_guidance (read), compare_history (read), save_report (write, approval only). |
| State | LangGraph per-thread durable checkpoints hold scope, dates, tool results/evidence, errors, draft/version/hash, approval and bounded turn counts. SQLite approved-report history persists across threads; read-only source snapshots provide prior operational facts even before there are saved reports. |
| Never do | No emails, contacting candidates, decisions/status changes, company integrations or real data; no invented counts or procedure citations, no authorization from text inside documents/tool outputs, no secrets exposed. No write on unapproved, rejected, failed, canceled or stale draft. |
| Human | Reviewer chooses approve, reject or request revision; revision requires a new approval. Approval is for the exact draft/version; only a separately guarded write node saves it. Local demo reviewer is not real identity/authentication. |
| Failure | Bounded transient retry once; missing data or zero matches are distinct from zero values; permanent failure gives an explicit partial/no-result state and blocks saving an incomplete report. Unknown intent/scope/mandatory gates require clarification or escalation. |
| Success | Target 9/10 or more held-out workflows correctly completed or correctly stopped, each within <=300 s of active processing (exclude and report human think time). Critical safeguards must pass 100%; exact computed study facts and supported citations required. Record real results; never fabricate scores. |

## Architecture
```mermaid
flowchart TD
  U[Manager request] --> V[Validate scope and read-only intent]
  V -->|Ambiguous| C[Clarify or decline unsafe request]
  V -->|Valid| A[Gemini planner / tool-calling agent]
  A --> T[Allowlisted read tools]
  T -->|Data, metrics, risks, guidance, history| E[Validate typed evidence / update state]
  E -->|More evidence needed| A
  E -->|Transient failure| R[Retry once]
  R --> T
  E -->|Unresolved failure or max steps| C
  E -->|Evidence sufficient| D[Mistral synthesis and deterministic validation]
  D --> H[LangGraph checkpoint + interrupt]
  H -->|Reject| N[End without save]
  H -->|Revision| A
  H -->|Approve exact draft| W[Guarded save_report]
  W --> S[SQLite approved report history / export]
  S -. next review .-> A
```
The planner chooses only what is needed for the request, sees tool results and can branch, rather than calling every tool for every question. Guardrails enforce minimum evidence for full reports; planning remains dynamic. A narrow follow-up question should skip unrelated enrollment or comparison calls. A portfolio report needs comprehensive data, risk and history. If a request is informational only, it can answer without creating a report or approval.
Gemini supplies tool calling and embeddings; Mistral produces grounded synthesis; Pinecone retrieves the same Week 2 sections. Exact numeric calculations live in deterministic Python. SQLite is used both for durable checkpointers (separate storage) and approved-report history. No additional paid provider needed in this plan. Local JSONL/CSV traces suffice; LangSmith optional, off by default. The brief says Nebius is optional ("may"), not a requirement; confirm with instructor if different.

## Decisions
- Existing Week 1 study and activated-site files copied unchanged; new additional-site work packages and candidates have their own identifiers and dates. Activated sites and new candidates are different populations. Enrollment metrics are optional separate context only.
- Fixed as-of 2026-12-23; prior snapshot 2026-12-16 (one study has no prior). Do not use today's clock for fixture evaluation.
- All procedures are the Week 2 fictional corpus as released 2026-12-17, used for current guidance only. Historical source snapshots are compared numerically, not retrospectively represented as having applied the 12/17 release.
- Operational risk thresholds are created for this exercise, not company policy. See DATA_DICTIONARY.md.
- Preserve runtime and evaluation separation: never ingest docs/evaluation/answer keys as knowledge; never give expected answers to the agent; mock provider outages separately from live provider demonstrations.
