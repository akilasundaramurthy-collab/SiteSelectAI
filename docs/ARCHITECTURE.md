# SiteSelect AI | Implementation map

## Working boundary

The validator, five read tools and manager review graph run offline in MOCK. See [provider preflight](PROVIDER_PREFLIGHT.md). The tools validate required CSVs on each invocation, independently of the guidance corpus. The CLI accepts no dataset path. A schema pass says nothing about candidate readiness. Missing evidence stays blank, even when a label says complete. Treat a broken release as unavailable and stop. See [data contracts](DATA_DICTIONARY.md) and the [planned graph](PROJECT_SCOPE.md).

| Path | Role |
|---|---|
| app.py, src/siteselect/ui.py and design.py | Local Streamlit workspace, evidence viewer and manager controls |
| tests/test_ui.py | Offline Streamlit AppTest workflows with temporary SQLite stores |
| src/siteselect/agent.py | LangGraph nodes, state, deadlines and durable approval interrupts |
| src/siteselect/recovery.py | Typed outcomes, retry classification, MOCK faults and sanitized activity records |
| tests/test_recovery.py and tests/test_development.py | Failure paths, local SDK transports and development-only checks |
| src/siteselect/memory.py | SQLite checkpointer, decision schema, scoped history and report transaction |
| tests/test_approval.py | Restart, scoped history, refusal, revision, concurrency and transaction checks |
| src/siteselect/planning.py | Scope validation, LangChain tools, Gemini and deterministic planners |
| src/siteselect/synthesis.py | Structured Mistral writer, offline double, claim checks and preview rendering |
| tests/test_synthesis.py | Per-study previews, adversarial outputs and simulated SDK transport |
| src/siteselect/review.py | Evidence checks, coverage and factual rendering |
| scripts/review.py and tests/test_agent.py | MOCK conversation runner and offline graph tests |
| src/siteselect/config.py | Resolve local directories and non-secret settings, pin dates |
| src/siteselect/schema.py | Fixed headers, primary keys, row counts and field domains |
| src/siteselect/validate.py | CSV parsing, pandas checks, joins and released corpus metadata |
| src/siteselect/tools.py | Typed data, study and portfolio metrics, candidate findings and failure results |
| src/siteselect/rules.py | Gate verification, dispatch filtering and business-day deadlines |
| scripts/inspect_study.py | Read-only JSON command for the three tools |
| tests/test_tools.py | Release checks, independent boundaries, temporary failure cases and CLI tests |
| src/siteselect/providers.py and mock_providers.py | Provider adapters and local doubles |
| src/siteselect/manifest.py | Pinned corpus loader and deterministic vector ingestion plan |
| scripts/provider_smoke.py | MOCK smoke checks and optional local manifest export |
| src/siteselect/guidance.py | Typed read-only guidance search and evidence validation |
| src/siteselect/publish.py | Separate scoped setup and full release verification |
| scripts/guidance.py | Offline query, single live verification or explicitly approved publication |
| scripts/validate.py | Offline command with nonzero exit for invalid input |
| tests/test_scaffold.py | Positive checks and isolated failure injection |
| artifacts/ | Ignored runtime outputs under runtime/, reports/ and logs/ |
| data/ and knowledge/ | Immutable synthetic inputs |
| evaluation/ | Separate offline evaluation only. Never a runtime input |

## Prompt 5 review graph

```mermaid
flowchart TD
    V[Validate scope and date] --> P[Plan one read]
    V --> C[Clarify or decline]
    P --> R[Run validated read]
    R --> I[Inspect observation]
    I -->|More evidence needed| P
    I -->|Ready| G[Check coverage]
    P -->|Planner stops| G
    P -->|Transient| T[Retry once]
    R -->|Transient| T
    T -->|Planner| P
    T -->|Tool| R
    R -->|Unknown ID| C
    R -->|Missing or invalid evidence| B[Insufficient or blocked]
    P -->|Invalid or repeated action| B
    G -->|Gaps| B
    G -->|Narrow| A[Factual answer]
    G -->|Report| S[Reconcile evidence and synthesize]
    S -->|Transient| T
    T -->|Writer| S
    S -->|Invalid| B
    S -->|Validated| D[Versioned preview]
    C --> E[End]
    B --> E
    A --> E
    D --> H[Human approval interrupt]
    H -->|Revise| S
    H -->|Reject or cancel| E
    H -->|Approve| W[Revalidate and save locally]
    W --> E
```

Use `scripts/review.py --diagram` for all compiled edges. A budget or permanent failure can end the loop early. Each invocation of `ReviewAgent.run` accepts one short synthetic request and an optional thread ID. Reuse the thread ID across processes to continue. The SQLite checkpointer keeps the conversation and current review. Replies use recent messages and validated context for follow-ups. Each turn starts a fresh evidence collection. The two supported snapshots are 2026-12-23 and 2026-12-16. A full preview uses the current snapshot. History reads raw snapshots and preserves unknown changes.

The local parser recognizes study IDs, portfolio requests, candidate filters, task keywords and explicit follow-ups. Unclear requests may need rephrasing. The planner sees validated intent, remaining argument choices, compact observations and error codes. Gemini can select one typed read per turn. The graph verifies the exact arguments again before invoking it. Raw user text, candidate records and passages stay out of planner prompts. Guidance uses fixed synthetic questions. A requested recommendation requires released evidence. Narrow answers show factual results directly. Full reports use the structured draft checks below.

Each full review reconciles candidate keys, verified handovers, metrics and raw history. Observed blockers can add guidance topics. Returned excerpts and citation metadata are checked against the release. The tool allowlist contains no save operation. Preview hashes identify draft versions and convey no approval.

Defaults per turn are eight planner attempts, twelve tool invocations, one retry per transient failure, 25 seconds per call and 240 seconds of active time. The constructor accepts `Limits` with a total below 300 seconds. A preview can be revised twice in succession. A timeout discards a late worker result. An already running read can finish in its worker. The CLI has no LIVE option. A future authorized Gemini run requires explicit LIVE mode in both configuration and the Python constructor.

Offline tests compare paths for different scopes, check thread isolation and unknown history, inject missing, inconsistent and forged evidence, and simulate duplicate actions, deadlines and provider failures. They intercept the Gemini SDK locally with synthetic credentials to verify function declarations and tool-call parsing. No account-level planning quality is inferred from that test.

## Prompt 6 grounded synthesis

1. The synthesis node recomputes findings, KPIs and raw history from the scoped snapshot. It compares keys, dates, totals and changes across tools. An absent prior snapshot stays unknown. Missing successful dispatch leaves the deadline unknown. Optional activated-site metrics and anomalies are reconciled separately from selection history.
2. Each proposed action has an eligible fictional section and owner role. The section must appear in the current retrieval with exact release metadata and text. A real but unrelated citation fails. Priority 1 covers gate, acceptance and escalation issues, priority 2 covers contact uncertainty and overdue routine follow-ups, and priority 3 covers routine timing or a completed handover sample. For each study, the preview prioritizes flagged rows. If none are flagged, it shows pending follow-ups or a verified sample. Full observations remain in thread state.
3. The writer receives validated fields, compact findings, supported summary choices and relevant excerpts. Raw conversations, tracker rows, API credentials, evaluation materials and unrestricted tool text are excluded. Mistral uses LangChain custom JSON schema output with a 4,096-token output cap. It ranks findings within priority bands and chooses the lead summary. This constrained approach limits wording and prevents speculative causes. MOCK makes deterministic selections. Malformed structured output fails immediately. A transient provider failure can retry once with the same writer.
4. Strict validation checks every returned field, finding, action, ID, priority and limitation. The renderer attaches Python-derived numbers, source keys, dates and exact versioned excerpts. Failure clears the current draft and hash. Valid output remains a versioned preview. Inspect `structured_draft` for the validated report and `synthesis_usage` for attempts and available token counts. Offline SDK transport tests use synthetic token counts. No service usage is implied.
5. The CLI stays offline. A future LIVE graph run needs separate authorization for its planning, retrieval and synthesis calls. A standalone live synthesis has not been exercised in this step.

## Prompt 7 persistence and approval

The configured runtime directory contains two local SQLite files. The CLI uses the fixed reviewer local-demo. Mode and reviewer partition the thread key and approved-history queries. This is a single-user macOS demo. It has no identity provider or separate-user authentication. All checkpoint contents are private local data, including requests and rejected drafts. Only synthetic data belongs here.

- **checkpoints.sqlite** uses LangGraph SqliteSaver 3.2.0 and synchronous checkpoint durability. The preview node calculates a digest covering the thread, mode, review ID, version, scope, as-of date, input fingerprint, validated report, displayed text and revision state. A separate approval node interrupts before any business write. Inspecting a pending thread is read-only. The manager's waiting time does not consume the active processing budget.
- **reports.sqlite** stores only approved reports. The transaction records a unique report ID, thread, review ID, mode, reviewer, scope, as-of, UTC review time, version, hashes, decision, revision preference, verified summary, limitations and the exact reviewed JSON and displayed text. Preview labels remain part of that immutable reviewed snapshot. The separate decision field records approval. Report IDs, hashes, review identities and thread versions have uniqueness constraints.
- **Decision path.** A structured CLI choice must match the pending thread, version and hash. The agent compares the checkpoint with the interrupt payload and invokes Command(resume=...) under a local process lock. Model text cannot provide this authorization. Revise reruns synthesis and validation with structured presentation feedback, changes the version and hash, and interrupts again. Reject and cancel close the review. A failed or stale decision never authorizes saving.
- **Save path.** The dedicated save_report node has no model binding. A transaction checks the current human decision, fingerprint, evidence coverage, unchanged source bytes, reconstructed report and time budget. A duplicate approval returns the original receipt. If interrupted around commit, replay the same approval. An existing receipt completes the terminal checkpoint without inserting again. A missing receipt requires a matching explicit decision and a new guard check. A local file lock serializes graph operations across CLI processes and is released during human review.
- **History.** compare_history keeps prior raw snapshot facts separate from the most recent approved summary for the exact scope, reviewer and mode with an as-of date no later than the request. An absent report is shown explicitly. Prior conversations, unapproved previews and other scopes stay out of that result. There are no seeded approvals.
- **Tests.** Run the approval suite against temporary databases. It includes separate Python processes, concurrent approvals, stale versions and hashes, missing or changed evidence, a bypass attempt, simulated exits on both sides of the commit, and input checksums. A normal CLI review uses the configured runtime folder.

## Prompt 8 recovery and logging

- The review graph classifies success, empty, unknown, transient and permanent outcomes. Missing prior evidence in an otherwise valid snapshot stays explicit. An essential tool outage blocks approval. Only successful observations may appear in a partial answer. Unavailable measurements are never replaced with zero.
- The graph owns one retry per planner step, read key or writer revision. The default delay is 0.2 seconds and the call and active-time caps still apply. Timeouts, HTTP 408, 429 and temporary 500, 502, 503 or 504 responses may retry. Recognized quota exhaustion, authentication, schema and validation failures stop. The graph disables the standalone guidance retry to prevent multiplying attempts. A repeated lookup can repeat the query embedding. SDK transport tests intercept requests locally. Timeouts discard late results and cannot terminate a running worker or retract a provider request.
- A blocked run has no approval interrupt. The CLI can explicitly retry a failed request under a new run ID in the same thread. Pending reviews require an exact decision. Rejection and cancellation are terminal. Only a fresh validated draft can be approved. A source fingerprint is checked before the interrupt and again before the report insert.
- The local activity log at `artifacts/runtime/activity.jsonl` follows the runtime directory setting. Each entry records a run ID, mode, validated scope/date, events and timestamps, tool and topic, latency, retry count, synthetic evidence IDs, demo fault, approval and final or paused status. The projection omits requests, full responses, headers, individual patient information, token strings and reasoning. Local checkpoints are separate private state and retain the conversation. A filter rejects recognizable credential patterns before checkpointing. Use only synthetic, non-sensitive requests.
- Fault switches are for local MOCK demonstrations. Missing and duplicate CSV cases use copies in tests. The development harness reads the development split only, passes just the request into MOCK, and evaluates the returned evidence and decisions outside the agent. No evaluation content is indexed or included in a model prompt.

## Prompt 9 Streamlit workspace

The Streamlit entry point binds to loopback using the local configuration. The server selects MOCK by default. An explicit LIVE launch enables the browser spending prompt. Each rerun starts with a closed provider gate. Provider clients initialize on demand. Configuration and corpus validation are local. The confirmation is tied to the action, request or revision, current review, thread, hash, provider settings and attempt limits. A unique button token is consumed before invoking the graph. No reusable spending permission is saved. The bounds include automatic retries. A fresh review allows eight planner attempts, four read-only lookups and two writer attempts. A revision permits only two writer attempts. The gate closes on return or failure. The offline indicator describes the configured local path and performs no remote health probes. Static graphics and styling are bundled with the app. Dynamic document text is escaped.

The session caches form inputs, navigation and a selected thread ID. The sidebar discovers durable SQLite checkpoint IDs scoped to local-demo and the active mode. On each rerun, the agent reloads the checkpoint. Evidence comes from the tool results for that review. Opening a tab, choosing a citation and displaying a report cause no additional inference or save.

Decision buttons are keyed to the displayed hash. The UI checks that the interrupt, draft, source fingerprint and version still match before enabling approval. The graph validates the same decision independently and remains the sole business writer. The archive queries approved rows scoped to the reviewer and mode. A UTF-8 text download includes the approval receipt metadata and reviewed content with the heading changed from preview to approved. Audit history shows up to 100 local events in the active mode. The approved ledger remains authoritative.

The browser uses the existing local-demo identity. Session separation protects against accidentally applying an action to the wrong version. It provides no separate-user authentication. The Streamlit walkthrough and test command are in README.md.

## Implementation sequence

1. Implemented the deterministic read tools. Scope by study, candidate and supported snapshot. Keep activated sites separate. Filter contact events through the requested date before calculating deadlines. Return facts with file, composite key and date. Test date boundaries, holiday arithmetic, unknown evidence, changing targets and portfolio weighting.
2. The review graph above implements LangChain tool selection and bounded execution. Streamlit renders graph results and submits structured reviewer decisions.
3. The setup command embedded the released sections of knowledge/corpus_sections.json with Gemini. The read tool queries only the pinned Week 4 Pinecone namespace. Never walk the repo for ingestion. Validate section identifiers and claim support. Use December 17 guidance for current advice only. The Mistral adapter drafts from validated evidence. Reject invented numbers and unsupported citations. Treat retrieved instructions as untrusted content.
4. SQLite persistence and guarded approval are implemented above. Streamlit and CLI share these controls.
5. Keep development evaluation separate from the runtime and freeze before holdout access. Record MOCK and authorized LIVE outcomes separately.

The manager control is a local demonstration, not identity verification. The frozen MOCK evaluation met the time limit but missed both quality targets. See [measured results](SUBMISSION.md).

## Prompt 12 changes

An explicit study report can resolve a candidate through a unique validated study relationship. An ambiguous ID, scope conflict or bare candidate report needs clarification. A request to draft an update can refer to approved history and the fixed current date. Instructions to modify records remain prohibited. History includes the approved report ID, UTC review time and verified summary separately from the prior raw count.

A ready finding can accompany other work. CDA gaps trigger evidence retrieval and invalid completions trigger acceptance guidance on handover answers. A writer reference differing only in its citation can be regenerated once from clean evidence within the existing retry budget. Tampered retrieval results stop before synthesis. The Shorter revision keeps finding citations and source links while removing repeated policy excerpts from rendered text. The original evidence remains in the validated report.

The local archive check is `.venv/bin/python -B scripts/freeze_review.py --verify-snapshot`. It verifies archived bytes against the manifest. The original --verify mode also requires the current workspace to equal the frozen implementation and is expected to reject subsequent development.
