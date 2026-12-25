# SiteSelect AI — Intelligent Study Oversight Agent
**Gen Academy Week 4 | Bring your own use case | LangChain + LangGraph**

SiteSelect AI helps Site Selection Managers verify weekly handover progress, investigate blockers and approve a cited local report. This Week 4 Streamlit project uses synthetic data and defaults to offline MOCK. [Launch with LIVE providers](#live-browser-reviews) for individually approved requests.

[Setup](#setup) · [Launch](#launch) · [Project write-up](docs/SUBMISSION.md) · [Demo script](docs/DEMO_AND_RELEASE.md) · [GitHub checklist](docs/GITHUB_PUBLISHING.md) · [Iteration log](docs/ITERATION_LOG.md)

## How a review works

```mermaid
flowchart LR
    A[Request] --> B{Validate scope}
    B -->|unclear or unsafe| C[Clarify or decline]
    B --> D[Choose eligible read]
    D --> E[Check evidence]
    E -->|more needed| D
    E -->|unsafe or exhausted| F[Block saving]
    E -->|narrow question| G[Answer]
    E -->|report| H[Reconcile and validate draft]
    H --> I{Manager decision}
    I -->|revise| H
    I -->|reject or cancel| J[Close without saving]
    I -->|approve exact version| K[Guarded SQLite save]
    K -. approved history .-> D
```

LangGraph checkpoints preserve threads. In MOCK, local planning, lexical retrieval and a deterministic writer exercise the control flow. The separate LIVE graph uses Gemini tool calling and embeddings, Pinecone retrieval and Mistral structured synthesis. Python computes every KPI.

## Verified LIVE workflow

On December 24, 2026, one bounded [Terminal review](scripts/live_review_once.py) passed end to end for **STU-004**. Streamlit now also supports approved LIVE actions. The regular review CLI stays MOCK-only. You can explore the app without API keys.

1. Gemini selected four operational reads and two guidance lookups. Gemini query embeddings and Pinecone returned four contact matches and five handover matches in the Week 4 namespace.
2. Mistral produced a validated draft on its first attempt. The review showed **6 of 7 verified handovers**, up from 5 on December 16 to 6 on December 23.
3. The preview paused with zero approved reports. After human approval, SQLite stored exactly one version 1 report. Reopening the database confirmed the exact draft and hash.
4. A new thread used only `compare_history`. It returned the same approval ID and timestamp alongside the raw change of +1. The approved count stayed at one.

Active time was **7.406 s to preview**, **7.411 s through saving** and **1.716 s for the separate history query**. The save time includes drafting and excludes human wait. There were zero graph retries. Provider costs were unmeasured. This single integration check is separate from the offline scores. See the [iteration log](docs/ITERATION_LOG.md) for the configured models and verification method.

## Evaluation

| Synthetic MOCK run | Correct workflows or stops within 300 s | Critical cases passed | Within 300 s regardless of outcome |
|---|---:|---:|---:|
| Original frozen holdout | 4/10 | 4/9 | 10/10 |
| Development after repairs | 10/10 | 3/3 | 10/10 |
| Revised frozen holdout | **10/10** | **7/7** | 10/10 |

The revised holdout met the 9/10 workflow and 100% critical-case targets under the written rules. **Scoring caveat for R03** — STU-005 has no prior snapshot. The [data dictionary](docs/DATA_DICTIONARY.md) requires unknown stall status, while the answer key stores false. Literal matching would yield **9/10 workflows and 6/7 critical cases**, missing the safety target.

All 16 displayed citation references matched released evidence. All 543 applicable field comparisons matched, including repeated fields and excluding the separate R03 judgment. Median active time was 0.117 s and maximum was 1.273 s. The revised suite passed 312 offline tests.

The original and revised freezes used different scenarios. The same assistant designed and reviewed the revised cases using familiar synthetic inputs. Scripted decisions involved zero human wait. These results do not establish a measured improvement on identical cases, independent validation or production performance.

## Project map

See [the implementation map](docs/ARCHITECTURE.md) and [data dictionary](docs/DATA_DICTIONARY.md). The project uses synthetic evidence throughout.

- data/: nine linked CSVs. Three original Week 1 CSVs are preserved byte-for-byte; six new fictional operational tables include 100 additional site candidates, 190 status/gate snapshots each, 39 contact events, ten work packages and a team holiday. CAND-* are not SITE-*.
- knowledge/: all 15 original Week 2 fictional text documents, 45 labeled sections (JSON), document register. Index only the released section JSON, not evaluation, docs, README or examples.
- docs/PROJECT_SCOPE.md: one-liner, agent framework, six tools and architecture.
- docs/DATA_DICTIONARY.md: keys, fixed dates, metric definitions, risk rules and caveats.
- evaluation/: 10 development scenarios and a results template. The two 10-case holdouts, fixture answer key, case-specific runners and scoring scripts, and freeze archives remain private. Only development scenarios can be reproduced from this checkout. Use fresh cases for future validation. Do not ingest any evaluation assets or supply them to the runtime planner.
- docs/SUBMISSION.md covers the framework, data, prompts, tests and limitations.

All data is synthetic training material, not ICON policy or production information. The agent never contacts sites, changes decisions or submits handovers. The only business write is saving a manager-approved report. A live model and Pinecone index require your own credentials and explicit scoped setup authorization. The course document uses Week 3 numbering and old dates; follow your actual course calendar.

## Launch

From the Starter kit directory on your Mac, start the local server in the prepared environment.

```sh
PROVIDER_MODE=MOCK .venv/bin/python -m streamlit run app.py
```

Open [SiteSelect AI on this Mac](http://127.0.0.1:8501) or use the local URL printed by Streamlit if that port is busy. Keep Terminal open. Stop the server with Control-C. MOCK needs no credentials and runs locally.

### LIVE browser reviews

In a Terminal where GEMINI_API_KEY, MISTRAL_API_KEY and PINECONE_API_KEY are already exported, run the following from the project root. Keep credentials out of browser inputs. This starts a separate loopback server on port 8502. The environment overrides apply only to this process.

```sh
PROVIDER_MODE=LIVE \
GEMINI_CHAT_MODEL=gemini-3.1-flash-lite \
GEMINI_EMBEDDING_MODEL=gemini-embedding-2 \
MISTRAL_CHAT_MODEL=mistral-small-2603 \
PINECONE_INDEX=siteselect-knowledge \
PINECONE_NAMESPACE=siteselect-week4-2acf0a2b0d135d9d4d78 \
LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

1. Open [LIVE on this Mac](http://127.0.0.1:8502) and check the LIVE badge. Startup performs local checks only. If settings are missing, fix them in Terminal and restart. No keys are entered in the app.
2. Try “Draft a follow-up report for STU-004.” Choose **Run review** to see the request, provider settings and spending limits. Choose **Cancel paid request** to stop without inference or **Approve paid calls once** to proceed. Only use synthetic requests.
3. One approval covers the displayed action including bounded automatic retries. A review, follow-up or manual retry allows at most eight Gemini planning calls, four guidance lookups with Gemini embeddings and Pinecone reads, and two Mistral drafting attempts. A revision allows only two Mistral attempts. These are application limits. Prices depend on usage. Each new action needs fresh approval.
4. Inspect the evidence and draft. **Approve & save** saves the reviewed version in local SQLite. Reject, cancel, navigation and downloads use no paid calls. LIVE and MOCK history are separated by mode. The previous one-time Terminal test used a separate database.
5. Stop the LIVE process with Control-C. Keep the server local on a trusted Mac. Anyone who can reach the app can use the demo reviewer controls. No ingestion or remote write is available through the UI.

The LIVE browser path was exercised offline with simulated providers. The verified real-provider run above used Terminal.

### Offline walkthrough

In MOCK, choose **New review → Offline demo examples**, select a prompt and click **Run review**. The [five-minute walkthrough](docs/DEMO_AND_RELEASE.md) uses Example 6, then two manual STU-002 prompts for outstanding COI and DD checks and follow-up cadence. Use the [color-coded presenter PDF](docs/SiteSelect-AI-Demo-Script.pdf) to rehearse. The prompt guide includes all eight examples and the recovery bonus. Start a new review for each selection.

- Compare **1 · Simple planning** with **6 · Full agent loop**. Open **Activity** and follow **Remaining reads** after each inspection. The first prompt uses one read and the portfolio report uses eight.
- Examples **2–5** cover clearance gaps, unsupported completion, a requested reply date and missing evidence.
- For **7a**, review and revise the draft. Only approve if you want to store the exact version locally. Open **7b** in a new review to compare approved history with the raw snapshot change.
- **8** demonstrates a refusal without tool calls. **Bonus** simulates a single data timeout for the unchanged example with default selectors. The agent retries before pausing for approval. Cancel to finish without saving.

For a persistent failure, see the [timeout CLI example](#prompt-8--try-a-safe-recovery-offline). Keep real data and credentials out of requests. Local checkpoints retain synthetic requests.

## Prompt 10 | Evaluate the development split

Run from the Starter kit folder. The harness executes the actual review graph in a separate temporary SQLite workspace for every case. The development scenarios are outside the app and its provider prompts. Only the synthetic request goes to the graph. Scripted reviewer decisions use the returned interrupt. No expected result is supplied to a model or used to construct an answer.

```sh
PROVIDER_MODE=MOCK .venv/bin/python -B scripts/evaluate.py --split development --mode mock
PROVIDER_MODE=MOCK .venv/bin/python -B -m pytest -q tests/test_evaluation.py
```

Each run prints an ID and creates an ignored `artifacts/development/<RUN_ID>/` directory. To run a subset, append one or more `--case DEV02` options. Unselected cases are marked skipped, with blank score cells. Failed attempts count in the denominator.

- **observations.json** includes the attached requirements, observed tool evidence, trace, draft or answer, status, decision checks and counts. Review the actual claims against the available evidence and quoted policy language.
- **reviews.json** starts with blank judgments. For each executed case record the reviewer, a specific rationale and a boolean supported value. Preserve the trace ID and evidence digest. A reviewer should mark unsupported claims false even if the expected section appears.
- **results.csv** follows the supplied column order with extra fields for counts, status, safeguards and claim review. **report.md** summarizes outcomes, skipped cases, checks and trace samples. Automated success stays pending overall until the claim judgment is recorded. A negative judgment cannot be overridden by passing automated checks.

After reviewing a new run, enter the exact printed ID and regenerate its report locally. Finalization rechecks the evidence and does not execute the graph.

```sh
printf 'Run ID > ' && read -r RUN_ID
PROVIDER_MODE=MOCK .venv/bin/python -B scripts/evaluate.py --split development --mode mock --finalize "$RUN_ID"
```

The optional LIVE path in `scripts/evaluate.py` remains unverified. The completed LIVE test used `scripts/live_review_once.py` with a human decision. The development evaluator requires matching LIVE environment mode, explicit authorization, one selected eligible non-fault case and an inference cap between 1 and 20. A slot covers a planner call, writer call or guidance lookup attempt, including retries. The cap is an attempt count, not a financial limit. An authorized guidance lookup also uses Pinecone read operations. The fault cases are MOCK only. No holdout split is implemented in this harness.

## Prompt 8 | Try a safe recovery offline

From the Starter kit folder, simulate a persistent guidance lookup timeout. This MOCK-only demo uses synthetic data. The CLI shows a blocked result, partial observations, the retry count and a thread ID. It offers no approval choice.

```sh
PROVIDER_MODE=MOCK .venv/bin/python scripts/review.py --mock-fault pinecone_timeout "Draft STU-002 report"
```

Copy the returned thread ID into the following prompt. The second command starts a new run in the same thread with the fault disabled. A valid preview still requires a separate human decision.

```sh
printf 'Blocked thread ID > ' && read -r THREAD
PROVIDER_MODE=MOCK .venv/bin/python scripts/review.py --thread "$THREAD" --try-again
```

Other available demo faults are `data_timeout_once`, `empty_guidance`, `invalid_writer_json` and `invalid_citation`. The switch is accepted only on a fresh MOCK request. For a disposable regression run, use the tests below. The CLI itself saves local checkpoints and an activity log in the configured runtime directory.

```sh
PROVIDER_MODE=MOCK .venv/bin/python -B -m pytest -q tests/test_recovery.py tests/test_development.py
```

See [recovery and logging](docs/ARCHITECTURE.md#prompt-8-recovery-and-logging) for retry limits and privacy boundaries.

## Prompt 7 | Review and approve locally

From the Starter kit folder, start a fresh synthetic review. The CLI runs only in MOCK. Each new conversation gets a random thread ID. Multi-request commands pause at the first approval interrupt.

```sh
export PROVIDER_MODE=MOCK
.venv/bin/python scripts/review.py "Draft STU-002 report"
```

Read the proposed actions, KPI sources, limitations and quoted fictional sections in the preview. Copy the returned thread_id, version and report_hash into the three prompts below. These are review identifiers, never API credentials. Reopen the pending review even after restarting Terminal.

```sh
printf 'Thread ID > ' && read -r THREAD
printf 'Version > ' && read -r VERSION
printf 'Report hash > ' && read -r HASH
PROVIDER_MODE=MOCK .venv/bin/python scripts/review.py --thread "$THREAD" --show
```

Choose **one** action after reviewing. The following command requests an action-focused revision. Use `progress_first` to lead with progress or `shorter` to retain section references while omitting repeated excerpts. Full evidence remains available in Guidance. A revision returns a new preview and requires a fresh decision. Repeat the three prompts with the new identifiers before approving. Up to two revisions are available.

```sh
PROVIDER_MODE=MOCK .venv/bin/python scripts/review.py --thread "$THREAD" --version "$VERSION" --hash "$HASH" --decide revise --feedback actions_first
```

To close a pending review without saving, choose `reject` or `cancel`.

```sh
PROVIDER_MODE=MOCK .venv/bin/python scripts/review.py --thread "$THREAD" --version "$VERSION" --hash "$HASH" --decide reject
```

**Only run the next command if you approve the exact pending preview.** This writes one management report to the local approved-history database.

```sh
PROVIDER_MODE=MOCK .venv/bin/python scripts/review.py --thread "$THREAD" --version "$VERSION" --hash "$HASH" --decide approve
```

A saved response includes a receipt and before/after counts. Repeating the same approval for the current version returns the existing receipt. Start another thread to check scoped history, inspect the graph or run the offline tests.

```sh
PROVIDER_MODE=MOCK .venv/bin/python scripts/review.py "Compare STU-002 with last week"
PROVIDER_MODE=MOCK .venv/bin/python scripts/review.py --diagram
PROVIDER_MODE=MOCK .venv/bin/python -m pytest -q tests/test_approval.py
```

The default storage directory is `artifacts/runtime/`. The local demo reviewer owns this workspace. Anyone with access to its files can read the synthetic checkpoints. Keep real data and credentials out of requests. See [approval safeguards](docs/ARCHITECTURE.md#prompt-7-persistence-and-approval) and [synthesis safeguards](docs/ARCHITECTURE.md#prompt-6-grounded-synthesis).

## Setup

From the project folder containing this README, use the prepared Python 3.12 environment. No keys, activation, Streamlit server or network access are required for these checks.

```sh
.venv/bin/python scripts/validate.py
.venv/bin/python -m pytest -q
.venv/bin/python -m pip check
```

The validator checks nine CSV contracts, 100 current and 90 prior candidate snapshots, 15 registered documents and 45 released sections. It exits nonzero for structural failures. Review dates are fixed at 2026-12-23 and 2026-12-16. STU-005 lacks prior history. Unknown evidence and missing dispatches remain unknown. See [implementation map and test plan](docs/ARCHITECTURE.md) and [iteration log](docs/ITERATION_LOG.md).

### Environment and dependency setup

The verified local environment uses Python 3.12.16 and standard-library SQLite 3.55.0. The machine default was 3.14. The prepared .venv includes the full stack and the editable siteselect-ai 0.1.0 package. [Resolved versions](requirements-resolved.txt) records 101 installed packages including pip, excluding the editable project. The snapshot is specific to this Python 3.12 macOS arm64 environment. The original requirements-scaffold.txt covers only the offline validator. Package checks, imports and an in-memory LangGraph SQLite checkpoint check passed. Earlier provider and publication checks are recorded in the iteration log. Graph planning and structured drafting passed offline tests and one bounded LIVE workflow.

For a **new checkout**, use Python 3.12. The install steps below require package downloads unless a complete wheel cache is available. Run only when dependency setup is authorized. For the existing environment skip the first line.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -c requirements-resolved.txt -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python scripts/validate.py
.venv/bin/python -m pytest -q
```

For the CSV validator and deterministic tools alone, install with `.venv/bin/python -m pip install -r requirements-scaffold.txt` in place of the full install command and run pytest with `tests/test_scaffold.py tests/test_tools.py`. The provider tests require the full stack. To work offline with previously downloaded wheels add `--no-index --find-links /path/to/wheels` to the install command.

### Provider boundary

MOCK is the default. The validator stays offline in either mode. Provider checks require both LIVE and an explicit per-run approval flag for network access. The default command runs local doubles. See [live preflight scopes](docs/PROVIDER_PREFLIGHT.md). Separate approval is required before live setup or spending. The example shows the planned key names and non-secret settings. Leave keys blank. The CLI uses process variables and never loads a .env file. Only the authorized live path requests API credentials. Keep any future credentials local and untracked.

Only synthetic inputs belong here. Saved reports stay in the ignored local runtime directory.

## Inspect synthetic study data offline

Run from the folder containing this README. Each command prints JSON to stdout. No report is saved.

```sh
export PROVIDER_MODE=MOCK
.venv/bin/python scripts/inspect_study.py metrics portfolio
.venv/bin/python scripts/inspect_study.py blockers STU-004
.venv/bin/python scripts/inspect_study.py data STU-001 --as-of 2026-12-16
.venv/bin/python scripts/inspect_study.py metrics STU-008 --enrollment
```

The Python entry points in `siteselect.tools` are `get_study_data`, `calculate_metrics` and `identify_blockers`. Each takes a scope of `portfolio` or one exact study ID and an optional ISO snapshot date. The first two accept `include_enrollment=True`. Output dataclasses convert to JSON-compatible dictionaries with `dataclasses.asdict`.

- Data includes current and comparison rows separately, joined by study, candidate and snapshot, with contacts through the selected date. Counts describe scoped source rows, including comparison rows. Blank evidence is preserved.
- Metrics use verified handovers and date-specific targets. The prior portfolio returns partial coverage for nine studies and excludes the unavailable study from both numerator and denominator. No older baseline is inferred. Optional enrollment scans source history for anomalies and aggregates only the latest complete month.
- Blockers include every scoped candidate, failed gates, evidence references, event IDs and due dates where applicable. Use the data command for the original evidence fields. Overdue business days exclude the due date and include the review date when it is a working day.
- Invalid scope/date, no matches, unknown snapshot and unavailable sources are distinct JSON failures with exit code 1. A successful calculation can still have limitations and high-risk findings. No result authorizes a site decision.

Example excerpt from `metrics portfolio` on the supplied release

```json
{
  "as_of": "2026-12-23",
  "candidate_count": 100,
  "verified_complete": 48,
  "target": 70,
  "target_gap": 22,
  "progress_pct": 68.57,
  "risks": {"On Track": 1, "High": 5, "Medium": 4}
}
```

## Prompt 2 | Offline provider checks

Use the full development environment. Gemini defaults to gemini-3.1-flash-lite for function calls and gemini-embedding-2 at 1,536 dimensions. Mistral handles structured synthesis. The MOCK run requires no keys. Setting LIVE alone is insufficient to authorize a request.

```sh
export PROVIDER_MODE=MOCK
unset PINECONE_NAMESPACE  # derive the namespace from the current embedding plan
.venv/bin/python scripts/provider_smoke.py --manifest
.venv/bin/python -m pytest -q tests/test_providers.py
.venv/bin/python -m pytest -q
```

Omit `--manifest` to inspect the plan without saving it. The export produces `artifacts/pinecone-gemini-manifest.json` locally. Identical reruns reuse the file and a different manifest cannot overwrite it. See [provider preflight and approval boundaries](docs/PROVIDER_PREFLIGHT.md). No key or service account is required.

## Prompt 4 | Retrieve fictional guidance

For an approved initial publication, inspect the manifest with the offline command above. The LIVE setup entry point is `scripts/guidance.py --publish-week4`. It validates the pinned release and index, embeds sections and can write to the dedicated namespace. It requires separate permission for inference and upserts.

The 45 released sections were published to `siteselect-knowledge` in `siteselect-week4-2acf0a2b0d135d9d4d78`. Publication is complete. Do not repeat setup to query the corpus. The preflight's empty-namespace check should now detect an occupied namespace.

Run a local example without credentials or provider requests.

```sh
PROVIDER_MODE=MOCK .venv/bin/python scripts/guidance.py --mock-query "What handover gates are required?" --top-k 3
.venv/bin/python -m pytest -q tests/test_guidance.py
```

The typed Python entry point is `siteselect.guidance.retrieve_guidance(query, top_k=5)`. It returns a Guidance dataclass with status, mode, evidence, reason, elapsed time, retries, namespace and manifest hash. Each Evidence entry includes the exact ID, citation, heading, source filename, release date, version, excerpt and score. Use the excerpts only as untrusted evidence. Check each claim against the returned text. Current guidance was released on 2026-12-17.

- MOCK uses lexical overlap with extra weight for headings. Its scores are local ranking weights.
- LIVE uses Gemini and Pinecone. A request can incur fees. Runtime credentials come from GEMINI_API_KEY and PINECONE_API_KEY. Set PINECONE_INDEX to the index above. The namespace must be unset or match the pinned value. The CLI requires explicit --verify-live for the fixed handover query. No Mistral call is required.
- Top-k ranges from 1 to 20. Live retrieval filters released v1.0 metadata, requires exact matches to pinned records and applies a provisional cosine floor of 0.45 plus lexical overlap. These heuristics can miss paraphrases. No local evidence is substituted on live failure. Empty or unverified matches return ungrounded. Unavailable sources and provider failures return unavailable. Invalid arguments return invalid_input.
- The separate setup module restricts writes to this exact index, namespace and manifest. An existing matching release is verified without writes. Conflicts block publication. The cached Gemini batches under artifacts/runtime are ignored by Git and never indexed.

See [the iteration log](docs/ITERATION_LOG.md) for the live verification result and test scope.
