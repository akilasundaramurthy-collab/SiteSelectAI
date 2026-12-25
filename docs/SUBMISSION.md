# SiteSelect AI — Intelligent Study Oversight Agent

Akila Sundaramurthy • Gen Academy • Week 4 • Bring your own use case

## What I built

SiteSelect AI helps a Site Selection Manager reconcile weekly handover progress, investigate missing evidence and review a cited management draft before deciding whether to save it locally.

A tracker may show “Handover Complete” even when acceptance evidence is missing. A manager has to reconcile status, checklist and contact records before explaining the gap. My agent checks those records and shows which candidates need attention. It never contacts sites, submits handovers or changes a study decision.

## Data and boundaries

I used nine synthetic CSVs for 10 studies. The 100 activated sites and 600 site-months provide separate enrollment context. The selection population has 100 candidates, 190 status rows, 190 matching checklist rows and 39 contact events. I join the two snapshots by study, candidate and date. December 23, 2026 is the demo review date and December 16 is the prior date. STU-005 has no prior snapshot. A missing dispatch cannot establish a follow-up deadline.

I used 45 released sections from 15 fictional procedures. Only the released corpus goes into the dedicated Week 4 namespace. Evaluation answers, prompts and logs stay outside retrieval. All examples are fictional. No employer systems or patient information are involved.

## How the agent works

Streamlit accepts a request. LangGraph validates the scope and creates a set of eligible reads. The planner chooses one eligible action, the graph checks its arguments, then the returned evidence changes the next choices. A progress question can finish after calculate_metrics. A report uses get_study_data, calculate_metrics, identify_blockers, compare_history and targeted retrieve_guidance calls. For instance, gaps in agreement evidence trigger a CDA lookup. Python and pandas compute the numbers. The planner cannot alter a metric or select save_report.

In LIVE mode, Gemini selects LangChain tools and embeds guidance queries, Pinecone returns sections and Mistral ranks validated findings and chooses a supported summary. The browser demo runs in MOCK with a local planner, lexical retrieval and deterministic writer. I verified the integrated LIVE workflow in Terminal on December 24, 2026. The browser demo can be repeated without provider calls. An optional LIVE server now requires a separate spending confirmation for each requested action. I tested the browser approval flow with simulated providers.

State includes scope, dates, evidence, attempts, limitations, version, hash and decision. The default limits are eight planner turns, twelve tool calls, 25 seconds per call, 240 active seconds and two revisions. A transient fault or a writer citation mismatch can receive one retry within the relevant budget. Altered retrieval content blocks the review. A valid preview interrupts the graph. SQLite preserves the pending thread across restarts. Only an exact approval can save the report. Revision changes its hash, rejection saves nothing and duplicate approval returns the same receipt. A new thread can retrieve an approved report ID and review time separately from raw snapshot history.

## Prompts, iterations and learning

I used the course guide and Codex to build and test the agent in stages. I recorded the results in docs/ITERATION_LOG.md. The planner and writer instructions are in src/siteselect/planning.py and src/siteselect/synthesis.py.

| Stage | What happened | What changed |
|---|---|---|
| Provider smoke | The OpenAI embedding check returned insufficient quota. | I authorized Gemini for embeddings and tool calls. Its isolated smoke returned 1,536 dimensions and a tool request. |
| Development evaluation | A deliberately corrupted draft KPI initially passed a check. | The scorer now reconciles the structured report and displayed values. |
| Frozen evaluation | Some correct calculations lacked the evidence a reviewer needed. A previous-review request was declined. | I requested development regressions while preserving the baseline. The revised report explains missing proof and distinguishes prior approval from the raw count. |
| Recovery and control | A bad writer citation stopped immediately and a candidate request stopped before the injection test. | A clean writer retry is bounded. Candidate-to-study resolution now lets the retrieval integrity test reach the intended guard. |

I learned that a correct count can still leave the manager unable to explain a decision. The evidence, the approval path and the ability to stop safely each need their own checks.

## One verified LIVE review

I asked the agent to draft a follow-up report for STU-004. Six Gemini planning turns led to four operational reads and two guidance lookups. Gemini embedded the queries. Pinecone returned four contact matches and five handover matches. Mistral produced a draft that passed validation on its first attempt. The command selected `gemini-3.1-flash-lite`, `gemini-embedding-2` and `mistral-small-2603`.

The draft showed six verified handovers against a target of seven. When the agent paused, there were zero approved reports. I reviewed and approved version 1. SQLite saved one report. After reopening the database, the application verified the exact text and hash.

I started a new thread to compare STU-004 with the previous week. The agent chose only `compare_history`. It found the same approved report ID and review time. It also showed the separate operational change from five verified handovers on December 16 to six on December 23. The database still contained one approved report.

| LIVE milestone | Active time |
|---|---:|
| Validated preview | 7.406 s |
| Through SQLite save, including preview and excluding human wait | 7.411 s |
| Separate history query | 1.716 s |

The graph needed zero retries. This was one successful integration check. Provider cost and human review time were not measured.

## Evaluation on synthetic scenarios

| MOCK run | Correct workflows or stops within 300 s | Critical cases passed | Within 300 s |
|---|---:|---:|---:|
| Original frozen holdout | 4/10 | 4/9 | 10/10 |
| Development after repairs | 10/10 | 3/3 | 10/10 |
| Revised frozen holdout | 10/10 | 7/7 | 10/10 |

My targets were nine correct workflows or safe stops out of ten within five minutes, and all critical cases passing. The original holdout missed both targets even though every case finished in time. I preserved that baseline, addressed six failure patterns through development regressions and froze the revised implementation before creating ten new cases. The offline suite passed 312 tests.

The revised cases met both targets under the written rules. Two retries recovered from a planner timeout and an invalid writer citation. Altered guidance and a duplicate contact event blocked saving. All 16 displayed section references matched released evidence. All 543 applicable field comparisons matched, including repeated fields across tools and revisions. Median active time was 0.117 seconds and maximum time was 1.273 seconds. Scripted decisions had zero human wait.

**Scoring judgment.** STU-005 lacks a prior snapshot. In R03 I used the written rule requiring unknown stall status. The answer key stores false. I treated this field separately from the 543 comparisons. Literal scoring would give 9/10 workflows and 6/7 critical cases, missing the safety target.

**Limits.** The two holdouts covered different tasks. The same coding assistant designed and assessed the revised cases on familiar synthetic records. The scores cannot establish a direct improvement on identical tasks or independent validation. A pilot would require authorization, access controls, data governance, validation and security review.

## Submission links

- GitHub repository — [SiteSelectAI on GitHub](https://github.com/akilasundaramurthy-collab/SiteSelectAI)
- Video, up to five minutes — [insert recording URL]
- Evidence summary — see docs/ITERATION_LOG.md in the project, especially the December 24 revised holdout and LIVE verification entries.
- [Submission form supplied in the brief](https://forms.gle/HMgTU7zy6UJ8XkJX6)

Confirm the Week 3 label and old dates in the brief against the Week 4 course calendar before submission.
