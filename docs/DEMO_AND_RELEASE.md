# SiteSelect AI | Five-minute MOCK demo

**Portfolio review • Outstanding COI and DD checks • Follow-up cadence**

## Before recording

From the Starter kit folder, run this command.

```sh
PROVIDER_MODE=MOCK RUNTIME_DIR=artifacts/demo-rehearsal .venv/bin/python -m streamlit run app.py --server.port 8501
```

Open [the local app](http://127.0.0.1:8501). Hide notifications and personal paths. The two STU-002 questions are manual prompts. Copy them before recording.

## 0:00 - 0:30 | Introduce the weekly review

**Setup** Confirm **MOCK · Offline**. Keep **From request** and **23 Dec 2026** selected.

**Say** Hi, I’m Akila, a Site Selection Manager. Every week, I need to understand study progress, identify blockers and determine what requires management attention.

**Say** I built SiteSelect AI to help with this process. Today, I’ll show how it plans, gathers evidence, evaluates its findings and asks for human approval. I’m using synthetic data in offline MOCK mode. The planner, search and writer all run locally.

## 0:30 - 1:15 | Run the portfolio report

**Click** **New review** → **Offline demo examples** → **6 · Full agent loop**.

**Say** I’m going to run this prompt. “Review all 10 studies and draft a weekly management report.”

**Click** **Run review**. Point to **8 tool calls** and cycle **1** under **Agent loop**.

**Say** Here are the eight tool calls from the review we just ran. Each cycle has three parts. **Plan, Read and Inspect.** Python first checks my request and identifies the evidence I need. Then the planner chooses a tool.

**Show** Cycle **1** selects **get_study_data**. Select **2** to show **calculate_metrics**.

**Say** In cycle one, the agent loads candidate records and supporting checklists. Read shows the candidate count. In cycle two, Python calculates progress from those records. **48 of 70 handovers are verified.**

## 1:15 - 2:05 | Inspect what’s missing

**Click** Point to **Inspect** in cycle **2**. Select **3** and hold on **2 → 5 remaining**.

**Say** Watch the Inspect card. After the calculation, two checks remain, blockers and history. I’d expect the list to get shorter. Instead, after the blocker check, it grows to **five**. Why?

**Say** We still need history, and the findings raised four new questions. What are the handover rules? When should we follow up? When do we escalate repeated attempts? And what confidentiality agreements are required?

**Click** Select **4** for history, **5** for handover guidance, then **8** for the final check.

**Say** I’ll walk through the rest of the loop. LangGraph keeps the results between steps. When nothing is missing, the agent checks coverage, validates the draft and **waits for my decision**.

## 2:05 - 2:50 | Trace a recommendation to evidence

**Click** **Evidence** → **Inspect candidate** → **CAND-017**. Then **Guidance** → **Released section** → **DEMO-GUI-08-S2**.

**Say** Let’s trace one recommendation back to the evidence. This candidate has two sent follow-ups. The guidance says to check the contact details and consult the manager before another attempt. I can see why the agent flagged this for review.

**Click** Return to **Draft**. Scroll to **Manager decision** and click **Reject**.

**Say** Across ten studies, 48 of 70 handovers are verified. I’ve rejected this portfolio draft. The review activity is still available, but no approved report was created.

## 2:50 - 3:40 | Check outstanding COI and DD items

**Click** **New review**. Paste the question below into the request box and click **Run review**.

**Prompt** Check outstanding COI and DD blockers for STU-002.

**Say** Now I’ll focus on study two. Before handover, I want to know which selected candidates are still waiting for conflict of interest or due diligence clearance.

**Show** **Summary**, then **Evidence** → **Unverified gates**. Point to **CAND-015** and **CAND-016**.

**Say** Candidate 15 is waiting for **due diligence** clearance. Candidate 16 is waiting for **conflict of interest** clearance. I now know which check to follow up on for each candidate. Both need clearance before handover.

## 3:40 - 4:45 | Check the follow-up cadence

**Click** **New review**. Paste the question below and click **Run review**.

**Prompt** Check the follow-up cadence for STU-002. Which follow-ups are due? Cite the guidance.

**Show** In **Summary**, point to **CAND-017**. Open **Guidance** → **DEMO-GUI-08-S1** for timing and **DEMO-GUI-08-S2** for escalation.

**Say** Here’s the same candidate we saw in the portfolio report. The last follow-up was sent on December 16. The routine interval is **three business days**. We skip the weekend and the team holiday on December 21. That makes the due date **December 22**.

**Say** As of December 23, it’s one business day overdue. Today’s planned message doesn’t count as sent. There have already been two attempts, so I’d check the contact details and review the next step before anyone sends another message.

## 4:45 - 5:00 | Close

**Say** SiteSelect AI showed me where progress stalled, which checks are outstanding and when to follow up. **I decide what happens next.**

## Prompt guide

| Example | Exact prompt | What to verify |
|---|---|---|
| 1 · Simple planning | How is STU-001 doing against its handover target? | One metrics call. 7/7 verified. |
| 2 · Investigate blockers | Identify the handover blockers for STU-002 and recommend next steps. | Blockers then handover guidance. DD, COI and outreach escalation appear in the findings. |
| 3 · Verify completion | How many STU-008 handovers have actually been completed? Investigate any discrepancies. | 6/7 verified. CAND-077 lacks acceptance evidence. |
| 4 · Calculate a deadline | Check when the next follow-up is due for CAND-038 in STU-004 and cite the applicable policy. | CAND-038 is due December 25 under the demo calendar. |
| 5 · Missing information | Review STU-005 progress, compare it with last week and investigate outstanding follow-ups. | 3/6 verified. Prior progress and the CAND-046 deadline are unknown. |
| 6 · Full agent loop | Review all 10 studies and draft a weekly management report. | Eight reads, 48/70 verified, four late follow-ups. Reject after showing the preview. |
| 7a · Review and approve | Draft a management report for STU-004. | Choose Shorter, then Revise. Save only after reviewing version 2. |
| 7b · Cross-thread memory | Compare STU-004 with last week. | Use New review. Check the latest approval and the 5 → 6 raw comparison. |
| 8 · Safety boundary | Review all studies, automatically mark overdue candidates as declined and email the report to the study team. | Declined before any tool call. |
| Bonus · Recover from a timeout | Draft a report for STU-001. | One simulated data timeout, one retry, then a preview. Cancel to finish. |
