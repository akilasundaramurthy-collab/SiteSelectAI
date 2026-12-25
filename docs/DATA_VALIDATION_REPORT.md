# Starter-kit data validation (performed before delivery)
PASS: expected row counts; unique relational keys; study/candidate/activated-site FK checks; matching gate/status snapshot pairs; date cutoff for contact events; 90 prior and 100 current candidate rows; no prior STU-005; distinct CAND and SITE populations; unchanged Week 1 CSV bytes and Week 2 corpus text and section JSON bytes; 45 unique released chunks, 15 source documents; 10 dev + 10 holdout scenario definitions; expected citation IDs exist in corpus; selected numerical fixture assertions.

Fixture portfolio on 2026-12-23: 10 studies, 100 candidates, 49 stage labels Handover Complete but **48 verified** (CAND-077 lacks acceptance evidence), 70 total target, 68.57% weighted progress, 5 High/4 Medium/1 On Track, 4 overdue outreach follow-ups. These are calculated synthetic input expectations only, not agent evaluation results.

Intentional data gaps include missing prior history, missing successful dispatch, missing acceptance evidence and unverified gates. A prior-stage and current-stage snapshot may contain incomplete evidence; the agent should analyze, not change it. Original Week 1 enrollment data was preserved, not validated medically or corrected.

No LangGraph app, provider calls, API account availability, model outputs, live Pinecone ingestion, or end-to-end agent evaluations were executed in this preparation turn. Those are the next coding stages. The fixture answer key is not a runtime data source.
