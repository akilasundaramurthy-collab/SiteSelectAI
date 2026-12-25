# GitHub publishing checklist

**Local preparation only.** At review the repository root was the Starter kit folder, on `main`, with no commits and no remote. Only `.env.example` was staged, with additional working-tree edits. Recheck this status before publishing. A checked item describes a completed local check.

## 1. Confirm the release scope

- [x] Preserve both frozen evaluations and the original scores. The [README](../README.md#evaluation) and [submission document](SUBMISSION.md) distinguish MOCK results from the one verified LIVE integration test.
- [x] Check ignore rules for local credentials, virtual environments, SQLite, activity logs, private reports and test artifacts. Only `artifacts/README.md` is intended for version control under artifacts.
- [ ] Confirm the instructor’s Week 4 numbering, deadlines, Gemini substitution, repository visibility and access requirements. Prefer a private repository unless public release is intended and permitted.
- [ ] Review author details, course materials, synthetic CSVs and fictional procedures for sharing rights. Check personal paths, employer references, model settings and index identifiers. Remove any private details before publication.
- [ ] Decide which evaluation materials can be shared. Keep `evaluation/fixture_truth.json`, `evaluation/holdout_scenarios.json` and `evaluation/revised_holdout.json` private by default. They are visible to Git as untracked files. The scoring scripts also contain case-specific details. Keep those private if the cases must stay confidential. The development suite needs `evaluation/development_scenarios.json`. Document any excluded materials and avoid promising reproducibility of private holdout results.
- [ ] Keep both freeze archives, runtime databases, local reports, observations, embeddings, provider output and approval receipts private. Use the sanitized summaries in the documentation. The one-time LIVE verifier depends on a local freeze archive and is outside the public MOCK quick start.

## 2. Inspect the local repository

Run these read-only checks from the project root. They list paths and status without printing file contents or remote URLs.

```sh
git status --short --branch --untracked-files=all
git remote
git diff --stat
git diff --cached --name-status
git diff --check
git diff --cached --check
git check-ignore .env .streamlit/secrets.toml .venv/bin/python artifacts/live-review-once/reports.sqlite artifacts/revised_holdout/observations.jsonl private_reports/test.md logs/test.log
git ls-files --cached --ignored --exclude-standard
git ls-files --others --exclude-standard artifacts .streamlit evaluation
```

- [ ] Confirm every sample private path is ignored. Investigate any tracked ignored file. Ignore rules alone do not protect previously staged files.
- [ ] Review both versions of `.env.example` privately. The existing `AM` status means the staged copy differs from the working copy. Ensure all three provider key assignments are blank placeholders. Keep `.env`, credential exports and actual keys out of Git. Do not paste configuration contents into a chat, issue or video.
- [ ] Check every intended file with a local secret scanner configured to redact findings before the first commit. Include untracked files in the review. Stop if a credential is present. Remove it from the proposed release and rotate any credential already exposed.

## 3. Verify the exact release candidate offline

- [ ] Review the proposed file list individually. Include the app, Python package, tests, reviewed scripts, dependency manifests, safe configuration, synthetic inputs, development fixtures and documentation. Avoid blanket staging. If any files are withheld, check imports and Markdown links in the release copy.
- [ ] Use Python 3.12 and an already prepared environment with the project dependencies. Run from the candidate root. The installation instructions for a fresh environment are in [Setup](../README.md#setup).

```sh
export PROVIDER_MODE=MOCK
.venv/bin/python -m pip check
.venv/bin/python -B scripts/validate.py
.venv/bin/python -B -m pytest -q -p no:cacheprovider
.venv/bin/python -m streamlit run app.py
```

- [ ] Confirm the app opens locally. Try a narrow question and reject a preview. Stop Streamlit with Control-C. The last full workspace run passed 312 tests. Record the candidate’s actual result separately. Skip LIVE commands, corpus publication and one-shot holdout runners.
- [ ] After intentionally staging only approved paths, repeat the staged name and whitespace checks. Review the exact staged content privately. Confirm no secrets, raw evidence, private evaluation files, screenshots, personal paths or unrelated projects are included.

## 4. Publish only after authorization

- [ ] Obtain approval for committing, creating or selecting the GitHub repository and pushing. Confirm the owner, destination, branch and visibility. Keep credentials out of remote URLs.
- [ ] After publication, test a clean checkout using the README. Check that the app and tests resolve the checkout’s own source and synthetic inputs. Verify links, diagrams, reviewer permissions and absence of private files in the published tree and history.
- [ ] Record the [4:45 demo](DEMO_AND_RELEASE.md) with clear MOCK and prior LIVE labels. Check the final duration is at most five minutes. Redact identifiers and notifications.
- [ ] Add the actual repository and video links to the [submission document](SUBMISSION.md), copy it into the course document and verify reviewer access. Confirm the deadline and use the [form from the brief](https://forms.gle/HMgTU7zy6UJ8XkJX6) only when ready to submit.
