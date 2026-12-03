# Student 2 — Automation, CI, hosted evidence and controlled lifecycle demonstrations

## Implemented and recorded

- Versioned DVC pipeline and run-specific automation wrappers; Airflow and KFP smoke integration.
- Full local KFP graph compiled and submitted. `prepare-step` and `verify-feast-step` succeeded; full `train-step` was blocked by DagsHub MLflow authentication (HTTP 401). **Full graph success has not been demonstrated.**
- CI checks and security audit: latest passing GitHub Actions runs after the semver fix.
- Phase 9 historical replay using common March–April 2014 evaluation period: champion MAE ~12.4835/RMSE ~20.2196, challenger MAE ~12.4057/RMSE ~20.0056; eligible for *human review*, not production approval.
- Separate actual trained rejected-control exercise: control candidate MAE ~59.57 versus historical champion ~12.48; blocked and kept champion.
- Release workflow now fetches hosted MLflow gate evidence by specific run ID and rejects mismatched model, training run, pipeline run and raw/feature lineage. Regression tests use a mock hosted client and work without local manifests or credentials.

## Evidence: paste the exact links from your verified DagsHub MLflow history

- Historical champion: **PASTE_ACTUAL_CHAMPION_RUN_URL**
- Historical challenger: **PASTE_ACTUAL_CHALLENGER_RUN_URL**
- Rejected-control run: **PASTE_ACTUAL_REJECTED_CONTROL_RUN_URL**
- CI checks for this commit: link to PR #3 Checks tab.

Do not replace these placeholders with guessed run IDs. Confirm all links in the DagsHub browser before submitting review.

## Regression tests and commands

```text
python -m pytest tests/test_release_hosted.py -q
python -m pytest tests -q
python -m pip_audit -r requirements.txt --ignore-vuln PYSEC-2026-2447
```

Document the *actual* command output and GitHub Actions run links after execution. A mocked regression test is not a real authenticated MLflow download. Do not claim that the hosted test succeeded until an authorized user supplies valid GitHub secrets and demonstrates fresh-runner retrieval.

## Pending/not completed

- DagsHub token/repository API authentication error HTTP 401 for the full KFP training step; actual end-to-end full KFP run remains incomplete.
- Real fresh GitHub-hosted evaluation artifact retrieval using production environment secrets has not been demonstrated; new offline tests show the code contract only.
- Reviewer-authorized approval and exact registered-model tag lineage; model remains **not approved**, `deployment_approved=false`.
- Student 3 ECR image, AWS OIDC/SSM integration, health/predict checks and actual rollback evidence.
- Monitoring/drift event integration, secure exception review, final end-to-end release evidence.

**Safeguards:** This PR does not modify Student 1's frozen final test or registered model and does not deploy anything. Protected `production` environment review remains mandatory. Old manifest artifacts without verified feature revisions are rejected by the new verifier; producing a new supported gate run requires functioning MLflow authentication.
