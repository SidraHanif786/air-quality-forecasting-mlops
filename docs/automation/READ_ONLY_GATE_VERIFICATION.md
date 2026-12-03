# Review-only hosted MLflow verification (Student 2)

This change is **not** production deployment and is intentionally separate from `.github/workflows/deploy.yml`.

## Safeguards

- Trigger: `workflow_dispatch` only; `if: github.ref == 'refs/heads/main'`.
- Job uses GitHub `production` environment so credentials only come from its guarded environment secrets.
- Secrets: `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`; variable `MLFLOW_TRACKING_URI`.
- GitHub token is `contents: read` only; no `id-token: write`; no AWS credentials, SSM, ECR, EC2, deployment script, registered-model tag updates, MLflow logging, or auto-approval.
- The script uses MLflow **get_run** and **download_artifacts** only. No `dagshub.init`, `mlflow.start_run`, `set_tag`, `log_artifact`, or model registry write.
- The downloaded gate artifact is kept in an ephemeral runner directory and hashed, not modified or re-uploaded to MLflow. Only a non-secret verification **report** is uploaded as a GitHub Actions artifact.
- Original Student 1 test report and registered models are never modified. `deployment_approved=false` throughout.

## Existing historical run

- Hosted gate run: `43e232e92cad4fdfa179f7c8a4da878d`
- Source candidate: `41ca268775a648259847ecc1d2055172`
- This old hosted `evaluation_manifest.json` **does not contain** `feature_revision`.
- The read-only verifier checks `feature_source_dvc_md5` in the hosted candidate's training tags against the Git-tracked `data/processed/hourly_features.parquet.dvc` MD5. It checks raw data similarly.
- If the old gate lacks `feature_revision`, the report explicitly says `feature_revision_recorded_in_gate=false` and `release_verification_from_legacy_gate=blocked`. **It does not repair or backfill the old gate.**
- A new fully versioned gate must be produced through the audited evaluation pipeline (not by hand-editing historical evidence) for future release eligibility. This verification workflow does not create such a gate.

## Review and execution procedure

1. Review all workflow, script and test changes in the PR. Confirm the production environment's required reviewer settings and the verified secrets/variable.
2. Merge the isolated read-only verification files to **default branch `main`** after review. GitHub will only expose the manual `Run workflow` button once the workflow file exists on the default branch. **Do not merge the entire Student 2 release PR merely to activate this check.**
3. Go to **Actions → Student 2 - Read-only hosted MLflow gate check → Run workflow** and choose `main` and the exact existing gate run ID.
4. If the `production` environment has protection reviewers, get the authorized approval for *the read-only verification job* before it receives secrets. This does not constitute model or deployment approval.
5. Download the `hosted-gate-readonly-verification` report from that Actions run and attach the run link to the Student 2 PR. A passing read-only verification is **not** a successful release handoff, full KFP run, AWS deployment, or rollback.
6. Kubeflow's Kubernetes Secret and its HTTP 401 issue need a **separate** verification and configuration; GitHub environment secrets do not update Kubernetes Secrets.

## Local (offline) test

`python -m pytest tests/test_verify_mlflow_gate_readonly.py -q`

No token is required for tests. Keep the actual token secret and **never** paste it in an issue, PR description, terminal command or screenshot.
