# PR #3 — Remaining integration ownership and release blockers

## Development-only merge boundary

The Student 2 branch may be merged as **development work only** after Student 1
reviews the final source/identity checks and CI. A merge does not run any deploy,
approve models, waive the DiskCache risk or make the project production-ready.
The existing hosted validation manifest without `feature_revision` remains blocked
for release; do not backfill or replace historical or frozen final-test evidence.

## Remaining tasks / proposed owners (team confirmation required)

| Work item | Proposed accountable owner | Required evidence before release |
| --- | --- | --- |
| Kubeflow/KFP HTTP 401 authentication, credential scoping, and full graph rerun | Student 1 to assign a successor to Student 2; **implementer not yet confirmed** | Full successful KFP graph and hosted training run IDs, no secrets in logs |
| New audited validation gate with `feature_revision` on authentic hosted artifact | Student 1 / designated ML evaluation owner (**confirm**) | New gate run with raw/feature version consistency; frozen final test unchanged |
| DiskCache advisory `PYSEC-2026-2447` exception approval/expiry, or remediation | Student 1 / security reviewer | Explicit signed decision and enforced mitigations before production |
| AWS OIDC/ECR read-only verification PR #5 | Student 1 (approval) and designated environment reviewer | Passing protected GitHub Actions run; not a deployment |
| Image build, digest, AWS deployment, health checks and real rollback | Student 3 (**confirm**) | Reviewed image digest, reviewed deploy adapter, health/rollback evidence |
| Monitoring, drift and whole-system end-to-end handoff | Whole team; Student 1 to assign an accountable owner | Tested monitoring/drift response and integrated release checklist |
| Registered model source/run/lineage approval, final gate decision | Student 1 / authorized model reviewer | Genuine hosted model-version and logged-model identity, independent review |

**Unassigned rows must be assigned by the team explicitly; this document is not
proof that a named individual has accepted every suggested responsibility.**

## Evidence already recorded

- PR #4 read-only MLflow verification merged and completed:
  https://github.com/mohdabdullahnazir/air-quality-forecasting-mlops/actions/runs/47188521204
- PR #5 AWS verification separate and must be reviewed/approved before execution:
  https://github.com/mohdabdullahnazir/air-quality-forecasting-mlops/pull/5
- PR #3 historical Phase 9 comparison and rejection-control records remain unchanged.
- All pre-existing deployment and model approval flags remain unchanged;
  **no deployment is authorized or performed by this patch**.
