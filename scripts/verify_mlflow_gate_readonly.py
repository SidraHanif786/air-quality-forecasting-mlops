"""Manual hosted MLflow gate retrieval and non-mutating feature lineage check.

This is NOT deployment authorization. Never modifies MLflow, its old artifacts,
registry tags, Student 1's test results, or approval status. No dagshub.init().
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN_ID = re.compile(r"[0-9a-f]{32}\Z")
MD5 = re.compile(r"[0-9a-f]{32}\Z")
PIPELINE = re.compile(r"run-[A-Za-z0-9-]+\Z")
SERVICE = "pm25_forecasting_v1"
EXPECTED_URI = "https://dagshub.com/mohdabdullahnazir/air-quality-forecasting-mlops.mlflow"
RAW_DVC = "data/raw/PRSA_Data_Aotizhongxin_20130301-20170228.csv.dvc"
FEATURE_DVC = "data/processed/hourly_features.parquet.dvc"


def dvc_revision(path: Path) -> str:
    """Read pinned .dvc pointer without loading or modifying data files."""
    text = path.read_text(encoding="utf-8-sig")
    values = re.findall(r"(?m)^\s*-\s*md5:\s*([0-9a-f]{32})\s*$", text)
    if len(values) != 1 or not MD5.fullmatch(values[0]):
        raise ValueError("Expected one pinned MD5 in DVC metadata")
    return values[0]


def _match(tags, field, value, source):
    if tags.get(field) != value:
        raise ValueError(f"{source} has missing/mismatched {field}")


def verify(client, gate_run_id: str, repo: Path = REPO) -> dict:
    """Read exact hosted gate + training run, compare to versioned DVC pointers.

    A legacy gate with no feature_revision is preserved without modification;
    its feature revision is independently reported but is NOT backfilled into
    the original gate or considered eligible by the release verifier.
    """
    if not RUN_ID.fullmatch(gate_run_id):
        raise ValueError("Gate run ID must be 32 lowercase hexadecimal characters")
    raw_expected = dvc_revision(repo / RAW_DVC)
    feature_expected = dvc_revision(repo / FEATURE_DVC)
    gate_run = client.get_run(gate_run_id)
    if gate_run.info.status != "FINISHED":
        raise ValueError("Gate run has not finished")
    gate_tags = gate_run.data.tags
    _match(gate_tags, "run_type", "automation_validation_gate", "Gate")
    _match(gate_tags, "quality_gate_passed", "true", "Gate")
    _match(gate_tags, "deployment_approved", "false", "Gate")
    _match(gate_tags, "approval_status", "pending_review", "Gate")

    # Download only to an ephemeral local folder. No hosted writes whatsoever.
    with tempfile.TemporaryDirectory(prefix="read-only-mlflow-gate-") as folder:
        got = Path(client.download_artifacts(
            gate_run_id, "evaluation_manifest.json", dst_path=folder
        )).resolve()
        if got.name != "evaluation_manifest.json" or not got.is_relative_to(Path(folder).resolve()):
            raise ValueError("Unexpected artifact path returned by MLflow")
        content = got.read_bytes()
        manifest = json.loads(content.decode("utf-8"))
        checksum = hashlib.sha256(content).hexdigest()

    if manifest.get("gate_run_id") != gate_run_id:
        raise ValueError("Artifact gate_run_id differs from requested run")
    pipeline_id = manifest.get("pipeline_run_id")
    if not isinstance(pipeline_id, str) or not PIPELINE.fullmatch(pipeline_id):
        raise ValueError("Missing/invalid pipeline run ID")
    _match(gate_tags, "pipeline_run_id", pipeline_id, "Gate")
    if manifest.get("deployment_approved") is not False:
        raise ValueError("Deployment approval must remain false")
    if manifest.get("approval_status") != "pending_review":
        raise ValueError("Gate approval_status must remain pending_review")
    if manifest.get("status") != "eligible_for_review":
        raise ValueError("Gate is not eligible for human review")
    if manifest.get("mlflow_verified") is not True or manifest.get("feast_direct_equivalence_verified") is not True:
        raise ValueError("Gate's MLflow/Feast evidence is not marked verified")
    if manifest.get("data_revision") != raw_expected:
        raise ValueError("Raw DVC revision does not match hosted gate")
    if manifest.get("feature_service") != SERVICE:
        raise ValueError("Feature service differs from expected source")

    selected = manifest.get("selected_candidate")
    if not isinstance(selected, dict) or selected.get("passed") is not True:
        raise ValueError("No passing selected candidate")
    candidate_run = selected.get("run_id")
    candidate_model = selected.get("model_uri")
    if not isinstance(candidate_run, str) or not RUN_ID.fullmatch(candidate_run):
        raise ValueError("Candidate training run ID invalid")
    if not isinstance(candidate_model, str) or not candidate_model.startswith("models:/"):
        raise ValueError("Candidate model URI invalid")
    decisions = [d for d in manifest.get("decisions", []) if isinstance(d, dict)
                 and d.get("run_id") == candidate_run and d.get("model_uri") == candidate_model
                 and d.get("passed") is True]
    if len(decisions) != 1:
        raise ValueError("Candidate does not match one passing gate decision")

    training = client.get_run(candidate_run)
    if training.info.status != "FINISHED":
        raise ValueError("Candidate training run has not finished")
    tags = training.data.tags
    for field, value in (
        ("pipeline_run_id", pipeline_id),
        ("dataset_dvc_md5", raw_expected),
        ("feature_source_dvc_md5", feature_expected),
        ("feature_service", SERVICE),
    ):
        _match(tags, field, value, "Candidate training run")
    if selected.get("training_git_commit"):
        _match(tags, "git_commit", selected["training_git_commit"], "Candidate training run")

    # Missing feature_revision in an OLD artifact is not repaired by editing it.
    # Its independent training-run evidence can be recorded in a new report.
    recorded_feature = manifest.get("feature_revision")
    if recorded_feature is None:
        feature_status = "verified_in_training_run_only_legacy_gate_unchanged"
        feature_recorded_in_gate = False
    elif recorded_feature == feature_expected:
        feature_status = "verified_in_gate_and_training_run"
        feature_recorded_in_gate = True
    else:
        raise ValueError("Hosted gate feature_revision differs from pinned feature data")

    # Report is safe to archive: IDs and hashes only, never credentials.
    return {
        "verification_type": "read_only_mlflow_gate_retrieval",
        "api_read_access": "passed",
        "hosted_manifest_download": "passed",
        "gate_run_id": gate_run_id,
        "pipeline_run_id": pipeline_id,
        "selected_training_run_id": candidate_run,
        "selected_model_uri": candidate_model,
        "downloaded_manifest_sha256": checksum,
        "raw_dvc_md5": raw_expected,
        "feature_source_dvc_md5_verified": feature_expected,
        "feature_revision_recorded_in_gate": feature_recorded_in_gate,
        "feature_revision_evidence_status": feature_status,
        "historical_gate_artifact_modified": False,
        "release_verification_from_legacy_gate": "blocked" if not feature_recorded_in_gate else "not_assessed",
        "registered_model_approval_verified": False,
        "final_test_report_modified": False,
        "deployment_approved": False,
        "deployment_performed": False,
        "aws_credentials_requested": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-run-id", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        if os.environ.get("MLFLOW_TRACKING_URI", "").rstrip("/") != EXPECTED_URI:
            raise ValueError("Hosted MLflow URI is not configured for the expected repository")
        if not os.environ.get("MLFLOW_TRACKING_USERNAME") or not os.environ.get("MLFLOW_TRACKING_PASSWORD"):
            raise ValueError("Required MLflow environment credentials are missing")
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(EXPECTED_URI)
        result = verify(MlflowClient(), args.gate_run_id)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        # Use exclusive create: never overwrite existing review evidence.
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
        print("MLFLOW_READ_ONLY_AUTH_AND_DOWNLOAD_PASSED")
        print("GATE_FEATURE_STATUS:", result["feature_revision_evidence_status"])
        print("RELEASE_APPROVAL_NOT_VERIFIED; NO_DEPLOYMENT")
    except Exception as exc:
        # Deliberately do not echo SDK exception details; remote errors can
        # contain request URLs or authorization-adjacent diagnostics.
        print("MLFLOW_READ_ONLY_VERIFICATION_FAILED:", type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
