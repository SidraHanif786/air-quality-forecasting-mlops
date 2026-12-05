"""Verify an authoritative, hosted MLflow gate artifact for a *pending* release.

No local manifest is trusted as proof of a pass. This code does not approve or
perform deployments. Hosted credentials and real review are always required.
"""
import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from pipelines.common.context import PROJECT_ROOT

ROOT = (PROJECT_ROOT / "reports" / "automation" / "runs").resolve()
RUN_ID = re.compile(r"[a-f0-9]{32}")
MODEL_URI = re.compile(r"models:/([^/]+)/([1-9][0-9]*)")
IMAGE_DIGEST = re.compile(r"sha256:[a-f0-9]{64}")
PIPELINE_ID = re.compile(r"run-[A-Za-z0-9-]+")


def build_client():
    """Use Actions' HTTPS MLflow endpoint and Basic-auth environment secrets."""
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if uri:
        if not uri.startswith("https://"):
            raise ValueError("Hosted MLflow tracking URI must be HTTPS")
        if not (os.environ.get("MLFLOW_TRACKING_USERNAME")
                and os.environ.get("MLFLOW_TRACKING_PASSWORD")):
            raise PermissionError("MLflow credential secrets are missing")
        mlflow.set_tracking_uri(uri)
    else:
        from src.models.tracking import configure_tracking
        configure_tracking()
    return MlflowClient()


def _same_tags(tags, expected, label):
    for name, value in expected.items():
        if not value or tags.get(name) != str(value):
            raise PermissionError(f"{label}: missing or mismatched {name}")


def _verify_registered_model_source(client, registered, name, version, candidate_uri, candidate_run):
    """Bind actual MLflow ModelVersion + LoggedModel identity to the gated run.

    String tags alone can be copied onto a different registered model. Fail
    closed when real source metadata is missing or inconsistent. No writes.
    """
    if not isinstance(candidate_uri, str) or not re.fullmatch(r"models:/m-[A-Za-z0-9][A-Za-z0-9-]*", candidate_uri):
        raise PermissionError("Candidate must identify an MLflow 3 logged model")
    logged_id = candidate_uri.split("/", 1)[1]

    if getattr(registered, "name", None) != name or str(getattr(registered, "version", "")) != version:
        raise PermissionError("Registered model actual name/version mismatch")
    if getattr(registered, "source", None) != candidate_uri:
        raise PermissionError("Registered model actual source mismatch")

    # MLflow model-version model_id/run_id may be optional in older backends;
    # if supplied, they must corroborate the source rather than contradict it.
    registry_model_id = getattr(registered, "model_id", None)
    if registry_model_id and registry_model_id != logged_id:
        raise PermissionError("Registered model model_id mismatch")
    registered_run_id = getattr(registered, "run_id", None)
    if registered_run_id and registered_run_id != candidate_run:
        raise PermissionError("Registered model actual run_id mismatch")

    # MLflow 3's logged-model record connects models:/m-id to its source run.
    # An absent/unsupported lookup blocks release instead of trusting tags.
    logged = client.get_logged_model(logged_id)
    if getattr(logged, "model_id", None) != logged_id:
        raise PermissionError("Logged model identity mismatch")
    if getattr(logged, "source_run_id", None) != candidate_run:
        raise PermissionError("Logged model source_run_id mismatch")


def verify_handoff(gate_run_id, registered_model_uri, image_digest, client=None):
    """Fetch the evaluation JSON from the *specified hosted MLflow run*.

    Never uses a laptop-supplied JSON file. An output copy is written only after
    matching the gate, training run, registered model, and test-run lineage.
    """
    if not RUN_ID.fullmatch(gate_run_id):
        raise ValueError("A 32-character hosted MLflow gate run ID is required")
    match = MODEL_URI.fullmatch(registered_model_uri)
    if not match:
        raise ValueError("A pinned models:/name/version URI is required")
    if not IMAGE_DIGEST.fullmatch(image_digest):
        raise ValueError("A real pinned sha256 image digest is required")

    client = client if client is not None else build_client()
    gate_run = client.get_run(gate_run_id)
    if gate_run.info.status != "FINISHED":
        raise PermissionError("Hosted gate run did not finish")
    gate_tags = gate_run.data.tags
    if gate_tags.get("run_type") != "automation_validation_gate" or gate_tags.get("quality_gate_passed") != "true":
        raise PermissionError("Hosted gate does not show a passing validation decision")

    with tempfile.TemporaryDirectory(prefix="pr3-hosted-gate-") as directory:
        downloaded = Path(client.download_artifacts(
            gate_run_id, "evaluation_manifest.json", dst_path=directory
        )).resolve()
        if downloaded.name != "evaluation_manifest.json" or not downloaded.is_relative_to(Path(directory).resolve()):
            raise ValueError("Unexpected downloaded MLflow artifact path")
        content = downloaded.read_bytes()
        gate = json.loads(content.decode("utf-8"))

    pipeline_id = gate.get("pipeline_run_id")
    if not isinstance(pipeline_id, str) or not PIPELINE_ID.fullmatch(pipeline_id):
        raise ValueError("Invalid pipeline run identifier in hosted artifact")
    if gate.get("gate_run_id") != gate_run_id:
        raise PermissionError("Downloaded manifest identifies a different gate run")
    _same_tags(gate_tags, {
        "pipeline_run_id": pipeline_id,
        "approval_status": "pending_review",
        "deployment_approved": "false",
    }, "Hosted gate")
    if (gate.get("status") != "eligible_for_review"
            or gate.get("approval_status") != "pending_review"
            or gate.get("deployment_approved") is not False
            or gate.get("mlflow_verified") is not True
            or gate.get("feast_direct_equivalence_verified") is not True):
        raise PermissionError("Hosted validation gate is not eligible for review")

    data_md5 = gate.get("data_revision")
    feature_md5 = gate.get("feature_revision")
    service = gate.get("feature_service")
    if (not isinstance(data_md5, str) or not re.fullmatch(r"[a-f0-9]{32}", data_md5)
            or not isinstance(feature_md5, str) or not re.fullmatch(r"[a-f0-9]{32}", feature_md5)
            or service != "pm25_forecasting_v1"):
        raise PermissionError("Missing raw/feature lineage; older gate artifacts cannot be promoted")
    candidate = gate.get("selected_candidate")
    if not isinstance(candidate, dict) or candidate.get("passed") is not True:
        raise PermissionError("No passing selected candidate in the hosted gate")
    candidate_uri = candidate.get("model_uri")
    candidate_run = candidate.get("run_id")
    if not isinstance(candidate_uri, str) or not candidate_uri or not isinstance(candidate_run, str) or not RUN_ID.fullmatch(candidate_run):
        raise PermissionError("Hosted candidate has no trusted run/model identity")
    eligible = [d for d in gate.get("decisions", []) if isinstance(d, dict)
                and d.get("run_id") == candidate_run
                and d.get("model_uri") == candidate_uri and d.get("passed") is True]
    if len(eligible) != 1:
        raise PermissionError("Selected candidate does not match gate decisions")

    training = client.get_run(candidate_run)
    if training.info.status != "FINISHED":
        raise PermissionError("Candidate training run did not finish")
    training_tags = training.data.tags
    _same_tags(training_tags, {
        "pipeline_run_id": pipeline_id,
        "dataset_dvc_md5": data_md5,
        "feature_source_dvc_md5": feature_md5,
        "feature_service": service,
    }, "Hosted candidate training run")
    if (candidate.get("training_git_commit")
            and training_tags.get("git_commit") != candidate["training_git_commit"]):
        raise PermissionError("Candidate training code commit differs from gate evidence")

    name, version = match.groups()
    registered = client.get_model_version(name, version)
    _verify_registered_model_source(
        client, registered, name, version, candidate_uri, candidate_run
    )
    tags = registered.tags
    _same_tags(tags, {
        "approval_status": "approved_for_course_demo",
        "deployment_approved": "true",
        "prediction_check": "passed",
        "validation_gate_passed": "true",
        "test_gate_passed": "true",
        "source_model_uri": candidate_uri,
        "source_training_run": candidate_run,
        "pipeline_run_id": pipeline_id,
        "dataset_dvc_md5": data_md5,
        "feature_source_dvc_md5": feature_md5,
        "feature_service": service,
        "validation_gate_run": gate_run_id,
    }, "Registered model version")
    if not tags.get("reviewed_by") or not tags.get("reviewed_at"):
        raise PermissionError("Missing real reviewer identity or review timestamp")
    final_test_run = tags.get("test_evaluation_run")
    if not isinstance(final_test_run, str) or not RUN_ID.fullmatch(final_test_run):
        raise PermissionError("No pinned hosted final test run")
    test = client.get_run(final_test_run)
    if test.info.status != "FINISHED":
        raise PermissionError("Hosted final-test run did not finish")
    _same_tags(test.data.tags, {
        "test_gate_passed": "true",
        "source_training_run": candidate_run,
        "source_model_uri": candidate_uri,
        "dataset_dvc_md5": data_md5,
        "feature_source_dvc_md5": feature_md5,
    }, "Hosted final test")

    # Output cached *verified* artifacts, not untrusted input manifest paths.
    outdir = ROOT / pipeline_id
    outdir.mkdir(parents=True, exist_ok=True)
    local_gate = outdir / "evaluation_manifest.json"
    release = outdir / "release_handoff.json"
    if local_gate.exists() or release.exists():
        raise FileExistsError("Run-specific release evidence already exists")
    local_gate.write_bytes(content)
    result = {
        "pipeline_run_id": pipeline_id,
        "validation_gate_run_id": gate_run_id,
        "downloaded_gate_artifact_sha256": hashlib.sha256(content).hexdigest(),
        "evaluation_manifest": local_gate.relative_to(PROJECT_ROOT).as_posix(),
        "test_evaluation_run_id": final_test_run,
        "model_uri": registered_model_uri,
        "source_training_run_id": candidate_run,
        "source_model_uri": candidate_uri,
        "raw_dvc_md5": data_md5,
        "feature_source_dvc_md5": feature_md5,
        "feature_service": service,
        "image_digest": image_digest,
        "reviewed_by": tags["reviewed_by"],
        "reviewed_at": tags["reviewed_at"],
        "protected_ci_approval_independently_verified": False,
        "image_digest_existence_verified": False,
        "deployment_executed": False,
        "status": "verified_handoff_pending_protected_environment_and_aws_checks",
    }
    with release.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    return release, local_gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-run-id", required=True)
    parser.add_argument("--registered-model-uri", required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--github-output", help="GitHub Actions $GITHUB_OUTPUT path")
    args = parser.parse_args()
    release, gate = verify_handoff(args.gate_run_id, args.registered_model_uri, args.image_digest)
    print("HOSTED_GATE_DOWNLOAD_AND_LINEAGE_VERIFIED")
    print("Verified local copy:", gate)
    print("Verified release handoff:", release)
    print("NO DEPLOYMENT OR AUTOMATIC APPROVAL PERFORMED")
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as file:
            file.write(f"evaluation_manifest={gate.relative_to(PROJECT_ROOT).as_posix()}\n")
            file.write(f"release_handoff={release.relative_to(PROJECT_ROOT).as_posix()}\n")


if __name__ == "__main__":
    main()
