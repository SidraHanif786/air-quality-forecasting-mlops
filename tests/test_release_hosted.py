"""Offline regression tests: no DagsHub token or local training data required."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipelines.common import release

GATE = "a" * 32
TRAIN = "b" * 32
TEST = "c" * 32
RAW = "d" * 32
FEATURE = "e" * 32
DIGEST = "sha256:" + "f" * 64
MODEL = "models:/air-quality-review-example/2"
SOURCE = "models:/m-example"
PIPELINE = "run-20261203T170000Z-12345678"


def run(tags):
    return SimpleNamespace(info=SimpleNamespace(status="FINISHED"),
                           data=SimpleNamespace(tags=tags))


class HostedClient:
    def __init__(self):
        self.gate = {
            "pipeline_run_id": PIPELINE, "gate_run_id": GATE,
            "status": "eligible_for_review", "approval_status": "pending_review",
            "deployment_approved": False, "mlflow_verified": True,
            "feast_direct_equivalence_verified": True,
            "data_revision": RAW, "feature_revision": FEATURE,
            "feature_service": "pm25_forecasting_v1",
            "selected_candidate": {"model_uri": SOURCE, "run_id": TRAIN, "passed": True,
                                   "training_git_commit": "123456789abc"},
            "decisions": [{"model_uri": SOURCE, "run_id": TRAIN, "passed": True}],
        }
        self.runs = {
            GATE: run({"run_type": "automation_validation_gate",
                       "quality_gate_passed": "true", "pipeline_run_id": PIPELINE,
                       "approval_status": "pending_review", "deployment_approved": "false"}),
            TRAIN: run({"pipeline_run_id": PIPELINE, "dataset_dvc_md5": RAW,
                        "feature_source_dvc_md5": FEATURE,
                        "feature_service": "pm25_forecasting_v1", "git_commit": "123456789abc"}),
            TEST: run({"test_gate_passed": "true", "source_training_run": TRAIN,
                       "source_model_uri": SOURCE, "dataset_dvc_md5": RAW,
                       "feature_source_dvc_md5": FEATURE}),
        }
        self.model_tags = {
            "approval_status": "approved_for_course_demo", "deployment_approved": "true",
            "prediction_check": "passed", "validation_gate_passed": "true",
            "test_gate_passed": "true", "source_model_uri": SOURCE,
            "source_training_run": TRAIN, "pipeline_run_id": PIPELINE,
            "dataset_dvc_md5": RAW, "feature_source_dvc_md5": FEATURE,
            "feature_service": "pm25_forecasting_v1", "validation_gate_run": GATE,
            "reviewed_by": "reviewer-example", "reviewed_at": "2026-12-03T12:00:00Z",
            "test_evaluation_run": TEST,
        }
        self.model_version = SimpleNamespace(
            name="air-quality-review-example", version="2", source=SOURCE,
            model_id="m-example", run_id=TRAIN, tags=self.model_tags,
        )
        self.logged_model = SimpleNamespace(model_id="m-example", source_run_id=TRAIN)
        self.downloads = []

    def get_run(self, run_id):
        return self.runs[run_id]

    def get_model_version(self, name, version):
        assert (name, version) == ("air-quality-review-example", "2")
        return self.model_version

    def get_logged_model(self, model_id):
        assert model_id == "m-example"
        return self.logged_model

    def download_artifacts(self, run_id, path, dst_path):
        self.downloads.append((run_id, path))
        assert run_id == GATE and path == "evaluation_manifest.json"
        output = Path(dst_path) / path
        output.write_text(json.dumps(self.gate), encoding="utf-8")
        return str(output)


@pytest.fixture
def context(monkeypatch, tmp_path):
    monkeypatch.setattr(release, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(release, "ROOT", tmp_path / "reports" / "automation" / "runs")
    return HostedClient()


def check(client):
    return release.verify_handoff(GATE, MODEL, DIGEST, client=client)


def test_fresh_runner_downloads_manifest_without_local_input(context):
    handoff, gate = check(context)
    assert context.downloads == [(GATE, "evaluation_manifest.json")]
    assert gate.is_file() and handoff.is_file()
    result = json.loads(handoff.read_text(encoding="utf-8"))
    assert result["deployment_executed"] is False
    assert result["protected_ci_approval_independently_verified"] is False
    assert result["feature_source_dvc_md5"] == FEATURE
    assert result["validation_gate_run_id"] == GATE


def test_reject_substituted_candidate(context):
    context.model_tags["source_model_uri"] = "models:/wrong"
    with pytest.raises(PermissionError, match="source_model_uri"):
        check(context)


def test_reject_mismatched_training_pipeline(context):
    context.runs[TRAIN].data.tags["pipeline_run_id"] = "run-wrong"
    with pytest.raises(PermissionError, match="pipeline_run_id"):
        check(context)


def test_reject_mismatched_data_revision(context):
    context.runs[TRAIN].data.tags["dataset_dvc_md5"] = "0" * 32
    with pytest.raises(PermissionError, match="dataset_dvc_md5"):
        check(context)


def test_reject_mismatched_feature_revision(context):
    context.runs[TRAIN].data.tags["feature_source_dvc_md5"] = "0" * 32
    with pytest.raises(PermissionError, match="feature_source_dvc_md5"):
        check(context)


def test_reject_wrong_gate_artifact_id(context):
    context.gate["gate_run_id"] = "0" * 32
    with pytest.raises(PermissionError, match="different gate"):
        check(context)


def test_reject_unapproved_model(context):
    context.model_tags["deployment_approved"] = "false"
    with pytest.raises(PermissionError, match="deployment_approved"):
        check(context)


def test_reject_missing_feature_revision_in_old_gate(context):
    del context.gate["feature_revision"]
    with pytest.raises(PermissionError, match="Missing raw/feature lineage"):
        check(context)


def test_reject_changed_test_model(context):
    context.runs[TEST].data.tags["source_model_uri"] = "models:/other"
    with pytest.raises(PermissionError, match="source_model_uri"):
        check(context)


def test_reject_wrong_image_digest(context):
    with pytest.raises(ValueError, match="sha256"):
        release.verify_handoff(GATE, MODEL, "latest", client=context)


def test_reject_actual_registered_source_mismatch_even_when_tags_pass(context):
    # Tags can be copied onto the wrong model; actual ModelVersion.source must agree.
    context.model_version.source = "models:/m-other"
    with pytest.raises(PermissionError, match="actual source"):
        check(context)


def test_reject_missing_registered_source(context):
    context.model_version.source = None
    with pytest.raises(PermissionError, match="actual source"):
        check(context)


def test_reject_registered_model_name_mismatch(context):
    context.model_version.name = "different-model-name"
    with pytest.raises(PermissionError, match="name/version"):
        check(context)


def test_reject_registered_model_version_mismatch(context):
    context.model_version.version = "3"
    with pytest.raises(PermissionError, match="name/version"):
        check(context)


def test_reject_registered_model_id_mismatch(context):
    context.model_version.model_id = "m-wrong"
    with pytest.raises(PermissionError, match="model_id"):
        check(context)


def test_reject_registered_model_run_id_mismatch(context):
    context.model_version.run_id = "0" * 32
    with pytest.raises(PermissionError, match="actual run_id"):
        check(context)


def test_reject_logged_model_id_mismatch(context):
    context.logged_model.model_id = "m-wrong"
    with pytest.raises(PermissionError, match="Logged model identity"):
        check(context)


def test_reject_logged_model_source_run_mismatch_even_when_tags_pass(context):
    context.logged_model.source_run_id = "0" * 32
    with pytest.raises(PermissionError, match="source_run_id"):
        check(context)


def test_reject_missing_logged_model_source_run(context):
    context.logged_model.source_run_id = None
    with pytest.raises(PermissionError, match="source_run_id"):
        check(context)


def test_reject_non_logged_model_candidate_uri(context):
    context.gate["selected_candidate"]["model_uri"] = "runs:/" + TRAIN + "/model"
    context.gate["decisions"][0]["model_uri"] = context.gate["selected_candidate"]["model_uri"]
    # Even a forged source tag cannot bypass the logged-model identity contract.
    context.model_tags["source_model_uri"] = context.gate["selected_candidate"]["model_uri"]
    with pytest.raises(PermissionError, match="logged model"):
        check(context)
