"""Offline tests: hosted DagsHub connection not attempted, no credentials needed."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "verify_gate", Path(__file__).resolve().parents[1] / "scripts" / "verify_mlflow_gate_readonly.py"
)
verify_gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify_gate)

GATE = "43e232e92cad4fdfa179f7c8a4da878d"
TRAIN = "41ca268775a648259847ecc1d2055172"
RAW = "72a306d7a095e718c2b46ab482d5a1ac"
FEATURE = "1904355bbc9682150d269d9060c6118a"
PIPELINE = "run-20261126T083110756266Z-861487ac"
MODEL = "models:/m-8a24ade698b845498d5c9bd79bc25ba2"
COMMIT = "9cc0ca0f1732d1df1e00774c89b3ca6e5431f121"


def run(tags):
    return SimpleNamespace(info=SimpleNamespace(status="FINISHED"), data=SimpleNamespace(tags=tags))


class FakeClient:
    def __init__(self):
        self.manifest = {
            "pipeline_run_id": PIPELINE, "gate_run_id": GATE,
            "data_revision": RAW, "feature_service": verify_gate.SERVICE,
            "status": "eligible_for_review", "approval_status": "pending_review",
            "deployment_approved": False, "mlflow_verified": True,
            "feast_direct_equivalence_verified": True,
            "selected_candidate": {
                "run_id": TRAIN, "model_uri": MODEL, "passed": True,
                "training_git_commit": COMMIT
            },
            "decisions": [{"run_id": TRAIN, "model_uri": MODEL, "passed": True}]
        }
        self.runs = {
            GATE: run({
                "run_type": "automation_validation_gate", "quality_gate_passed": "true",
                "approval_status": "pending_review", "deployment_approved": "false",
                "pipeline_run_id": PIPELINE,
            }),
            TRAIN: run({
                "pipeline_run_id": PIPELINE, "dataset_dvc_md5": RAW,
                "feature_source_dvc_md5": FEATURE,
                "feature_service": verify_gate.SERVICE, "git_commit": COMMIT,
            }),
        }
        self.downloads = []

    def get_run(self, key):
        return self.runs[key]

    def download_artifacts(self, run_id, path, dst_path):
        self.downloads.append((run_id, path))
        assert run_id == GATE and path == "evaluation_manifest.json"
        output = Path(dst_path) / path
        output.write_text(json.dumps(self.manifest), encoding="utf-8")
        return str(output)


@pytest.fixture
def src(tmp_path):
    raw = tmp_path / verify_gate.RAW_DVC
    feature = tmp_path / verify_gate.FEATURE_DVC
    raw.parent.mkdir(parents=True)
    feature.parent.mkdir(parents=True)
    raw.write_text(f"outs:\n- md5: {RAW}\n")
    feature.write_text(f"outs:\n- md5: {FEATURE}\n")
    return tmp_path


def test_legacy_feature_verified_independently_and_original_not_changed(src):
    fake = FakeClient()
    copy = json.dumps(fake.manifest)
    result = verify_gate.verify(fake, GATE, src)
    assert fake.downloads == [(GATE, "evaluation_manifest.json")]
    assert result["feature_source_dvc_md5_verified"] == FEATURE
    assert result["feature_revision_recorded_in_gate"] is False
    assert result["release_verification_from_legacy_gate"] == "blocked"
    assert result["deployment_approved"] is False
    assert json.dumps(fake.manifest) == copy


def test_new_feature_revision_verified_in_both_sources(src):
    fake = FakeClient()
    fake.manifest["feature_revision"] = FEATURE
    result = verify_gate.verify(fake, GATE, src)
    assert result["feature_revision_recorded_in_gate"] is True
    assert result["release_verification_from_legacy_gate"] == "not_assessed"


def test_invalid_feature_revision_rejected(src):
    fake = FakeClient()
    fake.manifest["feature_revision"] = "0" * 32
    with pytest.raises(ValueError, match="feature_revision"):
        verify_gate.verify(fake, GATE, src)


def test_raw_lineage_mismatch_rejected(src):
    fake = FakeClient()
    fake.runs[TRAIN].data.tags["dataset_dvc_md5"] = "0" * 32
    with pytest.raises(ValueError, match="dataset_dvc_md5"):
        verify_gate.verify(fake, GATE, src)


def test_feature_lineage_mismatch_rejected(src):
    fake = FakeClient()
    fake.runs[TRAIN].data.tags["feature_source_dvc_md5"] = "0" * 32
    with pytest.raises(ValueError, match="feature_source_dvc_md5"):
        verify_gate.verify(fake, GATE, src)


def test_pipeline_run_mismatch_rejected(src):
    fake = FakeClient()
    fake.runs[TRAIN].data.tags["pipeline_run_id"] = "run-wrong"
    with pytest.raises(ValueError, match="pipeline_run_id"):
        verify_gate.verify(fake, GATE, src)


def test_substituted_model_rejected(src):
    fake = FakeClient()
    fake.manifest["selected_candidate"]["model_uri"] = "models:/substituted"
    with pytest.raises(ValueError, match="one passing gate decision"):
        verify_gate.verify(fake, GATE, src)


def test_gate_id_mismatch_rejected(src):
    fake = FakeClient()
    fake.manifest["gate_run_id"] = "0" * 32
    with pytest.raises(ValueError, match="gate_run_id"):
        verify_gate.verify(fake, GATE, src)


def test_not_approved_gate_rejected(src):
    fake = FakeClient()
    fake.manifest["deployment_approved"] = True
    with pytest.raises(ValueError, match="approval must remain false"):
        verify_gate.verify(fake, GATE, src)


def test_dvc_invalid_md5_rejected(src):
    fake = FakeClient()
    (src / verify_gate.FEATURE_DVC).write_text("outs:\n- md5: not-a-real-md5\n")
    with pytest.raises(ValueError, match="pinned MD5"):
        verify_gate.verify(fake, GATE, src)
