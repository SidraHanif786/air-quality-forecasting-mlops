"""KFP stage adapter for the already implemented Student 2 modules.

No approval, deployment, dataset mutation, or historical report overwrites.
Every stage uses its own KFP artifact as the pointer to run-scoped files on
an explicitly provisioned shared Kubernetes persistent volume.
"""
import argparse
import json
import re
from pathlib import Path

from pipelines.common.context import PROJECT_ROOT

RUN_ROOT = (PROJECT_ROOT / "reports" / "automation" / "runs").resolve()


def load_pointer(path: str, expected_stage: str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("stage") != expected_stage:
        raise ValueError(f"Expected {expected_stage} pointer")
    validate_run_id(payload["pipeline_run_id"])
    return payload


def validate_run_id(run_id: str) -> None:
    if not re.fullmatch(r"run-[A-Za-z0-9T\-]+", run_id):
        raise ValueError("Unexpected preparation run ID")


def absolute_manifest(run_id: str, filename: str) -> Path:
    validate_run_id(run_id)
    path = (RUN_ROOT / run_id / filename).resolve()
    if path.parent != RUN_ROOT / run_id or not path.is_file():
        raise FileNotFoundError(f"Missing run-specific artifact: {path}")
    return path


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def save_pointer(path: str, stage: str, run_id: str, **fields) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "stage": stage, "pipeline_run_id": run_id, **fields,
    }, indent=2), encoding="utf-8")


def prepare(args):
    import yaml
    from pipelines.common.prepare import prepare_data
    config = yaml.safe_load((PROJECT_ROOT / "configs/pipeline_config.yaml").read_text(encoding="utf-8"))
    if args.data_revision != config["data"]["raw_dvc_md5"]:
        raise ValueError("Airflow-provided data revision differs from config")
    if args.station != config["data"]["station"]:
        raise ValueError("Airflow-provided station differs from config")
    if not args.external_trace_id or len(args.external_trace_id) > 256:
        raise ValueError("External Airflow/KFP trace ID is missing or too long")
    if args.image_digest and not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_digest):
        raise ValueError("Image digest must be a sha256 value")
    report = prepare_data()  # Checks MD5, station, schema, and causal chronological splitting.
    rid = report["pipeline_run_id"]
    absolute_manifest(rid, "prepare_manifest.json")
    save_pointer(args.out, "prepare", rid,
                 manifest=relative(absolute_manifest(rid, "prepare_manifest.json")),
                 external_trace_id=args.external_trace_id,
                 data_revision=args.data_revision,
                 station=args.station, image_digest_claimed=args.image_digest,
                 image_digest_verified=False)


def feast(args):
    from pipelines.common.verify_feast import verify
    prep = load_pointer(args.source, "prepare")
    rid = prep["pipeline_run_id"]
    path = verify(relative(absolute_manifest(rid, "prepare_manifest.json")))
    verified = json.loads(path.read_text(encoding="utf-8"))
    if verified.get("passed") is not True or verified.get("pipeline_run_id") != rid:
        raise RuntimeError("Feast comparison did not pass")
    save_pointer(args.out, "feast", rid,
                 manifest=relative(path), external_trace_id=prep["external_trace_id"])


def train(args):
    from pipelines.common.train import train_from_manifest
    prep = load_pointer(args.source, "prepare")
    feat = load_pointer(args.second, "feast")
    rid = prep["pipeline_run_id"]
    if feat["pipeline_run_id"] != rid:
        raise ValueError("Feast pointer and preparation run differ")
    absolute_manifest(rid, "feast_verification.json")
    train_from_manifest(relative(absolute_manifest(rid, "prepare_manifest.json")))
    manifest = absolute_manifest(rid, "training_manifest.json")
    save_pointer(args.out, "train", rid, manifest=relative(manifest),
                 external_trace_id=prep["external_trace_id"])


def evaluate(args):
    from pipelines.common.evaluate import evaluate as evaluate_run
    training = load_pointer(args.source, "train")
    rid = training["pipeline_run_id"]
    report = evaluate_run(relative(absolute_manifest(rid, "training_manifest.json")))
    if report["pipeline_run_id"] != rid:
        raise ValueError("Evaluation run ID mismatch")
    # Nonzero exit blocks downstream handoff. Evidence still exists on the PVC/MLflow.
    if report["status"] != "eligible_for_review":
        raise RuntimeError(f"Validation gate blocked: {report['status']}")
    save_pointer(args.out, "evaluate", rid,
                 manifest=relative(absolute_manifest(rid, "evaluation_manifest.json")),
                 external_trace_id=training["external_trace_id"],
                 status=report["status"], gate_run_id=report["gate_run_id"])


def review_handoff(args):
    gated = load_pointer(args.source, "evaluate")
    rid = gated["pipeline_run_id"]
    report = json.loads(absolute_manifest(rid, "evaluation_manifest.json").read_text(encoding="utf-8"))
    if (report.get("status") != "eligible_for_review" or
            report.get("deployment_approved") is not False):
        raise PermissionError("Handoff requires eligible review and must not claim approval")
    save_pointer(args.out, "review_handoff", rid,
                 external_trace_id=gated["external_trace_id"],
                 evaluation_manifest=relative(absolute_manifest(rid, "evaluation_manifest.json")),
                 selected_candidate=report["selected_candidate"],
                 approval_status="pending_review", deployment_approved=False,
                 deployed=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "feast", "train", "evaluate", "review_handoff"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--source")
    parser.add_argument("--second")
    parser.add_argument("--external-trace-id")
    parser.add_argument("--data-revision")
    parser.add_argument("--station")
    parser.add_argument("--image-digest", default="")
    args = parser.parse_args()
    globals()[args.stage](args)


if __name__ == "__main__":
    main()
