"""Real Student 2 KFP stage graph based on the existing Python modules.

Compile only after setting MLOPS_KFP_IMAGE to a tested, cluster-accessible
image containing this repo and its pinned requirements. This pipeline does
NOT deploy or approve any model. The original phase5_smoke is untouched.
"""
import argparse
import os

from kfp import dsl, kubernetes
from kfp.compiler import Compiler


# Image is fixed at compile time rather than being an unreviewed user input.
IMAGE = os.getenv("MLOPS_KFP_IMAGE", "")
if not IMAGE or IMAGE.lower() in {"latest", "changeme"}:
    raise RuntimeError("Set MLOPS_KFP_IMAGE to an actual tested image first")

# The PVC must contain the full repo checkout and DVC-restored raw/feature files.
# A local Windows folder or an Airflow Docker mount is NOT a Kubernetes PVC.
WORKDIR = "/workspace/mlops"
COMMAND = ["python", "-m", "pipelines.kubeflow.run_stage"]


@dsl.container_component
def prepare_step(external_trace_id: str, data_revision: str, station: str,
                 image_digest: str, pointer: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["prepare", "--external-trace-id", external_trace_id,
              "--data-revision", data_revision, "--station", station,
              "--image-digest", image_digest, "--out", pointer.path],
    )


@dsl.container_component
def verify_feast_step(prepared: dsl.Input[dsl.Artifact],
                      pointer: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["feast", "--source", prepared.path, "--out", pointer.path],
    )


@dsl.container_component
def train_step(prepared: dsl.Input[dsl.Artifact],
               verified_feast: dsl.Input[dsl.Artifact],
               pointer: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["train", "--source", prepared.path,
              "--second", verified_feast.path, "--out", pointer.path],
    )


@dsl.container_component
def evaluate_step(trained: dsl.Input[dsl.Artifact],
                  pointer: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["evaluate", "--source", trained.path, "--out", pointer.path],
    )


@dsl.container_component
def review_handoff_step(gated: dsl.Input[dsl.Artifact],
                        pointer: dsl.Output[dsl.Artifact]):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["review_handoff", "--source", gated.path, "--out", pointer.path],
    )


@dsl.pipeline(name="student2-real-ml-training-validation")
def full_ml_pipeline(
    pipeline_run_id: str,
    data_revision: str,
    image_digest: str,
    station: str = "Aotizhongxin",
    pvc_name: str = "student2-mlops-workspace",
    mlflow_secret_name: str = "student2-mlflow-auth",
):
    # KFP parameters create an audit link to the Airflow run; prepare_data
    # retains its own run-specific ID. The two IDs must not be conflated.
    prep = prepare_step(external_trace_id=pipeline_run_id,
                        data_revision=data_revision, station=station,
                        image_digest=image_digest)
    feast = verify_feast_step(prepared=prep.outputs["pointer"])
    train = train_step(prepared=prep.outputs["pointer"],
                       verified_feast=feast.outputs["pointer"])
    gate = evaluate_step(trained=train.outputs["pointer"])
    handoff = review_handoff_step(gated=gate.outputs["pointer"])

    for step in (prep, feast, train, gate, handoff):
        step.set_caching_options(False)
        kubernetes.set_security_context(
            step,
            run_as_user=10001,
            run_as_group=10001,
            run_as_non_root=True,
        )
        step.set_env_variable("GIT_CONFIG_COUNT", "1")
        step.set_env_variable("GIT_CONFIG_KEY_0", "safe.directory")
        step.set_env_variable("GIT_CONFIG_VALUE_0", "/workspace/mlops")
        kubernetes.mount_pvc(step, pvc_name=pvc_name, mount_path=WORKDIR)

    # Username and password are K8s secret keys, never literal pipeline args.
    # The associated Secret must have keys 'username' and 'password'.
    for step in (train, gate):
        step.set_env_variable("MLFLOW_TRACKING_URI", "https://dagshub.com/mohdabdullahnazir/air-quality-forecasting-mlops.mlflow")
        kubernetes.use_secret_as_env(
            step,
            secret_name=mlflow_secret_name,
            secret_key_to_env={
                "username": "MLFLOW_TRACKING_USERNAME",
                "password": "MLFLOW_TRACKING_PASSWORD",
            },
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="pipelines/kubeflow/full_ml_pipeline.yaml")
    args = parser.parse_args()
    Compiler().compile(pipeline_func=full_ml_pipeline, package_path=args.output)
    print("COMPILED:", args.output)
    print("NOT EXECUTED: this requires a pre-staged PVC, image and MLflow secret")


if __name__ == "__main__":
    main()
