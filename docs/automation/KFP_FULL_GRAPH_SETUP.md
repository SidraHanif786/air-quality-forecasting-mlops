# Student 2 — real ML KFP graph (infrastructure-dependent)

**Status:** Code scaffold prepared and syntax-checked, **not** yet compiled against the student's KFP v2 SDK or executed on the Kind cluster. Keep the previously successful `phase5_smoke.py/.yaml` and Phase 6 Airflow setup intact until this pipeline has its own successful KFP run.

## Graph / existing code reused

```
prepare_data [dataset checksum, schema, causal features, chronological splits]
   -> verify_feast [full Feast historical retrieval versus direct features]
      -> train_from_manifest [persistence, 2 RF, 2 XGB, hosted MLflow]
         -> evaluate [hosted MLflow evidence, quality policy, Feast gate]
            -> review_handoff [approval pending, deployment blocked]
```

The stage adaptor is `pipelines/kubeflow/run_stage.py`. It imports the **existing** `pipelines/common/prepare.py`, `verify_feast.py`, `train.py`, and `evaluate.py` modules. It does not modify the frozen final test report, original models or prior run folders.

### Hard prerequisites for a real cluster run

1. **Accessible prepopulated PVC:** In `kubeflow` namespace, create/provision a persistent volume claim named `student2-mlops-workspace`. It must be pre-populated with the *full* compatible `student2/automation` checkout (including `.git`, DVC metadata, the exact raw CSV, the DVC-restored feature Parquet, Feast definitions/registry, and `requirements.txt`) at its root. The claim must be writable by your workload. A Windows directory, an Airflow Docker mount or the KFP artifact store alone is **not** the required PVC. Verify the claim exists and is Bound before submitting; source files must be accessible at `/workspace/mlops` inside every KFP pod. The checkout must contain this patch's `run_stage.py` and `full_ml_pipeline.py`.
2. **Real container image:** Build `Dockerfile.full` from your repo root (`docker build -f pipelines/kubeflow/Dockerfile.full -t air-quality-kfp:student2-dev .`). For local Kind use, import it into the relevant Kind cluster using `kind load docker-image air-quality-kfp:student2-dev --name student2-kfp`, **only if** that's your actual Kind cluster name and all KFP nodes have it. For remote Kubernetes use a cluster-accessible, preferably digest-pinned registry image. No credentials are baked into the image. Building this pinned requirements image can be large and should be done once.
3. **MLflow secrets:** Provision a Kubernetes Secret named `student2-mlflow-auth` **directly in the `kubeflow` namespace**, with `username` and `password` keys corresponding to your authorized DagsHub MLflow credentials. Never commit the values, paste them into chat, or place them in pipeline parameters. `kfp.kubernetes.use_secret_as_env` injects them into train/evaluate pods.
4. **Feast registry / path:** Prepare Feast registry once at the correct checkout location; `python -m feature_store.setup_store` uses the restored feature Parquet and writes its local registry. Confirm `python -m feature_store.historical` can retrieve real features in that mounted environment. Never copy your Windows-specific Feast registry file blindly to a Linux path without validating it.
5. **KFP artifact backing store / pod network:** KFP launcher must be able to upload/download small JSON pointer artifacts between stages. Your Kind cluster must have a working artifact store and suitable image-pull access. KFP success on a smoke YAML alone does not establish these requirements.
6. **Resources:** This graph retrains all five configured models. Plan enough CPU/memory and Kubernetes available storage; leave time for training and MLflow network calls.

### Compile — VS Code PowerShell in the repo root

```powershell
# Use your existing .venv-kfp only, do not change the working .venv.
& .\.venv-kfp\Scripts\python.exe -m pip install 'kfp-kubernetes==2.18.0'
$env:MLOPS_KFP_IMAGE = 'air-quality-kfp:student2-dev' # only after building/loading the real image
& .\.venv-kfp\Scripts\python.exe -m pipelines.kubeflow.full_ml_pipeline --output pipelines/kubeflow/full_ml_pipeline.yaml
```

The resulting YAML is **compiled only**. Its presence does not prove deployment. Keep the image tag unpinned only for the isolated local demo; production must use verified image digest.

### Check prerequisites (read-only)

```powershell
kubectl --context kind-student2-kfp -n kubeflow get pvc
kubectl --context kind-student2-kfp -n kubeflow get pods
kubectl --context kind-student2-kfp -n kubeflow get secret student2-mlflow-auth -o name
```

Do **not** create, overwrite or expose secrets in chat. Once the PVC, image and secret are verified, submit a KFP run with required parameters:

- `pipeline_run_id`: unique trace ID; may be supplied by Airflow
- `data_revision`: must match the repository's configured raw CSV MD5
- `station`: `Aotizhongxin`
- `image_digest`: exact sha256 of the image in a reviewed environment; for local test only, an explicitly documented unverified claim (the adapter labels it `image_digest_verified=false`)
- `pvc_name` and `mlflow_secret_name`: the existing approved cluster resources

The parent `prepare_data` module generates a *separate* `run-...` ID. This is expected; the KFP pointer also records the external Airflow trace ID to establish the relationship. Never claim these are identical.

### Integration safety

Do **not** change the existing Airflow bridge's `KFP_PIPELINE_FILE` to this YAML before this full KFP run succeeds independently. The bridge currently has only a smoke-flow default and has not been taught full-pipeline readiness checks.

Expected KFP steps: `prepare-step`, `verify-feast-step`, `train-step`, `evaluate-step`, `review-handoff-step`. A training or quality-gate exception fails the KFP run and prevents review handoff. `review_handoff` is expressly **not** a production approval or AWS deployment. Real reviewer approval / AWS deployment / rollback are separate Phase 8/9 requirements.
