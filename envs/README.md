# Environment Layout

## bridge-pipeline

Use `bridge-pipeline` for lightweight orchestration work:

- config validation
- sampling and data preparation
- tokenization and audits
- pipeline dry runs, summaries, and local smoke checks

Create or update it from the repo root:

```bash
conda env create -f envs/bridge-pipeline.yml
conda env update -n bridge-pipeline -f envs/bridge-pipeline.yml --prune
```

The numerical analysis packages are pinned to the environment recorded by the
sealed Stage 1 release. For an editable, CPU-only analysis install, use:

```bash
python -m pip install -e '.[analysis]'
```

Do not silently upgrade these packages while regenerating sealed results. A
new environment requires deterministic parity checks and a new artifact
manifest.

## bridge-train

Use `bridge-train` for Megatron Bridge training and GPU-native dependencies.
It intentionally carries CUDA, compiler, and native extension dependencies that
do not belong in the lighter orchestration environment.

Prefer the setup script because it performs the extra Bridge/native-extension
installation steps after the base Conda environment is created:

```bash
scripts/env/create_bridge_train.sh
```
