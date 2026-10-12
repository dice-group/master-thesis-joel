# Setup

Run commands from the root of the source checkout. See the
[anonymous repository links](../README.md#anonymous-repositories) for this
repository, Megatron Bridge and LM Evaluation Harness.

## CPU analysis

Python 3.12 on Linux is the documented CPU environment:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r envs/paper-cpu.txt
python -m pip install --no-deps --no-build-isolation -e .
```

Use a source checkout, since `result_analysis` contains source-level analysis
modules. A wheel alone is insufficient. Obtain the matching observation and
coefficient package separately; see [paper reproduction](paper_reproduction.md).
CPU analysis requires neither training submodules nor raw corpus data.

## Training and evaluation

Place the matching Bridge and harness sources at `external/Megatron-Bridge/`
and `external/lm-evaluation-harness/`. Include Bridge's pinned Megatron-LM
dependency. In a Git checkout with authorized remote access, initialize the
commits pinned by the superproject:

```bash
git submodule update --init --recursive
git submodule status --recursive
```

Do not use `submodule update --remote` to reproduce a pinned experiment.
Anonymous source downloads should use the linked snapshots rather than private
Git remotes. The thesis manuscript repository and research vault are not required
submission dependencies.

Follow [environment setup](../envs/README.md). The training helper is
`scripts/env/create_bridge_train.sh`; on a different cluster, configure
`CONDA_BASE` and `BRIDGE_TRAIN_LOAD_MODULES=0` as appropriate. Replace account,
partition and filesystem settings in copied runtime profiles, preserving the
scientific study definitions. Use `conda run -n bridge-train env PYTHONPATH=src:.`
for repository commands.

## Data and verification

Real corpora, tokenizers, checkpoints and sealed release tables must be restored
from their corresponding manifests. Never substitute the earlier fixed-LR
release for the main JointMoE-LR grid; see the [data guide](stage1_data_package.md).

The tracked fixture supports a planning check without launching training:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline --profile bridge_smoke_local \
  --start-at tokenize --stop-after summary --dry-run
```

See [smoke checks](pipeline_smoke_runbook.md) for the GPU-dependent path.
