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
modules. A wheel alone is insufficient. The compact observations and selected
coefficients are included; see [paper reproduction](paper_reproduction.md) for
the saved-data check and the separate inputs needed for full refitting.
CPU analysis requires neither training submodules nor raw corpus data.

## Training and evaluation

Place the matching Bridge and harness sources at `external/Megatron-Bridge/`
and `external/lm-evaluation-harness/`. Include Bridge's pinned public Megatron-LM
dependency. Use the anonymous links in the README; this submission branch does
not distribute author-owned Git remotes or their submodule commit pointers.
The scaling manuscript repository and research vault are not submission dependencies.

`snapshot-*` values in historical provenance fields are anonymous identifiers,
not executable Git revisions. They preserve the distinction between source
versions without exposing their original commit IDs. Historical GPU launch
profiles also use placeholder runtime paths and accounts. For a new run, copy
the relevant profile, supply local paths and source bindings, and generate a
fresh execution manifest. Do not bypass source checks or reuse historical
authorization records to launch a new experiment.

New optimizer campaigns record the local Git source revision. If starting from
an anonymous source archive without `.git`, initialize a local repository and
commit the delivered sources first (`git init`, `git add .`, `git commit`). Use
your own local identity for that commit; do not attempt to resolve `snapshot-*`
labels as commits or recover author history. This creates new run provenance
and is unnecessary for replaying saved predictions.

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

The tracked fixture supports a planning check without launching training.
The local profile writes its temporary/cache files under `outputs/.cache/`:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline --profile bridge_smoke_local \
  --start-at tokenize --stop-after summary --dry-run
```

See [smoke checks](pipeline_smoke_runbook.md) for the GPU-dependent path.
