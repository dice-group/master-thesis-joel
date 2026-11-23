# Setting up a new machine

For CPU reproduction of the results only, steps 1 and 2 are enough. No GPU, CUDA or corpus is
needed. Run all commands from the repository root.

## 1. Clone

```bash
git clone --recurse-submodules git@github.com:dice-group/master-thesis-joel.git
cd master-thesis-joel
git submodule update --init --recursive
git submodule status --recursive
```

The repository pins exact commits of its two submodules, Megatron Bridge (with Megatron-LM) and
the LM Evaluation Harness. A leading space in `git submodule status` means the checkout matches the
pin. Do not use `git submodule update --remote`, which would move away from the pinned commits.

To update a submodule on purpose, commit inside the submodule, check out that commit, and commit
the new pointer in this repository.

## 2. Create the environment

On the PC2 clusters:

```bash
scripts/env/create_bridge_train.sh
conda run -n bridge-train python -V
```

Elsewhere, provide Conda and a CUDA toolchain, and set `CONDA_BASE` and
`BRIDGE_TRAIN_LOAD_MODULES=0`. For CPU analysis only, `envs/paper-cpu.txt` pins all packages.
Run repository code as `conda run -n bridge-train env PYTHONPATH=src:. ...`.

Check the setup by reproducing all results:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m analysis.multilingual_moe
```

## 3. Data that is not in Git

The smoke-test fixture in `data/fixtures/` is tracked. Corpora, checkpoints, generated
outputs and the full Stage 1 release (about 225 MB) are not stored in Git. The compact result
packages in `data/` are enough for every analysis.

Refitting the scaling laws needs the Stage 1 release tables under
`data/stage1_abcd_v1/tables/`. Obtain them from the maintainer and check them with:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -c "from multilingual_megatron.experiments.studies.stage1_fit.data import load_canonical_fit_data; x = load_canonical_fit_data(); print(len(x.rows), x.trajectory_count, x.readout_count)"
```

The expected output is `26300 64 400`. The loader also verifies the table hashes.

## 4. Check the pipeline

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline --profile bridge_smoke --start-at tokenize --stop-after summary
```
