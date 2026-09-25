# New-machine onboarding

This restores the exact code state and identifies the local artifacts required
for training or Stage-1 analysis. Run commands from the repository root.

For CPU paper replay only, start with [paper reproduction](paper_reproduction.md).
That path needs the released input bundle and pinned CPU environment, but no
private submodule, CUDA installation or raw corpus. The steps below describe
the separate full-experiment/development setup.

## 1. Clone the pinned code state

GitHub SSH access is required for the root repository and its private
submodules.

```bash
git clone --recurse-submodules git@github.com:dice-group/master-thesis-joel.git
cd master-thesis-joel
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
```

The superproject commit pins every submodule commit; `.gitmodules` branch
names are not pins. A leading space in `git submodule status` means the
checkout matches its pin. `-` means uninitialized, `+` means the wrong
commit, and `U` means a conflict. Do not use `git submodule update --remote`
during onboarding.

The pinned hierarchy includes Megatron Bridge, its nested Megatron-LM checkout,
lm-evaluation-harness, the thesis repository, and the research vault.

For an intentional submodule update:

1. Commit and push changes inside the submodule.
2. Check out that exact commit in the parent repository.
3. Stage the submodule path and commit the updated gitlink in the parent.
4. For Megatron-LM, first commit its gitlink in Megatron Bridge, then update the
   Megatron Bridge gitlink in this repository.

Never maintain a second handwritten commit list; inspect the authoritative pins
with `git submodule status --recursive` at the target superproject commit.

## 2. Create the environment

On PC2:

```bash
scripts/env/create_bridge_train.sh
conda run -n bridge-train python -V
```

Elsewhere, provide an appropriate Conda installation and CUDA toolchain; set
`CONDA_BASE` and `BRIDGE_TRAIN_LOAD_MODULES=0` when the PC2 module stack is
unavailable. Run repository Python and tests as
`conda run -n bridge-train env PYTHONPATH=src:. ...`.

## 3. Restore non-Git artifacts

For the current RN14 paper and six analysis workflows, follow
[paper reproduction](paper_reproduction.md). The older release restoration
below supports historical fits and release audits; it is not the complete
current-paper reproduction package.


The smoke fixture is tracked and works after cloning. Real corpora, checkpoints,
generated experiment outputs, the local paper-source cache, and the sealed
Stage-1 binary release are intentionally not stored in ordinary Git.

A fresh clone currently cannot run the definitive Stage-1 fit. Its minimal
portable bundle is about 7 MiB and must preserve these paths:

```text
result_analysis/stage1_abcd_v1/tables/trajectories.parquet
result_analysis/stage1_abcd_v1/tables/readouts.parquet
result_analysis/stage1_abcd_v1/tables/model_configs.parquet
result_analysis/stage1_abcd_v1/tables/validation_language.parquet
result_analysis/stage1_abcd_v1/tables/data_exposure.parquet
outputs/pipeline_runs/stage1_ad_poststudy_20260730/control/archived_result_records/result_analysis/stage1_abcd_v1/release_manifest.json
```

The complete analysis release is about 225 MiB and is optional for the core fit.
Publish these as immutable, versioned artifacts in a private release or object
store, with a tracked retrieval URL, SHA-256, file inventory, and restore root.
Do not reconstruct a partial release or commit generated Parquet/checkpoints to
ordinary Git. Raw corpora and checkpoints require separate licensed storage and
are not required for fitting the released losses.

Until a durable artifact URL is registered, obtain the sealed bundle from the
maintainer and verify it after restoration:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -c "from multilingual_megatron.experiments.thesis.stage1_fit.data import load_canonical_fit_data; x=load_canonical_fit_data(); print(len(x.rows), x.trajectory_count, x.readout_count)"
```

Expected output is `26300 64 400`; the loader also verifies the frozen
manifest and table hashes.

## 4. Restore local paper sources when needed

The ignored arXiv TeX projects live under
`external/research/master_thesis/.reference-paper-sources/`. Their arXiv IDs
are listed in both `AGENTS.md` files. Download them again on a new machine;
never commit or modify them as thesis sources.

## 5. Verify the installation

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline --profile bridge_smoke_local \
  --start-at tokenize --stop-after summary --dry-run
```
