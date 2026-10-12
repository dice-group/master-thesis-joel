# Scaling Multilingual Mixture-of-Experts

## CPU reproduction

Run from the repository root with Python 3.12:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r envs/paper-cpu.txt
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m multilingual_megatron.devtools.run_test_suite reviewer_cpu
python -m result_analysis.scaling_law_fit.submission_replay --output outputs/replay
```

The output directory must be new. This replays the delivered RN12 and JointMoE
coefficients and scores; it does not rerun training.

## Training and refitting

Place the anonymous [Megatron Bridge](https://anonymous.4open.science/r/megatron-bridge-mmsl/README.md)
and [evaluation harness](https://anonymous.4open.science/r/lm-evaluation-harness-mmsl/README.md)
sources in `external/Megatron-Bridge/` and `external/lm-evaluation-harness/`.
Include Bridge's pinned Megatron-LM dependency, then run
`scripts/env/create_bridge_train.sh`. Set local paths and scheduler settings in
`configs/`; training requires corpus/tokenizer manifests and GPU resources.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline --help
PYTHONPATH=src:. python -m multilingual_megatron.experiments.scaling.stage1_fit.paper_refit --help
```

Refitting requires the inputs specified in `configs/stage1_fit/` and local Git
provenance. For an archive checkout, initialize and commit a local Git repository
first. Anonymous `snapshot-*` labels are historical identifiers, not Git revisions.
