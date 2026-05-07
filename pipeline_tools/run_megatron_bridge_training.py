#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run a Megatron Bridge recipe and emit pipeline-friendly artifacts."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import time
from pathlib import Path


def _prepend_bridge_venv_cuda_libs(env: dict[str, str], bridge_root: Path) -> None:
    """Prefer CUDA libraries bundled with the Bridge venv."""
    if str(env.get("BRIDGE_PREFER_VENV_CUDA_LIBS", "")).strip() != "1":
        return

    lib_root = bridge_root / ".venv" / "lib"
    lib_dirs = [
        path
        for path in sorted(lib_root.glob("python*/site-packages/nvidia/*/lib"))
        if path.is_dir()
    ]
    lib_dirs.extend(
        path
        for path in sorted(lib_root.glob("python*/site-packages/transformer_engine/wheel_lib"))
        if path.is_dir()
    )
    if not lib_dirs:
        return

    existing = str(env.get("LD_LIBRARY_PATH", "")).strip()
    entries = [str(path) for path in lib_dirs]
    if existing:
        entries.append(existing)
    env["LD_LIBRARY_PATH"] = ":".join(entries)


def _prepare_pybind11_shim(output_dir: Path, env: dict[str, str]) -> Path | None:
    """Provide the small ``python -m pybind11 --includes`` surface Megatron needs.

    The Otus ``merlin`` environment has torch and the pybind11 headers bundled
    under torch, but it does not install the pybind11 Python package. Megatron
    Core's dataset helper Makefile shells out to ``python -m pybind11
    --includes``; this runtime shim keeps that compile step working without
    mutating the cluster environment.
    """
    if str(env.get("PROOF_ENABLE_PYBIND11_SHIM", "")).strip() != "1":
        return None

    shim_root = output_dir / "runtime_shims"
    package_dir = shim_root / "pybind11"
    package_dir.mkdir(parents=True, exist_ok=True)
    init_py = package_dir / "__init__.py"
    main_py = package_dir / "__main__.py"
    init_py.write_text(
        "\n".join(
            [
                "from pathlib import Path",
                "",
                "def get_include(user=False):",
                "    import torch",
                "    return str(Path(torch.__file__).resolve().parent / 'include')",
                "",
            ]
        ),
        encoding="utf-8",
    )
    main_py.write_text(
        "\n".join(
            [
                "import sys",
                "import sysconfig",
                "from . import get_include",
                "",
                "if '--includes' in sys.argv:",
                "    print(f\"-I{sysconfig.get_paths()['include']} -I{get_include()}\")",
                "else:",
                "    raise SystemExit('unsupported pybind11 shim invocation')",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return shim_root


def _load_manifest(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Missing Megatron data manifest: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "megatron_gpt":
        raise SystemExit(f"Unsupported manifest format in {path}: {payload.get('format')!r}")
    return payload


def _resolve_master_port() -> str:
    explicit = str(os.environ.get("MASTER_PORT", "")).strip()
    if explicit:
        return explicit
    if str(os.environ.get("SLURM_NNODES", "1")).strip() in {"", "1"}:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("", 0))
            return str(sock.getsockname()[1])
    raw_job_id = str(os.environ.get("SLURM_JOB_ID", "")).strip()
    if raw_job_id.isdigit():
        return str(20000 + (int(raw_job_id) % 40000))
    return str(20000 + (os.getpid() % 40000))


def _resolve_master_addr() -> str:
    explicit = str(os.environ.get("MASTER_ADDR", "")).strip()
    if explicit:
        return explicit
    nodelist = str(os.environ.get("SLURM_JOB_NODELIST", "")).strip()
    if nodelist:
        try:
            result = subprocess.run(
                ["scontrol", "show", "hostnames", nodelist],
                capture_output=True,
                text=True,
                check=False,
            )
            first = (result.stdout or "").strip().splitlines()[0]
            if first:
                return first
        except Exception:
            pass
    return socket.gethostname()


def _blend_value(manifest: dict) -> list[object]:
    prefixes = [str(item) for item in manifest.get("prefixes", []) if str(item).strip()]
    if not prefixes:
        raise SystemExit("Megatron data manifest has no prefixes.")
    weights = manifest.get("weights")
    if isinstance(weights, list) and weights:
        return [prefixes, [float(item) for item in weights]]
    return [prefixes, None]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--dataset", default="llm-pretrain-mock")
    parser.add_argument("--data-manifest", default="")
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--seq-length", type=int, default=512)
    parser.add_argument("--train-iters", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--eval-iters", type=int, default=1)
    parser.add_argument("--global-batch-size", type=int, default=4)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--hf-path", default="")
    parser.add_argument("--launcher", choices=["uv", "python"], default="uv")
    parser.add_argument("--python-executable", default="python")
    parser.add_argument("--extra-override", action="append", default=[])
    args = parser.parse_args()

    bridge_root = Path(args.bridge_root).resolve()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_recipe = repo_root / "pipeline_tools" / "run_study_bridge_recipe.py"
    if not run_recipe.exists():
        raise SystemExit(f"Missing study Bridge training entrypoint: {run_recipe}")

    nnodes = max(1, int(args.nnodes))
    if args.launcher == "uv":
        cmd = ["uv", "run", "--no-sync", "python"]
    else:
        cmd = [str(args.python_executable)]
    cmd.extend(
        [
            "-m",
            "torch.distributed.run",
            f"--nnodes={nnodes}",
            f"--nproc_per_node={int(args.nproc_per_node)}",
        ]
    )
    master_addr = _resolve_master_addr() if nnodes > 1 else str(os.environ.get("MASTER_ADDR", "")).strip()
    master_port = _resolve_master_port()
    if master_addr:
        cmd.append(f"--master_addr={master_addr}")
    cmd.append(f"--master_port={master_port}")
    if nnodes > 1:
        cmd.append("--node_rank=${SLURM_PROCID}")
    cmd.extend(
        [
            str(run_recipe),
            "--recipe",
            str(args.recipe),
            "--dataset",
            str(args.dataset),
            "--seq_length",
            str(int(args.seq_length)),
        ]
    )
    if args.hf_path:
        cmd.extend(["--hf_path", str(args.hf_path)])
    cmd.extend(
        [
            f"train.train_iters={int(args.train_iters)}",
            f"train.global_batch_size={int(args.global_batch_size)}",
            f"train.micro_batch_size={int(args.micro_batch_size)}",
            f"validation.eval_interval={int(args.eval_interval)}",
            f"validation.eval_iters={int(args.eval_iters)}",
            "scheduler.lr_warmup_iters=1",
            f"scheduler.lr_decay_iters={max(1, int(args.train_iters))}",
            f"logger.log_interval={int(args.log_interval)}",
            f"checkpoint.save={output_dir / 'checkpoints'}",
            f"checkpoint.save_interval={max(1, int(args.train_iters))}",
        ]
    )
    if str(os.environ.get("BRIDGE_LOG_THROUGHPUT", "")).strip() in {"1", "true", "True", "yes"}:
        cmd.append("logger.log_throughput=true")
        cmd.append("logger.log_throughput_to_tensorboard=false")
        window_size = str(os.environ.get("BRIDGE_THROUGHPUT_WINDOW_SIZE", "")).strip()
        if window_size:
            cmd.append(f"logger.throughput_window_size={int(window_size)}")
    if args.dataset == "llm-pretrain":
        manifest_path = Path(args.data_manifest).resolve() if args.data_manifest else output_dir / "missing_manifest.json"
        manifest = _load_manifest(manifest_path)
        json_overrides = {
            "dataset.blend": _blend_value(manifest),
            "dataset.path_to_cache": str(output_dir / "dataset_cache"),
        }
        tokenizer_type = str(manifest.get("tokenizer_type", "")).strip()
        tokenizer_model = str(manifest.get("tokenizer_model", "")).strip()
        if tokenizer_type:
            json_overrides["tokenizer.tokenizer_type"] = tokenizer_type
        if tokenizer_model:
            json_overrides["tokenizer.tokenizer_model"] = tokenizer_model
        overrides_path = output_dir / "bridge_overrides.json"
        overrides_path.write_text(json.dumps(json_overrides, indent=2) + "\n", encoding="utf-8")
        cmd.extend(["--overrides-json", str(overrides_path)])
    cmd.extend(str(item) for item in args.extra_override)

    env = dict(os.environ)
    env["NEMO_EXPERIMENTS_DIR"] = str(output_dir / "nemo_experiments")
    pybind11_shim_root = _prepare_pybind11_shim(output_dir, env)
    pythonpath_entries = [
        str(repo_root),
        str(bridge_root / "src"),
        str(bridge_root / "3rdparty" / "Megatron-LM"),
    ]
    if pybind11_shim_root is not None:
        pythonpath_entries.insert(0, str(pybind11_shim_root))
    existing_pythonpath = env.get("PYTHONPATH", "")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    env["PYTHONPATH"] = ":".join(pythonpath_entries)
    _prepend_bridge_venv_cuda_libs(env, bridge_root)

    started = time.time()
    (output_dir / "bridge_command.json").write_text(
        json.dumps({"cmd": cmd, "cwd": str(bridge_root)}, indent=2) + "\n",
        encoding="utf-8",
    )
    if nnodes > 1:
        env["MASTER_ADDR"] = master_addr
        env["MASTER_PORT"] = master_port
        inner_cmd = " ".join(
            item if item == "--node_rank=${SLURM_PROCID}" else shlex.quote(item)
            for item in cmd
        )
        srun_cmd = [
            "srun",
            "--nodes",
            str(nnodes),
            "--ntasks",
            str(nnodes),
            "--ntasks-per-node",
            "1",
            "bash",
            "-lc",
            inner_cmd,
        ]
        subprocess.run(srun_cmd, check=True, cwd=str(bridge_root), env=env)
    else:
        subprocess.run(cmd, check=True, cwd=str(bridge_root), env=env)
    runtime = time.time() - started

    train_results = {
        "backend": "megatron_bridge",
        "recipe": args.recipe,
        "dataset": args.dataset,
        "train_runtime": runtime,
        "train_loss": None,
        "num_input_tokens_seen": int(args.train_iters) * int(args.global_batch_size) * int(args.seq_length),
    }
    (output_dir / "train_results.json").write_text(json.dumps(train_results, indent=2) + "\n", encoding="utf-8")
    trainer_state = {
        "backend": "megatron_bridge",
        "log_history": [],
        "global_step": int(args.train_iters),
    }
    (output_dir / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2) + "\n", encoding="utf-8")
    (output_dir / ".training_complete").write_text("ok\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
