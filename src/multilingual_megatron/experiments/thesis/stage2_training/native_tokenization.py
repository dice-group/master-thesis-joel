#!/usr/bin/env python3
"""Prepare and submit native-tokenizer K200 jobs with fixed document lineage."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.pipeline.stages.sampling.fineweb_v2_policy import (
    canonical_json_sha256,
    sha256_file,
)
from multilingual_megatron.pipeline.stages.tokenization.fineweb_v2_presplit import (
    PresplitTokenizationError,
    _resolve_output_tokenizer,
)
from multilingual_megatron.pipeline.stages.tokenizer_training.multilingual_audit import require_multilingual_audit


class Stage2NativeTokenizationError(ValueError):
    """Raised when the frozen Stage-2 tokenization contract is incomplete."""


def _load(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise Stage2NativeTokenizationError(f"invalid JSON artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise Stage2NativeTokenizationError(f"expected JSON object: {path}")
    return payload


def _write_new(path: Path, payload: Mapping[str, Any] | str) -> None:
    if path.exists():
        raise Stage2NativeTokenizationError(f"refusing to overwrite artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def _resolved(path: Path, value: Any, *, field: str, require: bool = True) -> Path:
    candidate = Path(str(value or ""))
    candidate = (candidate if candidate.is_absolute() else path.parent / candidate).resolve()
    if require and not candidate.exists():
        raise Stage2NativeTokenizationError(f"missing {field}: {candidate}")
    return candidate


def _validated(config_path: Path, *, allow_pending_tokenizers: bool = False) -> dict[str, Any]:
    config_path = config_path.resolve()
    raw = _load(config_path)
    if raw.get("schema") != "stage2_native_k200_tokenization/v1":
        raise Stage2NativeTokenizationError("unsupported Stage-2 tokenization config schema")
    repo_root = config_path.parents[3]
    resolve = lambda value, field, require=True: _resolved(  # noqa: E731
        repo_root / "placeholder", value, field=field, require=require
    )
    paths = {
        "config": config_path,
        "repo_root": repo_root,
        "corpus_manifest": resolve(raw.get("corpus_manifest"), "corpus_manifest"),
        "sampling_plan": resolve(raw.get("sampling_plan"), "sampling_plan"),
        "selection_tokenizer_model": resolve(
            raw.get("selection_tokenizer_model"), "selection_tokenizer_model"
        ),
        "output_tokenizer_manifest": resolve(
            raw.get("output_tokenizer_manifest"),
            "output_tokenizer_manifest",
            not allow_pending_tokenizers,
        ),
        "output_root": resolve(raw.get("output_root"), "output_root", False),
        "bridge_root": resolve(raw.get("bridge_root"), "bridge_root"),
    }
    tokenizers = raw.get("tokenizers")
    if (
        not isinstance(tokenizers, list) or not tokenizers
        or any(not isinstance(value, str) or not value.strip() for value in tokenizers)
        or len(set(tokenizers)) != len(tokenizers)
    ):
        raise Stage2NativeTokenizationError("non-empty unique tokenizer IDs are required")
    for field in ("array_ranks", "array_concurrency_per_tokenizer", "workers_per_rank"):
        if not isinstance(raw.get(field), int) or int(raw[field]) <= 0:
            raise Stage2NativeTokenizationError(f"{field} must be a positive integer")
    if int(raw["array_ranks"]) != 200:
        raise Stage2NativeTokenizationError("the frozen K200 contract requires 200 array ranks")
    if paths["output_tokenizer_manifest"].is_file():
        selection_hash = sha256_file(paths["selection_tokenizer_model"])
        for tokenizer_id in tokenizers:
            try:
                _resolve_output_tokenizer(
                    selection_tokenizer_model_path=paths["selection_tokenizer_model"],
                    selection_tokenizer_model_sha256=selection_hash,
                    tokenizer_manifest_path=paths["output_tokenizer_manifest"],
                    tokenizer_id=str(tokenizer_id),
                )
            except PresplitTokenizationError as exc:
                raise Stage2NativeTokenizationError(str(exc)) from exc
        required_audit = raw.get("required_multilingual_audit_sha256")
        if required_audit is not None:
            manifest = _load(paths["output_tokenizer_manifest"])
            for tokenizer_id in tokenizers:
                entry = manifest["tokenizers"][tokenizer_id]
                try:
                    require_multilingual_audit(
                        entry["native_bpe"].get("multilingual_audit"),
                        manifest_sha256=required_audit,
                        tokenizer_sha256=entry["tokenizer_model_sha256"],
                        corpus_manifest_sha256=sha256_file(paths["corpus_manifest"]),
                    )
                except ValueError as exc:
                    raise Stage2NativeTokenizationError(str(exc)) from exc
    return {"raw": raw, "paths": paths, "tokenizers": [str(value) for value in tokenizers]}


def _directives(config: Mapping[str, Any], *, name: str, kind: str, log: Path) -> list[str]:
    slurm = config["slurm"]
    resource = slurm[kind]
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={name}",
        f"#SBATCH --partition={slurm['partition']}",
        f"#SBATCH --account={slurm['account']}",
        f"#SBATCH --cpus-per-task={resource['cpus']}",
        f"#SBATCH --mem={resource['memory']}",
        f"#SBATCH --time={resource['time']}",
        f"#SBATCH --output={log}",
        f"#SBATCH --chdir={config['_repo_root']}",
        f"#SBATCH --export={slurm['export']}",
    ]
    if kind == "worker":
        lines.append(
            f"#SBATCH --array=0-{config['array_ranks'] - 1}%"
            f"{config['array_concurrency_per_tokenizer']}"
        )
    return lines


def _body(
    config: Mapping[str, Any],
    command: Sequence[str],
    *,
    source_hash: str,
    preprocess_path: Path,
    preprocess_hash: str,
) -> list[str]:
    env = config["environment"]
    modules = " ".join(shlex.quote(str(value)) for value in env["modules"])
    return [
        "set -euo pipefail",
        f"export PATH={shlex.quote(config['slurm']['bin'])}:$PATH",
        "set +u",
        f"source {shlex.quote(env['module_init'])}",
        "set -u",
        "module purge",
        f"module load {modules}",
        "set +u",
        f"source {shlex.quote(env['conda_init'])}",
        f"conda activate {shlex.quote(env['conda_env'])}",
        "set -u",
        "export PYTHONPATH=src:.",
        "export PYTHONUNBUFFERED=1",
        f"export TMPDIR={shlex.quote(env['tmpdir'])}",
        (
            f"test \"$(sha256sum src/multilingual_megatron/pipeline/stages/tokenization/"
            f"fineweb_v2_presplit.py | cut -d\x27 \x27 -f1)\" = {shlex.quote(source_hash)}"
        ),
        (
            f"test \"$(sha256sum {shlex.quote(str(preprocess_path))} | cut -d\x27 \x27 -f1)\" = "
            f"{shlex.quote(preprocess_hash)}"
        ),
        shlex.join(command),
    ]


def prepare(config_path: Path) -> dict[str, Any]:
    resolved = _validated(config_path)
    raw, paths = resolved["raw"], resolved["paths"]
    root = paths["output_root"]
    if root.exists():
        raise Stage2NativeTokenizationError(f"output root already exists: {root}")
    control, logs = root / "control", root / "logs"
    control.mkdir(parents=True)
    logs.mkdir(parents=True)
    raw = {**raw, "_repo_root": str(paths["repo_root"])}
    module = "multilingual_megatron.pipeline.stages.tokenization.fineweb_v2_presplit"
    python = str(raw["environment"]["python"])
    source_hash = sha256_file(
        paths["repo_root"]
        / "src/multilingual_megatron/pipeline/stages/tokenization/fineweb_v2_presplit.py"
    )
    preprocess_path = (
        paths["bridge_root"] / "3rdparty" / "Megatron-LM" / "tools" / "preprocess_data.py"
    )
    preprocess_hash = sha256_file(preprocess_path)
    scripts: dict[str, dict[str, str]] = {}
    for index, tokenizer_id in enumerate(resolved["tokenizers"]):
        short = f"tok{index + 1}"
        work = root / "work" / tokenizer_id
        output = root / "tokenized" / tokenizer_id
        commands = {
            "plan": [
                python, "-m", module, "plan",
                "--corpus-manifest", str(paths["corpus_manifest"]),
                "--sampling-plan", str(paths["sampling_plan"]),
                "--tokenizer-model", str(paths["selection_tokenizer_model"]),
                "--output-tokenizer-manifest", str(paths["output_tokenizer_manifest"]),
                "--output-tokenizer-id", tokenizer_id,
                "--plan-dir", str(work / "plan"),
                "--array-ranks", str(raw["array_ranks"]),
                "--verification-workers", str(raw["verification_workers"]),
            ],
            "worker": [
                python, "-m", module, "worker",
                "--plan-dir", str(work / "plan"),
                "--ranks-dir", str(work / "ranks"),
                "--bridge-root", str(paths["bridge_root"]),
                "--python-executable", python,
                "--workers", str(raw["workers_per_rank"]),
                "--partitions-per-language", str(raw["partitions_per_language"]),
            ],
            "merge": [
                python, "-m", module, "merge",
                "--plan-dir", str(work / "plan"),
                "--ranks-dir", str(work / "ranks"),
                "--output-dir", str(output),
            ],
        }
        scripts[tokenizer_id] = {}
        for kind, command in commands.items():
            suffix = "%A_%a" if kind == "worker" else "%j"
            script = control / f"{short}_{kind}.sbatch"
            content = "\n".join(
                [
                    *_directives(
                        raw,
                        name=f"s2-{short}-{kind}",
                        kind=kind,
                        log=logs / f"{short}_{kind}.{suffix}.log",
                    ),
                    *_body(
                        raw,
                        command,
                        source_hash=source_hash,
                        preprocess_path=preprocess_path,
                        preprocess_hash=preprocess_hash,
                    ),
                    "",
                ]
            )
            _write_new(script, content)
            scripts[tokenizer_id][kind] = str(script)
    seal_script = control / "seal.sbatch"
    seal_command = [python, "-m", __name__, "seal", "--config", str(config_path.resolve())]
    _write_new(
        seal_script,
        "\n".join(
            [
                *_directives(raw, name="s2-token-seal", kind="seal", log=logs / "seal.%j.log"),
                *_body(
                    raw,
                    seal_command,
                    source_hash=source_hash,
                    preprocess_path=preprocess_path,
                    preprocess_hash=preprocess_hash,
                ),
                "",
            ]
        ),
    )
    script_hashes = {
        script: sha256_file(Path(script))
        for tokenizer_scripts in scripts.values()
        for script in tokenizer_scripts.values()
    }
    script_hashes[str(seal_script)] = sha256_file(seal_script)
    contract = {
        "schema": "stage2_native_k200_tokenization_scripts/v2",
        "config_path": str(config_path.resolve()),
        "config_file_sha256": sha256_file(config_path.resolve()),
        "corpus_manifest_file_sha256": sha256_file(paths["corpus_manifest"]),
        "sampling_plan_file_sha256": sha256_file(paths["sampling_plan"]),
        "selection_tokenizer_model_sha256": sha256_file(paths["selection_tokenizer_model"]),
        "source_file_sha256": source_hash,
        "preprocess_file_sha256": preprocess_hash,
        "tokenizer_manifest_file_sha256": sha256_file(paths["output_tokenizer_manifest"]),
        "scripts": scripts,
        "seal_script": str(seal_script),
        "script_file_sha256": script_hashes,
    }
    contract["contract_payload_sha256"] = canonical_json_sha256(contract)
    _write_new(control / "contract.json", contract)
    return contract


def _prepared_contract(config_path: Path) -> dict[str, Any]:
    resolved = _validated(config_path)
    paths = resolved["paths"]
    contract_path = paths["output_root"] / "control" / "contract.json"
    if not contract_path.exists():
        return prepare(config_path)
    contract = _load(contract_path)
    if contract.get("schema") != "stage2_native_k200_tokenization_scripts/v2":
        raise Stage2NativeTokenizationError(f"unsupported prepared contract: {contract_path}")
    recorded_payload_hash = contract.get("contract_payload_sha256")
    unsigned = {key: value for key, value in contract.items() if key != "contract_payload_sha256"}
    if recorded_payload_hash != canonical_json_sha256(unsigned):
        raise Stage2NativeTokenizationError(f"prepared contract hash mismatch: {contract_path}")
    expected = {
        "config_path": str(config_path.resolve()),
        "config_file_sha256": sha256_file(config_path.resolve()),
        "corpus_manifest_file_sha256": sha256_file(paths["corpus_manifest"]),
        "sampling_plan_file_sha256": sha256_file(paths["sampling_plan"]),
        "selection_tokenizer_model_sha256": sha256_file(paths["selection_tokenizer_model"]),
        "source_file_sha256": sha256_file(
            paths["repo_root"]
            / "src/multilingual_megatron/pipeline/stages/tokenization/fineweb_v2_presplit.py"
        ),
        "preprocess_file_sha256": sha256_file(
            paths["bridge_root"] / "3rdparty" / "Megatron-LM" / "tools" / "preprocess_data.py"
        ),
        "tokenizer_manifest_file_sha256": sha256_file(paths["output_tokenizer_manifest"]),
    }
    for field, value in expected.items():
        if contract.get(field) != value:
            raise Stage2NativeTokenizationError(f"prepared contract {field} mismatch")
    script_hashes = contract.get("script_file_sha256")
    if not isinstance(script_hashes, dict) or not script_hashes:
        raise Stage2NativeTokenizationError("prepared contract has no script hashes")
    for script, expected_hash in script_hashes.items():
        script_path = Path(script)
        if not script_path.is_file() or sha256_file(script_path) != expected_hash:
            raise Stage2NativeTokenizationError(f"prepared script hash mismatch: {script_path}")
        subprocess.run(["bash", "-n", str(script_path)], check=True)
    return contract


def _submit(script: str, *, sbatch: Path, dependency: str | None = None) -> str:
    command = [str(sbatch), "--parsable"]
    if dependency:
        command.append(f"--dependency=afterok:{dependency}")
    command.append(script)
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip().split(";")[0]


def submit(config_path: Path) -> dict[str, Any]:
    contract = _prepared_contract(config_path)
    resolved = _validated(config_path)
    sbatch = Path(resolved["raw"]["slurm"]["bin"]) / "sbatch"
    jobs: dict[str, dict[str, str]] = {}
    merge_jobs: list[str] = []
    for tokenizer_id, scripts in contract["scripts"].items():
        plan_job = _submit(scripts["plan"], sbatch=sbatch)
        worker_job = _submit(scripts["worker"], sbatch=sbatch, dependency=plan_job)
        merge_job = _submit(scripts["merge"], sbatch=sbatch, dependency=worker_job)
        jobs[tokenizer_id] = {"plan": plan_job, "worker": worker_job, "merge": merge_job}
        merge_jobs.append(merge_job)
    seal_job = _submit(contract["seal_script"], sbatch=sbatch, dependency=":".join(merge_jobs))
    receipt = {
        "schema": "stage2_native_k200_tokenization_submission/v1",
        "contract_payload_sha256": contract["contract_payload_sha256"],
        "jobs": jobs,
        "seal_job": seal_job,
    }
    receipt["receipt_payload_sha256"] = canonical_json_sha256(receipt)
    _write_new(resolved["paths"]["output_root"] / "control" / "submission.json", receipt)
    return receipt


def seal(config_path: Path) -> dict[str, Any]:
    resolved = _validated(config_path)
    paths, root = resolved["paths"], resolved["paths"]["output_root"]
    entries: dict[str, Any] = {}
    for tokenizer_id in resolved["tokenizers"]:
        output = root / "tokenized" / tokenizer_id
        report_path = output / "tokenization_report.json"
        report = _load(report_path)
        if report.get("pass") is not True or report.get("language_count") != 200:
            raise Stage2NativeTokenizationError(f"incomplete tokenization report: {report_path}")
        manifest_path = output / "megatron_data_manifest.json"
        validation_path = output / "validation_megatron_data_manifest.json"
        entries[tokenizer_id] = {
            "output_dir": str(output),
            "report_path": str(report_path),
            "report_file_sha256": sha256_file(report_path),
            "report_payload_sha256": report.get("report_payload_sha256"),
            "training_manifest_path": str(manifest_path),
            "training_manifest_file_sha256": sha256_file(manifest_path),
            "validation_manifest_path": str(validation_path),
            "validation_manifest_file_sha256": sha256_file(validation_path),
            "exact_counts": report.get("exact_counts"),
        }
    manifest = {
        "schema": "stage2_native_k200_tokenization_manifest/v1",
        "config_path": str(config_path.resolve()),
        "config_file_sha256": sha256_file(config_path.resolve()),
        "corpus_manifest_file_sha256": sha256_file(paths["corpus_manifest"]),
        "sampling_plan_file_sha256": sha256_file(paths["sampling_plan"]),
        "selection_tokenizer_model_sha256": sha256_file(paths["selection_tokenizer_model"]),
        "output_tokenizer_manifest_file_sha256": sha256_file(paths["output_tokenizer_manifest"]),
        "tokenizers": entries,
    }
    manifest["manifest_payload_sha256"] = canonical_json_sha256(manifest)
    _write_new(root / "stage2_native_k200_tokenization_manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "prepare", "submit", "seal"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--allow-pending-tokenizers", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "check":
        result = _validated(args.config, allow_pending_tokenizers=args.allow_pending_tokenizers)
        payload = {"pass": True, "tokenizers": result["tokenizers"]}
    elif args.command == "prepare":
        payload = prepare(args.config)
    elif args.command == "submit":
        payload = submit(args.config)
    else:
        payload = seal(args.config)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
