"""Prepare an unfused plain-RoPE check from the preserved DeepSeek runtime."""

import argparse
import copy
import json
from pathlib import Path
import shutil

from multilingual_megatron.contracts.hashing import sha256_file


def adapt_profile(base: dict, amendments: dict) -> dict:
    """Keep the optimized implementation, changing the declared recipe settings."""
    if base.get("architecture") != "deepseek":
        raise ValueError("expected the preserved DeepSeek runtime")
    result = copy.deepcopy(base)
    overrides = amendments["recipe_overrides"]
    result["command"] = [arg for arg in result["command"] if arg.split("=", 1)[0] not in overrides]
    result["command"].extend(f"{key}={value}" for key, value in overrides.items())
    for key, value in amendments["environment"].items():
        if value is None:
            result["environment"].pop(key, None)
        else:
            result["environment"][key] = value
    effective = dict(arg.split("=", 1) for arg in result["command"] if "=" in arg)
    required = {
        "model.rope_type": "rope", "model.apply_rope_fusion": "false",
        "model.rotary_scaling_factor": "1", "model.rotary_base": "10000",
        "mixed_precision.grad_reduce_in_fp32": "true", "ddp.grad_reduce_in_fp32": "true",
    }
    if any(effective.get(key) != value for key, value in required.items()):
        raise ValueError("plain-RoPE preflight requires unfused RoPE and explicit FP32 reductions")
    if result["environment"].get("PROOF_REQUIRE_MLA_ROPE_FUSION") != "0":
        raise ValueError("unfused preflight must not require the historical YaRN kernel")
    if effective.get("tokenizer.tokenizer_type") != "HuggingFaceTokenizer":
        raise ValueError("preflight must use the locally trained tokenizer")
    result["measured_scope"] = "unmeasured plain-RoPE preflight; mock training input; not calibration or production"
    result["preparation"] = {
        "gpu_validated": False,
        "notes": "The retained MLA down-projection and loss kernels still require native-data parity and recovery checks.",
    }
    return result


def prepare(config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if config.get("schema") != "stage2_deepseek_native_preflight/v1":
        raise ValueError("unsupported DeepSeek preflight specification")
    repo = config_path.resolve().parents[3]
    source_repo = (repo / config["source_repo"]).resolve()
    base_path = (repo / config["base_profile"]).resolve()
    if sha256_file(base_path) != config["base_profile_sha256"]:
        raise ValueError("preserved runtime profile changed")
    base = json.loads(base_path.read_text())
    for relative, expected in base["source_sha256"].items():
        if sha256_file(source_repo / relative) != expected:
            raise ValueError(f"preserved runtime source changed: {relative}")
    profile = adapt_profile(base, config)
    profile["command"] = [arg.replace("${STUDY_REPO}", str(repo)) for arg in profile["command"]]
    output.mkdir(parents=True, exist_ok=False)
    path = output / "profile.json"
    path.write_text(json.dumps(profile, indent=2) + "\n")
    shutil.copyfile(base_path.parent / "sidecar-lock.json", output / "sidecar-lock.json")
    result = {
        "status": "prepared_gpu_validation_pending", "jobs_submitted": 0,
        "source_repo": str(source_repo), "base_profile": str(base_path),
        "base_profile_sha256": config["base_profile_sha256"],
        "amendments_sha256": sha256_file(config_path), "profile_sha256": sha256_file(path),
        "replay_script": str(source_repo / "scripts/replay_best_throughput.py"),
        "profile": str(path.resolve()),
    }
    (output / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.config, args.output), indent=2))


if __name__ == "__main__":
    main()
