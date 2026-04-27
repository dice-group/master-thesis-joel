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

"""Pretrain-only Bridge recipe runner with study-local recipe support."""

from __future__ import annotations

import argparse
import inspect
from collections.abc import Callable

import megatron.bridge.recipes as bridge_recipes

from megatron.bridge.training.config import ConfigContainer, GPTDatasetConfig, MockGPTDatasetConfig
from megatron.bridge.training.gpt_step import forward_step as gpt_forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.utils.omegaconf_utils import process_config_with_overrides
from pipeline_tools import study_bridge_recipes


DATASET_TYPES = ["llm-pretrain", "llm-pretrain-mock"]
STEP_FUNCTIONS: dict[str, Callable] = {"gpt_step": gpt_forward_step}


def _resolve_seq_length(config: ConfigContainer, seq_length: int | None) -> int:
    if seq_length is not None:
        return seq_length
    if hasattr(config, "model") and config.model is not None and hasattr(config.model, "seq_length"):
        return int(config.model.seq_length)
    return 4096


def _apply_dataset_override(
    config: ConfigContainer,
    dataset_type: str,
    seq_length: int | None,
) -> ConfigContainer:
    resolved_seq_length = _resolve_seq_length(config, seq_length)
    common_kwargs = {
        "seq_length": resolved_seq_length,
        "random_seed": 1234,
        "reset_attention_mask": False,
        "reset_position_ids": False,
        "eod_mask_loss": False,
        "num_dataset_builder_threads": 1,
        "split": "9999,8,2",
        "data_sharding": True,
        "dataloader_type": "single",
        "skip_getting_attention_mask_from_dataset": True,
    }
    if dataset_type == "llm-pretrain":
        config.dataset = GPTDatasetConfig(blend=None, blend_per_split=None, **common_kwargs)
    elif dataset_type == "llm-pretrain-mock":
        config.dataset = MockGPTDatasetConfig(**common_kwargs)
    else:
        raise ValueError(f"Unsupported dataset type for this runner: {dataset_type}")

    if seq_length is not None and hasattr(config, "model") and config.model is not None:
        config.model.seq_length = seq_length
    return config


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--dataset", choices=DATASET_TYPES, default="llm-pretrain")
    parser.add_argument("--step_func", choices=sorted(STEP_FUNCTIONS), default="gpt_step")
    parser.add_argument("--seq_length", type=int, default=None)
    parser.add_argument("--hf_path", default=None)
    parser.add_argument("--peft_scheme", default=None)
    parser.add_argument("--packed_sequence", action="store_true", default=False)
    args, cli_overrides = parser.parse_known_args()
    return args, cli_overrides


def _recipe_builder(recipe_name: str) -> Callable:
    for module in (study_bridge_recipes, bridge_recipes):
        if hasattr(module, recipe_name):
            return getattr(module, recipe_name)
    raise AttributeError(
        f"Recipe '{recipe_name}' not found in study_bridge_recipes or megatron.bridge.recipes."
    )


def _load_recipe(
    recipe_name: str,
    peft_scheme: str | None,
    packed_sequence: bool,
    seq_length: int | None,
    hf_path: str | None,
) -> ConfigContainer:
    config_builder = _recipe_builder(recipe_name)
    try:
        sig = inspect.signature(config_builder)
        params = sig.parameters
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs = {}
        if "peft" in params or has_var_keyword:
            kwargs["peft"] = peft_scheme
        if packed_sequence and ("packed_sequence" in params or has_var_keyword):
            kwargs["packed_sequence"] = packed_sequence
        if seq_length is not None and ("seq_length" in params or has_var_keyword):
            kwargs["seq_length"] = seq_length
        if hf_path is not None and ("hf_path" in params or has_var_keyword):
            kwargs["hf_path"] = hf_path
        return config_builder(**kwargs)
    except TypeError:
        return config_builder()


def main() -> None:
    args, cli_overrides = _parse_args()
    config = _load_recipe(
        args.recipe,
        peft_scheme=args.peft_scheme,
        packed_sequence=args.packed_sequence,
        seq_length=args.seq_length,
        hf_path=args.hf_path,
    )
    config = _apply_dataset_override(config, args.dataset, args.seq_length)
    config = process_config_with_overrides(config, cli_overrides=cli_overrides or None)
    has_model = hasattr(config, "model") and config.model is not None
    has_dataset = hasattr(config, "dataset") and config.dataset is not None
    if has_model and has_dataset:
        if hasattr(config.dataset, "seq_length") and config.model.seq_length != config.dataset.seq_length:
            config.model.seq_length = config.dataset.seq_length
    pretrain(config=config, forward_step_func=STEP_FUNCTIONS[args.step_func])


if __name__ == "__main__":
    main()
