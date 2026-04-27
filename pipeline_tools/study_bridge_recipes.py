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

"""Study-local Megatron Bridge pretraining recipes.

These recipes intentionally avoid AutoBridge and checkpoint conversion imports.
They are for from-scratch architecture smoke tests driven by the orchestration
repo while keeping the reusable Bridge fork import-light.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
from megatron.bridge.training.config import ConfigContainer


def qwen3_600m_pretrain_config() -> ConfigContainer:
    """Return a from-scratch Qwen3-0.6B dense pretraining config.

    The model shape mirrors the public Qwen3-0.6B config while avoiding
    Hugging Face weight loading. Runtime choices such as batch size, sequence
    length, precision, and checkpoint paths are still supplied by the pipeline
    profile and CLI overrides.
    """
    cfg = vanilla_gpt_pretrain_config()
    cfg.model = GPTModelProvider(
        num_layers=28,
        hidden_size=1024,
        ffn_hidden_size=3072,
        num_attention_heads=16,
        num_query_groups=8,
        kv_channels=128,
        vocab_size=151936,
        seq_length=40960,
        position_embedding_type="rope",
        rotary_base=1000000,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        share_embeddings_and_output_weights=True,
        should_pad_vocab=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        init_method_std=0.02,
        transformer_impl="local",
        cuda_graph_impl="none",
        cross_entropy_loss_fusion=False,
    )
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = "Qwen/Qwen3-0.6B"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.dataset.seq_length = 40960
    cfg.mixed_precision = None
    cfg.optimizer.bf16 = False
    cfg.optimizer.use_distributed_optimizer = False
    cfg.ddp.use_distributed_optimizer = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    cfg.model.params_dtype = torch.float32
    cfg.optimizer.params_dtype = torch.float32
    return cfg
