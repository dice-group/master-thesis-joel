"""Expert linears as one stacked weight and one ``torch._grouped_mm`` call.

TE's ``GroupedLinear`` keeps one weight tensor per expert and loops over
experts in Python in forward, backward and bookkeeping. With 128-512 small
experts per layer that host work dominates the step (a latent R1 step was
GPU-busy 22% of the time). :class:`TorchGroupedLinear` replaces only the two
expert linears inside Megatron's ``TEGroupedMLP``; routing, dispatch,
activation and prob weighting stay Megatron's.

The weight is ``[local_experts, out, in]`` (TE's per-expert layout, stacked).
Muon must see it as a stack of matrices: :func:`install_optimizer_support`
routes tagged 3-D weights to Muon and keeps them out of muP's Adam-style LR
scaling; the batched Newton-Schulz step (``PROOF_MUON_BATCHED_NS=1``)
orthogonalises each expert matrix. Checkpoints hold one ShardedTensor per
layer with the expert axis sharded over EP, so they are not interchangeable
with TE-layout checkpoints.

Limits: expert TP 1, no bias, BF16 (``torch._grouped_mm`` on sm90).
"""

from __future__ import annotations

import dataclasses
import itertools
from functools import partial

import torch
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker, get_expert_parallel_rng_tracker_name
from megatron.core.transformer.module import MegatronModule

STACKED_ATTR = "muon_stacked_matrices"


class TorchGroupedLinear(MegatronModule):
    """Drop-in for ``TEColumnParallelGroupedLinear`` / ``TERowParallelGroupedLinear`` at expert TP 1."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config,
        init_method,
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool = False,
        tp_comm_buffer_name: str | None = None,
        pg_collection=None,
        name: str | None = None,
    ):
        super().__init__(config=config)
        if not is_expert or bias:
            raise ValueError("TorchGroupedLinear supports bias-free expert linears only")
        if pg_collection.expt_tp.size() != 1:
            raise ValueError("TorchGroupedLinear requires expert tensor parallel size 1")
        if config.fp8 or config.fp4:
            raise ValueError("TorchGroupedLinear is BF16 only")
        self.num_gemms = num_gemms
        self.ep_group = pg_collection.ep
        self.expt_dp_group = pg_collection.expt_dp
        self.weight = torch.nn.Parameter(
            torch.empty(num_gemms, output_size, input_size, dtype=config.params_dtype, device=torch.cuda.current_device())
        )
        if config.perform_initialization:
            with get_cuda_rng_tracker().fork(get_expert_parallel_rng_tracker_name()):
                for i in range(num_gemms):
                    init_method(self.weight.data[i])
        # Expert grads reduce over the expert-DP group when experts are sharded over EP.
        self.weight.allreduce = config.expert_model_parallel_size == 1
        setattr(self.weight, STACKED_ATTR, True)

    def forward(self, x: torch.Tensor, m_splits: list[int]):
        offs = torch.tensor(list(itertools.accumulate(m_splits)), dtype=torch.int32, device=x.device)
        return torch._grouped_mm(x, self.weight.transpose(1, 2), offs=offs), None

    def backward_dw(self) -> None:
        """Weight grads are computed in backward (no delayed wgrad)."""

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None):
        axis = len(sharded_offsets)
        key = f"{prefix}weight"
        tensor = ShardedTensor.from_rank_offsets(
            key,
            self.weight,
            *sharded_offsets,
            (axis, self.ep_group.rank(), self.ep_group.size()),
            replica_id=(0, 0, self.expt_dp_group.rank()),
            prepend_axis_num=axis,
        )
        return {key: tensor}


def with_torch_grouped_experts(layer_spec_fn):
    """Wrap a Bridge layer-spec function so MoE experts use :class:`TorchGroupedLinear`."""

    def _spec(config, *args, **kwargs):
        install_optimizer_support()
        spec = layer_spec_fn(config, *args, **kwargs)
        mlp = spec.submodules.mlp
        experts = mlp.keywords["submodules"].experts
        grouped = dataclasses.replace(experts.keywords["submodules"], linear_fc1=TorchGroupedLinear, linear_fc2=TorchGroupedLinear)
        experts = partial(experts.func, *experts.args, **{**experts.keywords, "submodules": grouped})
        moe = dataclasses.replace(mlp.keywords["submodules"], experts=experts)
        spec.submodules.mlp = partial(mlp.func, *mlp.args, **{**mlp.keywords, "submodules": moe})
        return spec

    return _spec


def _is_stacked(param) -> bool:
    return getattr(param, STACKED_ATTR, False)


def install_optimizer_support() -> None:
    """Treat tagged 3-D expert weights as Muon matrices (idempotent)."""
    from megatron.core import optimizer as mcore_optimizer
    from megatron.core.optimizer import emerging_optimizers as eopt
    from megatron.core.optimizer import layer_wise_optimizer as lwo
    from megatron.core.optimizer.optimizer_config import ParamKey, ParamPredicate

    if getattr(lwo.is_managed_by_layer_wise_optimizer, "_study_stacked", False):
        return
    if not getattr(eopt.TensorParallelMuon.step, "_study_batched_ns", False):
        raise RuntimeError("TorchGroupedLinear needs the batched Newton-Schulz Muon step (PROOF_MUON_BATCHED_NS=1)")

    def nonlinear_or_embedding(param) -> bool:
        if getattr(param, "is_embedding_or_output_parameter", False):
            return True
        return len(param.shape) != 2 and not (_is_stacked(param) and len(param.shape) == 3)

    for name in ("muon", "adaptive_muon"):
        entry = eopt._EMERGING_OPTIMIZERS.get(name)
        if entry is not None:
            entry.default_param_overrides = {ParamKey(predicate=ParamPredicate(name="nonlinear_or_embedding", fn=nonlinear_or_embedding)): {"optimizer": "adam"}}

    original = lwo.is_managed_by_layer_wise_optimizer

    def is_managed(param) -> bool:
        if _is_stacked(param) and param.dim() == 3 and not getattr(param, "is_embedding_or_output_parameter", False):
            return True
        return original(param)

    is_managed._study_stacked = True  # type: ignore[attr-defined]
    lwo.is_managed_by_layer_wise_optimizer = is_managed
    mcore_optimizer.is_managed_by_layer_wise_optimizer = is_managed
