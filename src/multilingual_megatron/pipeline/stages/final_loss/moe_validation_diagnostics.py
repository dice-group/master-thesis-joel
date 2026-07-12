"""Process-local MoE routing diagnostics for load-once validation.

The A/B-v2 jobs use one GPU (TP=PP=EP=DP=1), so a process-local router hook
is sufficient and avoids modifying vendored Megatron-LM.  The hook observes the
same logits and final routing map used by the validation forward pass.  It is
installed only by the explicit per-language evaluator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch


DIAGNOSTIC_SCHEMA = "multilingual_moe_routing_diagnostics/v1"


@dataclass(slots=True)
class _LayerRecord:
    expert_counts: torch.Tensor
    expected_assignments: torch.Tensor
    kept_assignments: torch.Tensor
    forwarded_tokens: torch.Tensor
    z_loss_sum: torch.Tensor
    aux_loss_weighted_sum: torch.Tensor
    diagnostic_weight: torch.Tensor
    topk: int
    capacity_factor: float | None
    pad_to_capacity: bool
    aux_loss_coefficient: float
    z_loss_coefficient: float


_RECORDS: dict[int, _LayerRecord] = {}
_ERRORS: list[str] = []
_INSTALLED = False


def _scores(logits: torch.Tensor, score_function: str) -> torch.Tensor:
    values = logits.float()
    if score_function == "softmax":
        return torch.softmax(values, dim=-1)
    if score_function == "sigmoid":
        values = torch.sigmoid(values)
        return values / (values.sum(dim=-1, keepdim=True) + 1.0e-20)
    if score_function == "sqrtsoftplus":
        values = torch.nn.functional.softplus(values).sqrt()
        return values / (values.sum(dim=-1, keepdim=True) + 1.0e-20)
    raise ValueError(f"unsupported MoE router score function for diagnostics: {score_function}")


def _record_router_call(router: Any, logits: torch.Tensor, routing_map: torch.Tensor, padding_mask: Any) -> None:
    layer_number = getattr(router, "layer_number", None)
    if layer_number is None:
        return
    layer_index = max(0, int(layer_number) - 1)
    num_experts = int(getattr(router.config, "num_moe_experts", 0) or 0)
    topk = int(getattr(router, "topk", 0) or 0)
    if num_experts <= 0 or topk <= 0:
        return

    flat_logits = logits.reshape(-1, num_experts)
    final_map = routing_map.reshape(-1, num_experts).bool()
    if flat_logits.shape != final_map.shape:
        raise ValueError("router logits/routing-map shapes differ")
    if padding_mask is None:
        valid = torch.ones(flat_logits.shape[0], device=flat_logits.device, dtype=torch.bool)
    else:
        # Megatron's TopKRouter treats True as padding and uses ~padding_mask.
        valid = ~padding_mask.reshape(-1).bool()
    valid_logits = flat_logits[valid]
    valid_map = final_map[valid]
    forwarded_tokens = valid.sum(dtype=torch.float64)
    expert_counts = valid_map.sum(dim=0, dtype=torch.float64)
    kept = expert_counts.sum()
    expected = forwarded_tokens * topk

    if valid_logits.numel():
        z_loss_sum = torch.logsumexp(valid_logits.float(), dim=-1).square().sum(dtype=torch.float64)
        score_means = _scores(
            valid_logits,
            str(getattr(router, "score_function", "softmax")),
        ).mean(dim=0, dtype=torch.float64)
        load_fraction = expert_counts / torch.clamp(expected, min=1.0)
        aux_loss = num_experts * torch.sum(score_means * load_fraction)
        aux_weighted = aux_loss * forwarded_tokens
    else:
        z_loss_sum = torch.zeros((), device=flat_logits.device, dtype=torch.float64)
        aux_weighted = torch.zeros((), device=flat_logits.device, dtype=torch.float64)

    if layer_index not in _RECORDS:
        _RECORDS[layer_index] = _LayerRecord(
            expert_counts=torch.zeros(num_experts, device=flat_logits.device, dtype=torch.float64),
            expected_assignments=torch.zeros((), device=flat_logits.device, dtype=torch.float64),
            kept_assignments=torch.zeros((), device=flat_logits.device, dtype=torch.float64),
            forwarded_tokens=torch.zeros((), device=flat_logits.device, dtype=torch.float64),
            z_loss_sum=torch.zeros((), device=flat_logits.device, dtype=torch.float64),
            aux_loss_weighted_sum=torch.zeros((), device=flat_logits.device, dtype=torch.float64),
            diagnostic_weight=torch.zeros((), device=flat_logits.device, dtype=torch.float64),
            topk=topk,
            capacity_factor=getattr(router.config, "moe_expert_capacity_factor", None),
            pad_to_capacity=bool(getattr(router.config, "moe_pad_expert_input_to_capacity", False)),
            aux_loss_coefficient=float(getattr(router.config, "moe_aux_loss_coeff", 0.0) or 0.0),
            z_loss_coefficient=float(getattr(router.config, "moe_z_loss_coeff", 0.0) or 0.0),
        )
    record = _RECORDS[layer_index]
    if record.topk != topk or record.expert_counts.numel() != num_experts:
        raise ValueError("MoE router shape changed within one validation language")
    record.expert_counts.add_(expert_counts)
    record.expected_assignments.add_(expected)
    record.kept_assignments.add_(kept)
    record.forwarded_tokens.add_(forwarded_tokens)
    record.z_loss_sum.add_(z_loss_sum)
    record.aux_loss_weighted_sum.add_(aux_weighted)
    record.diagnostic_weight.add_(forwarded_tokens)


def install_moe_validation_diagnostics() -> bool:
    """Install one process-local wrapper around ``TopKRouter.routing``."""

    global _INSTALLED
    if _INSTALLED:
        return True
    from megatron.core.transformer.moe import router as router_module

    original = router_module.TopKRouter.routing
    if getattr(original, "_ab_v2_validation_diagnostics", False):
        _INSTALLED = True
        return True

    def wrapped(self: Any, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        try:
            logits = args[0] if args else kwargs.get("logits")
            padding_mask = kwargs.get("padding_mask")
            if padding_mask is None and len(args) > 1:
                padding_mask = args[1]
            if logits is not None and isinstance(result, tuple) and len(result) == 2:
                _record_router_call(self, logits, result[1], padding_mask)
        except Exception as exc:
            # Keep the forward pass alive, but make the later fail-closed
            # collector surface that evidence is unavailable.
            setattr(self, "_ab_v2_diagnostics_error", repr(exc))
            _ERRORS.append(repr(exc))
        return result

    wrapped._ab_v2_validation_diagnostics = True
    router_module.TopKRouter.routing = wrapped
    _INSTALLED = True
    return True


def reset_moe_validation_diagnostics() -> None:
    _RECORDS.clear()
    _ERRORS.clear()


def _imbalance(counts: torch.Tensor) -> dict[str, float]:
    values = counts.detach().double().cpu()
    mean = float(values.mean().item()) if values.numel() else 0.0
    if mean <= 0:
        return {
            "coefficient_of_variation": math.nan,
            "max_to_mean": math.nan,
            "min_to_mean": math.nan,
            "normalized_entropy": math.nan,
        }
    probabilities = values / values.sum()
    positive = probabilities[probabilities > 0]
    entropy = float((-(positive * positive.log()).sum() / math.log(values.numel())).item())
    return {
        "coefficient_of_variation": float((values.std(unbiased=False) / mean).item()),
        "max_to_mean": float(values.max().item() / mean),
        "min_to_mean": float(values.min().item() / mean),
        "normalized_entropy": entropy,
    }


def collect_moe_validation_diagnostics(
    *,
    expected_num_layers: int | None = None,
    expected_num_experts: int | None = None,
) -> dict[str, Any]:
    """Return and clear structured diagnostics for one language."""

    world_size = (
        torch.distributed.get_world_size()
        if torch.distributed.is_available() and torch.distributed.is_initialized()
        else 1
    )
    if world_size != 1:
        reset_moe_validation_diagnostics()
        return {
            "schema": DIAGNOSTIC_SCHEMA,
            "applicable": True,
            "evidence_available": False,
            "reason": "A/B-v2 routing diagnostics currently require the declared one-GPU topology",
            "world_size": world_size,
        }
    if not _RECORDS:
        return {
            "schema": DIAGNOSTIC_SCHEMA,
            "applicable": True,
            "evidence_available": False,
            "reason": "no TopKRouter forward calls were observed",
            "world_size": world_size,
            "hook_errors": list(_ERRORS),
        }

    layers: list[dict[str, Any]] = []
    aggregate_counts: torch.Tensor | None = None
    total_expected = 0.0
    total_kept = 0.0
    evidence_available = True
    evidence_errors: list[str] = list(_ERRORS)
    if _ERRORS:
        evidence_available = False
    if expected_num_layers is not None and len(_RECORDS) != expected_num_layers:
        evidence_available = False
        evidence_errors.append(
            f"observed_layers:{len(_RECORDS)}!=expected:{expected_num_layers}"
        )
    for layer_index, record in sorted(_RECORDS.items()):
        counts = record.expert_counts.detach().double().cpu()
        if expected_num_experts is not None and counts.numel() != expected_num_experts:
            evidence_available = False
            evidence_errors.append(
                f"layer_{layer_index}:observed_experts:{counts.numel()}!=expected:{expected_num_experts}"
            )
        expected = float(record.expected_assignments.item())
        kept = float(record.kept_assignments.item())
        dropped = expected - kept
        weight = float(record.diagnostic_weight.item())
        if record.pad_to_capacity:
            evidence_available = False
            evidence_errors.append(f"layer_{layer_index}:pad_to_capacity_is_not_supported")
        if dropped < -1.0e-6:
            evidence_available = False
            evidence_errors.append(f"layer_{layer_index}:kept_exceeds_expected")
        dropped = max(0.0, dropped)
        total_expected += expected
        total_kept += kept
        aggregate_counts = counts.clone() if aggregate_counts is None else aggregate_counts + counts
        layers.append(
            {
                "layer_index": layer_index,
                "topk": record.topk,
                "capacity_factor": record.capacity_factor,
                "pad_to_capacity": record.pad_to_capacity,
                "forwarded_tokens": int(round(float(record.forwarded_tokens.item()))),
                "expected_assignments": int(round(expected)),
                "kept_assignments": int(round(kept)),
                "dropped_assignments": int(round(dropped)),
                "dropped_assignment_rate": dropped / expected if expected else None,
                "expert_token_counts": [int(round(item)) for item in counts.tolist()],
                "imbalance": _imbalance(counts),
                "router_z_loss_unweighted": (
                    float(record.z_loss_sum.item()) / weight if weight else None
                ),
                "router_z_loss_weighted": (
                    float(record.z_loss_sum.item()) / weight * record.z_loss_coefficient
                    if weight
                    else None
                ),
                "router_z_loss_coefficient": record.z_loss_coefficient,
                "switch_aux_loss_unweighted": (
                    float(record.aux_loss_weighted_sum.item()) / weight if weight else None
                ),
                "switch_aux_loss_weighted": (
                    float(record.aux_loss_weighted_sum.item()) / weight
                    * record.aux_loss_coefficient
                    if weight
                    else None
                ),
                "switch_aux_loss_coefficient": record.aux_loss_coefficient,
            }
        )

    assert aggregate_counts is not None
    total_dropped = max(0.0, total_expected - total_kept)
    payload = {
        "schema": DIAGNOSTIC_SCHEMA,
        "applicable": True,
        "evidence_available": evidence_available,
        "evidence_errors": evidence_errors,
        "world_size": world_size,
        "evidence_source": "same-forward TopKRouter final routing map",
        "drop_definition": "expected valid token-topk assignments minus final kept assignments",
        "aux_z_note": (
            "Unweighted diagnostic values recomputed from the same evaluation logits; "
            "Megatron intentionally disables training auxiliary losses under eval/no_grad."
        ),
        "totals": {
            "expected_assignments": int(round(total_expected)),
            "kept_assignments": int(round(total_kept)),
            "dropped_assignments": int(round(total_dropped)),
            "dropped_assignment_rate": total_dropped / total_expected if total_expected else None,
            "expert_token_counts": [int(round(item)) for item in aggregate_counts.tolist()],
            "imbalance": _imbalance(aggregate_counts),
        },
        "layers": layers,
    }
    reset_moe_validation_diagnostics()
    return payload


__all__ = [
    "DIAGNOSTIC_SCHEMA",
    "collect_moe_validation_diagnostics",
    "install_moe_validation_diagnostics",
    "reset_moe_validation_diagnostics",
]
