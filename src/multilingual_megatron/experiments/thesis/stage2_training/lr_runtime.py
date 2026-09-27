"""GPU-side checks for the bounded Stage 2 native LR campaign."""

from datetime import timedelta
from copy import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

from .lr_calibration import read
from .lr_calibration import write


def backend_check(bundle):
    import torch
    import torch.distributed as dist
    local_rank = int(os.environ["LOCAL_RANK"])
    ipc = _dataloader_ipc_check()
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        if dist.get_world_size() != 4 or "H100" not in torch.cuda.get_device_name(local_rank):
            raise RuntimeError("Expected four H100 GPUs")
        value = torch.full((1024 * 1024,), dist.get_rank() + 1.0, device="cuda")
        dist.all_reduce(value)
        torch.testing.assert_close(value, torch.full_like(value, 10.0), rtol=0, atol=0)
        result = {"status": "passed", "rank": dist.get_rank(), "device": torch.cuda.get_device_name(local_rank),
                  "world_size": dist.get_world_size(), "nccl_allreduce": "passed", "dataloader_ipc": ipc}
        if bundle["family_name"] == "deepseek":
            result["loss_kernel"] = _deepseek_loss_parity()
        write(Path(os.environ["STAGE2_LR_OUTPUT"]) / f"backend.rank{dist.get_rank()}.json", result)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _dataloader_ipc_check():
    """Exercise real tensor transport before allocating a training model."""
    import tempfile
    import torch
    loader = torch.utils.data.DataLoader(torch.arange(8), batch_size=4, num_workers=2, timeout=15)
    observed = torch.cat(list(loader))
    torch.testing.assert_close(observed, torch.arange(8), rtol=0, atol=0)
    return {"status": "passed", "workers": 2, "tmpdir": tempfile.gettempdir(), "tensor_items": 8}


def _deepseek_loss_parity():
    """Test the exact production loss shape, including zero-weight/padded targets."""
    import torch
    import torch.nn.functional as functional
    from multilingual_megatron.pipeline.backends.megatron_bridge.deepseek_triton_loss_only_cross_entropy import build_exact_tp1_bf16_loss_only_runner
    torch.manual_seed(1234)
    logits = torch.randn((4096, 2, 129280), dtype=torch.bfloat16, device="cuda")
    targets = torch.randint(3, 128815, (4096, 2), device="cuda")
    targets[::31] = -100
    targets[::47] = 1
    weights = (targets > 2).float() / 8192
    runner = build_exact_tp1_bf16_loss_only_runner()
    actual_loss = runner.forward(logits, targets)
    expected_loss = torch.empty_like(actual_loss)
    expected_grad = torch.empty_like(logits)
    # Chunk the FP32 reference to avoid a second full-vocabulary FP32 allocation.
    flat = logits.view(-1, logits.shape[-1])
    for start in range(0, 8192, 32):
        stop = start + 32
        reference = flat[start:stop].float().detach().requires_grad_(True)
        losses = functional.cross_entropy(reference, targets.flatten()[start:stop], reduction="none", ignore_index=-100)
        expected_loss.flatten()[start:stop] = losses.detach()
        (losses * weights.flatten()[start:stop]).sum().backward()
        expected_grad.view_as(flat)[start:stop] = reference.grad.to(torch.bfloat16)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=5e-3, atol=1e-4)
    actual_grad = runner.backward_inplace(logits, targets, weights)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=5e-3, atol=1e-6)
    if actual_grad[weights == 0].count_nonzero().item():
        raise RuntimeError("Masked targets contributed a gradient")
    return {"status": "passed", "shape": [4096, 2, 129280], "reference": "FP32 PyTorch cross entropy",
            "loss_rtol": 0.005, "gradient_rtol": 0.005, "zero_gradient_on_masked_targets": True}


def _bias_identity(model):
    import torch
    digest = hashlib.sha256()
    count = 0
    nonzero = 0
    for chunk in model:
        for name, buffer in chunk.named_buffers():
            if "expert_bias" in name:
                value = buffer.detach().cpu().contiguous()
                while name.startswith("module."):
                    name = name.removeprefix("module.")
                digest.update(name.encode())
                digest.update(value.view(torch.uint8).numpy().tobytes())
                count += 1
                nonzero += value.count_nonzero().item()
    return {"sha256": digest.hexdigest(), "buffers": count, "nonzero_entries": nonzero}


def _moment_dtypes(optimizer):
    """Inspect actual Adam states through Bridge/MCore optimizer wrappers."""
    import torch
    observed = {"exp_avg": set(), "exp_avg_sq": set()}
    visited = set()

    def inspect(current):
        if current is None or id(current) in visited:
            return
        visited.add(id(current))
        # ChainedOptimizer.optimizer intentionally asserts when dense and expert
        # parameters have separate optimizers. Traverse the chain before touching
        # its single-optimizer compatibility properties (including state).
        children = getattr(current, "chained_optimizers", None)
        if children is not None:
            for child in children:
                inspect(child)
            return
        state = getattr(current, "state", None)
        if isinstance(state, dict):
            for values in state.values():
                if isinstance(values, dict):
                    for key in observed:
                        value = values.get(key)
                        if isinstance(value, torch.Tensor):
                            observed[key].add(str(value.dtype))
        inspect(getattr(current, "optimizer", None))

    inspect(optimizer)
    return {key: sorted(values) for key, values in observed.items()}


def _qwen_guard_config(config):
    """Adapt the preserved patch's precision label without changing training."""
    import torch
    precision = config.mixed_precision
    if precision == "bf16_mixed":
        return config
    expected = {"bf16": True, "fp16": False, "fp32": False,
                "params_dtype": torch.bfloat16, "pipeline_dtype": torch.bfloat16,
                "autocast_enabled": False, "grad_reduce_in_fp32": True,
                "fp8": None, "fp4": None}
    mismatches = {key: getattr(precision, key, "missing") for key, value in expected.items()
                  if getattr(precision, key, "missing") != value}
    if mismatches:
        raise ValueError(f"Qwen precision differs from BF16 with FP32 reductions: {mismatches}")
    guard = copy(config)
    guard.mixed_precision = "bf16_mixed"
    return guard


def _verify_production_bias(bias, bundle, segment, rank):
    if bundle["family_name"] != "deepseek" or not segment["parent"]:
        return
    prior = read(Path(bundle["root"]) / segment["parent"] / f"state.rank{rank}.json")
    if prior["final_step"] != segment["start"] or bias != prior["expert_bias"] or bias["buffers"] != 25:
        raise RuntimeError("DeepSeek expert bias did not survive production recovery exactly")


def _verify_production_schedule(context, bundle, segment, *, training_scheduler=None):
    """Check the shared sample horizon and endpoint-specific WSD schedule."""
    cfg = context.state.cfg
    # Bridge includes the live scheduler in training events but omits it from
    # on_checkpoint_save. Reuse the exact object captured at on_train_start.
    scheduler = context.scheduler if context.scheduler is not None else training_scheduler
    if scheduler is None:
        raise RuntimeError("Production scheduler is unavailable for validation")
    production = bundle["production"]
    expected = {"max_lr": production["selected_peak_lr"],
                "min_lr": production["selected_peak_lr"] * 0.0075,
                "lr_warmup_steps": 496 * 64,
                "lr_decay_steps": segment["endpoint"] * 64,
                "wsd_decay_steps": segment["endpoint"] // 5 * 64,
                "lr_decay_style": "WSD", "lr_wsd_decay_style": "minus_sqrt"}
    for key, value in expected.items():
        if getattr(scheduler, key, None) != value:
            raise RuntimeError(f"Production scheduler mismatch: {key}")
    if (cfg.train.train_iters != production["plan"]["total_steps"]
            or cfg.train.train_samples is not None
            or (cfg.train.global_batch_size, cfg.train.micro_batch_size) != (64, 2)
            or cfg.dataset.path_to_cache != str(Path(bundle["root"]) / "training_index_cache")):
        raise RuntimeError("Production data horizon, cache or batch configuration changed")
    step = int(context.state.train_state.step)
    if (int(context.state.train_state.consumed_train_samples) != step * 64
            or scheduler.num_steps != step * 64):
        raise RuntimeError("Production optimizer/sampler cursor mismatch")


def install(config, pretrain):
    """Install preserved optimizations and attach concrete runtime checks."""
    bundle = read(os.environ["STAGE2_LR_BUNDLE"])
    family = bundle["family_name"]
    from multilingual_megatron.pipeline.backends.megatron_bridge import runtime_patches
    if family == "qwen":
        from multilingual_megatron.pipeline.backends.megatron_bridge.qwen_fused_indices_multihot_patch import install_qwen_fused_indices_multihot_patch
        guard_config = _qwen_guard_config(config)
        runtime_patches.install_qwen_global_aux_loss_batch_patch(guard_config)
        runtime_patches.install_te_grouped_linear_cpu_split_cache_patch(config.model)
        install_qwen_fused_indices_multihot_patch(guard_config)
    else:
        from multilingual_megatron.pipeline.backends.megatron_bridge.deepseek_chunked_te_cross_entropy_runtime_patch import install_deepseek_chunked_te_cross_entropy_patch
        install_deepseek_chunked_te_cross_entropy_patch()
    for key, expected in bundle["family"]["model_contract"].items():
        actual = getattr(config.model, key, None)
        if actual != expected:
            raise RuntimeError(f"Model contract changed: {key}={actual!r}; expected {expected!r}")

    def checked_pretrain(*, config, forward_step_func, callbacks=None):
        import torch
        import torch.distributed as dist
        from megatron.bridge.training.callbacks import CallbackManager
        from multilingual_megatron.pipeline.stages.training.checkpoint_state import inspect_full_state_checkpoint
        callbacks = callbacks or CallbackManager()
        output = Path(os.environ["STAGE2_LR_OUTPUT"])
        phase = os.environ["STAGE2_LR_PHASE"]
        production_segment = (bundle["production"]["plan"]["segments"][phase]
                              if "production" in bundle else None)
        state = {"updates": 0, "started_at": time.time()}
        training_scheduler = None

        def start(context):
            nonlocal training_scheduler
            training_scheduler = context.scheduler
            step = int(context.state.train_state.step)
            if production_segment is not None:
                if step != production_segment["start"]:
                    raise RuntimeError("Production resumed at an unintended step")
                if step == 0 and context.state.cfg.checkpoint.load:
                    raise RuntimeError("Final training must initialize from scratch")
                _verify_production_schedule(context, bundle, production_segment)
            elif phase != "preflight_resume" and (step != 0 or context.state.cfg.checkpoint.load):
                raise RuntimeError("Each new probe must initialize from scratch")
            bias = _bias_identity(context.model)
            if production_segment is not None:
                _verify_production_bias(bias, bundle, production_segment, dist.get_rank())
            if phase == "preflight_resume":
                prior = read(Path(bundle["root"]) / "preflight_optimized" / f"state.rank{dist.get_rank()}.json")
                if bias != prior["expert_bias"]:
                    raise RuntimeError("Expert bias did not survive checkpoint recovery exactly")
            state["initial_step"] = step
            state["initial_bias"] = bias
            state["local_model_parameters"] = sum(parameter.numel() for chunk in context.model for parameter in chunk.parameters())
            # TP=PP=1, EP=4: count replicated parameters once and sum expert shards.
            parameters = {id(p): p for chunk in context.model for p in chunk.parameters()}.values()
            replicated = routed = 0
            for parameter in parameters:
                if getattr(parameter, "allreduce", True):
                    replicated += parameter.numel()
                else:
                    routed += parameter.numel()
            counts = torch.tensor([replicated if dist.get_rank() == 0 else 0, routed], dtype=torch.int64, device="cuda")
            dist.all_reduce(counts)
            common, experts = counts.tolist()
            geometry = bundle["family"]["model_contract"]
            stored = common + experts
            active = common + experts * geometry["moe_router_topk"] // geometry["num_moe_experts"]
            if (stored, active) != (bundle["family"]["expected_stored_parameters"], bundle["family"]["expected_active_parameters"]):
                raise RuntimeError(f"Initialized parameter counts differ from the analytical design: stored={stored}, active={active}")
            state["unique_stored_parameters"] = stored
            state["unique_active_parameters_including_mtp"] = active
            write(output / f"start.rank{dist.get_rank()}.json", state)

        def step(context):
            state["updates"] += 1
            if context.skipped_iter or context.grad_norm is None or not math.isfinite(float(context.grad_norm)):
                raise RuntimeError("Skipped update or nonfinite gradient")
            for value in context.loss_dict.values():
                values = value if isinstance(value, (tuple, list)) else (value,)
                for item in values:
                    if isinstance(item, torch.Tensor):
                        if not torch.isfinite(item).all().item():
                            raise RuntimeError("Nonfinite training loss")
                    elif not math.isfinite(float(item)):
                        raise RuntimeError("Nonfinite training loss")

        def finish(context):
            rank = dist.get_rank()
            end = int(context.state.train_state.step)
            if production_segment is not None:
                if end != production_segment["end"]:
                    raise RuntimeError("Production stopped at an unintended checkpoint")
                _verify_production_schedule(context, bundle, production_segment,
                                            training_scheduler=training_scheduler)
            moments = _moment_dtypes(context.optimizer)
            dtype = "torch.bfloat16" if family == "deepseek" else "torch.float32"
            if any(value != [dtype] for value in moments.values()):
                raise RuntimeError(f"Adam moment precision mismatch: {moments}; expected {dtype}")
            bias = _bias_identity(context.model)
            if family == "deepseek" and (bias["buffers"] != 25 or not bias["nonzero_entries"]):
                raise RuntimeError(f"Expected 25 trained DeepSeek expert-bias buffers: {bias}")
            if rank == 0:
                checkpoint = inspect_full_state_checkpoint(checkpoint_root=Path(context.state.cfg.checkpoint.save),
                    expected_step=end, expected_consumed_samples=end * bundle["config"]["global_batch_size"])
                write(output / "checkpoint_audit.json", checkpoint.to_dict())
                if not checkpoint.valid_full_state:
                    raise RuntimeError(f"Incomplete full-state checkpoint: {checkpoint.errors}")
            write(output / f"state.rank{rank}.json", {**state, "final_step": end, "expert_bias": bias,
                                                     "adam_moment_dtypes": moments, "finished_at": time.time()})

        callbacks.register("on_train_start", start)
        callbacks.register("on_train_step_end", step)
        # Bridge exits before on_train_end for exit_interval stops. A synchronous
        # checkpoint callback covers both interrupted prefixes and complete probes.
        callbacks.register("on_checkpoint_save", finish)
        return pretrain(config=config, forward_step_func=forward_step_func, callbacks=callbacks)

    return checked_pretrain
