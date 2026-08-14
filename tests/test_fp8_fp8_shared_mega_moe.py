#!/usr/bin/env python3
"""Correctness and latency A/B for Qwen shared-expert fusion on SM100.

The timed comparison mirrors the upstream MegaMoE shared-expert benchmark:

* ``separate``: routed MegaMoE + shared L1 + SwiGLU + shared L2 + Qwen gate
* ``fused``: gate projection + shared-expert MegaMoE

Inputs, FP8 casts, scale-layout conversion, buffer copies, stats reset, and
distributed barriers are deliberately outside the CUDA-event interval.  The
separate arm uses SGLang's production ``fused_gate_sigmoid_mul_add`` kernel;
it must not be replaced by eager ``sigmoid * shared + routed`` operations.
"""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import Callable, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import deep_gemm
from deep_gemm.testing import calc_diff
from deep_gemm.utils import align, per_token_cast_to_fp8
from deep_gemm.utils.dist import init_dist


DEFAULT_BATCHES = (1, 2, 4, 8, 16, 32, 64)


def load_tilelang_ops(source_root: Path):
    path = source_root / "third-party" / "tilelang_ops" / "__init__.py"
    spec = importlib.util.spec_from_file_location("tilelang_ops", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load tilelang_ops from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["tilelang_ops"] = module
    spec.loader.exec_module(module)
    return module


@triton.jit
def qwen_gate_sigmoid_mul_add_kernel(
    hidden_states_ptr,
    gate_weight_ptr,
    shared_output_ptr,
    final_hidden_states_ptr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_PDL: tl.constexpr = True,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    row_offset = pid * hidden_dim
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim
    weight = tl.load(gate_weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    hidden = tl.load(
        hidden_states_ptr + row_offset + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    shared = tl.load(
        shared_output_ptr + row_offset + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    final = tl.load(
        final_hidden_states_ptr + row_offset + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    gate = tl.sigmoid(tl.sum(hidden * weight, axis=0))
    tl.store(
        final_hidden_states_ptr + row_offset + offsets,
        final + gate * shared,
        mask=mask,
    )


def qwen_gate_sigmoid_mul_add(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared_output: torch.Tensor,
    final_hidden_states: torch.Tensor,
) -> None:
    num_tokens, hidden_dim = hidden_states.shape
    assert hidden_states.is_contiguous()
    assert gate_weight.is_contiguous() and gate_weight.shape == (hidden_dim,)
    assert shared_output.is_contiguous() and shared_output.shape == hidden_states.shape
    assert (
        final_hidden_states.is_contiguous()
        and final_hidden_states.shape == hidden_states.shape
    )
    qwen_gate_sigmoid_mul_add_kernel[(num_tokens,)](
        hidden_states,
        gate_weight,
        shared_output,
        final_hidden_states,
        hidden_dim=hidden_dim,
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        num_warps=max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), 32), 4
        ),
        USE_PDL=True,
        launch_pdl=True,
    )


def cast_grouped_fp8(weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    groups, n, k = weights.shape
    quantized = torch.empty_like(weights, dtype=torch.float8_e4m3fn)
    scales = torch.empty((groups, n, k // 32), device="cuda", dtype=torch.float32)
    for group_idx in range(groups):
        quantized[group_idx], scales[group_idx] = per_token_cast_to_fp8(
            weights[group_idx], use_ue8m0=True, gran_k=32
        )
    scales = deep_gemm.transform_sf_into_required_layout(
        scales, n, k, (1, 1, 32), groups, False, False
    )
    return quantized, scales


def cast_dense_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_fp8, x_sf = per_token_cast_to_fp8(
        x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    rows, packed_sf_k = x_sf.shape
    x_sf_tma = torch.empty_strided(
        (rows, packed_sf_k),
        (1, align(rows, 4)),
        dtype=x_sf.dtype,
        device=x_sf.device,
    )
    x_sf_tma.copy_(x_sf)
    return x_fp8, x_sf, x_sf_tma


def percentile(values, q: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * q)))
    return ordered[index]


def reduce_max_us(local_ms: float, group) -> float:
    value = torch.tensor(local_ms * 1000.0, dtype=torch.float64, device="cuda")
    dist.all_reduce(value, op=dist.ReduceOp.MAX, group=group)
    return float(value.item())


def measure(
    prepare: Callable[[], None],
    run: Callable[[], None],
    group,
) -> float:
    prepare()
    dist.barrier(group=group)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    run()
    end.record()
    end.synchronize()
    return reduce_max_us(start.elapsed_time(end), group)


def parse_args() -> argparse.Namespace:
    source_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-rank-idx", type=int, required=True)
    parser.add_argument("--num-processes", type=int, default=4)
    parser.add_argument("--source-root", type=Path, default=source_root)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=DEFAULT_BATCHES)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=8192)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--num-experts", type=int, default=512)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--activation-clamp", type=float, default=10.0)
    parser.add_argument("--max-normalized-error", type=float, default=0.06)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank, world, group = init_dist(args.local_rank_idx, args.num_processes)
    assert world == 64, f"Qwen EP64 benchmark requires 64 ranks, got {world}"
    assert args.num_experts % world == 0
    assert args.samples > 0 and args.warmups >= 0
    batches = tuple(sorted(set(args.batches)))
    assert batches and batches[0] > 0

    torch.manual_seed(20260812 + rank)
    tilelang_ops = load_tilelang_ops(args.source_root)

    hidden = args.hidden
    intermediate = args.intermediate
    num_experts = args.num_experts
    topk = args.topk
    max_tokens = max(batches)
    num_local_experts = num_experts // world

    routed_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        max_tokens,
        topk,
        hidden,
        intermediate,
        mma_type="fp8xfp8",
        num_shared_experts=0,
    )
    fused_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        max_tokens,
        topk,
        hidden,
        intermediate,
        mma_type="fp8xfp8",
        num_shared_experts=1,
    )

    x_bf16 = torch.randn((max_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    x_fp8, x_sf, _ = cast_dense_fp8(x_bf16)
    dense_x_sf = {}
    for bs in batches:
        dense_x_sf[bs] = torch.empty_strided(
            (bs, x_sf.shape[1]),
            (1, align(bs, 4)),
            dtype=x_sf.dtype,
            device=x_sf.device,
        )
        dense_x_sf[bs].copy_(x_sf[:bs])

    token_ids = torch.arange(max_tokens, device="cuda", dtype=torch.long)[:, None]
    choice_ids = torch.arange(topk, device="cuda", dtype=torch.long)[None, :]
    topk_idx = ((rank * max_tokens + token_ids) * topk + choice_ids) % num_experts
    topk_idx = topk_idx.to(torch.int32)
    topk_weights = torch.full(
        (max_tokens, topk), 1.0 / topk, dtype=torch.float32, device="cuda"
    )

    routed_l1_bf16 = torch.randn(
        (num_local_experts, intermediate * 2, hidden),
        dtype=torch.bfloat16,
        device="cuda",
    )
    routed_l2_bf16 = torch.randn(
        (num_local_experts, hidden, intermediate),
        dtype=torch.bfloat16,
        device="cuda",
    )
    routed_l1, routed_l2 = deep_gemm.transform_weights_for_mega_moe(
        cast_grouped_fp8(routed_l1_bf16), cast_grouped_fp8(routed_l2_bf16)
    )
    del routed_l1_bf16, routed_l2_bf16

    shared_l1_bf16 = torch.randn(
        (intermediate * 2, hidden), dtype=torch.bfloat16, device="cuda"
    )
    shared_l2_bf16 = torch.randn(
        (hidden, intermediate), dtype=torch.bfloat16, device="cuda"
    )
    shared_l1_external = cast_dense_fp8(shared_l1_bf16)[0::2]
    shared_l2_external = cast_dense_fp8(shared_l2_bf16)[0::2]
    shared_l1_fused, shared_l2_fused = deep_gemm.transform_weights_for_mega_moe(
        shared_l1_external, shared_l2_external
    )
    del shared_l1_bf16, shared_l2_bf16
    gate_weight = (
        torch.randn((hidden,), dtype=torch.bfloat16, device="cuda") * 0.02
    ).contiguous()

    initial_stats = torch.arange(
        num_local_experts, dtype=torch.int32, device="cuda"
    ) + 17
    separate_stats = initial_stats.clone()
    fused_stats = initial_stats.clone()
    separate_y = torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    fused_y = torch.empty_like(separate_y)
    shared_l1_out = torch.empty(
        (max_tokens, intermediate * 2), dtype=torch.bfloat16, device="cuda"
    )
    shared_y = torch.empty_like(separate_y)
    gate_logits = torch.empty((max_tokens, 1), dtype=torch.bfloat16, device="cuda")

    method = {
        "comparison_scope": "qwen_fp8xfp8_end_to_end_shared_gate",
        "upstream_fp8xfp4_gain_comparable": False,
        "world_size": world,
        "mma_type": "fp8xfp8",
        "hidden": hidden,
        "intermediate": intermediate,
        "experts": num_experts,
        "topk": topk,
        "shared_experts": 1,
        "batches": batches,
        "warmups": args.warmups,
        "samples": args.samples,
        "routing": "deterministic_balanced",
        "separate_gate": (
            "exact embedded SGLang fused_gate_sigmoid_mul_add Triton kernel"
        ),
        "fused_gate": "torch.mm gate projection + sigmoid/mul/add in shared MegaMoE",
        "timing": (
            "rank-local CUDA events; per-sample EP64 maximum; casts, scale layout, "
            "input copies, stats reset, and barriers excluded"
        ),
    }
    if rank == 0:
        print("SHARED_MEGA_MOE_METHOD " + json.dumps(method, sort_keys=True), flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                "arm\tbs\tmedian_us\tp10_us\tp90_us\tmin_us\tmax_us\n"
            )
            args.output.with_name(args.output.stem + ".samples.tsv").write_text(
                "bs\tsample\torder\tarm\tmax_rank_us\n"
            )
            args.output.with_suffix(".json").write_text(
                json.dumps(method, indent=2) + "\n"
            )

    for bs in batches:
        block_m = deep_gemm.get_block_m_for_fp8_shared_mega_moe(
            world,
            num_experts,
            fused_buffer.num_max_tokens_per_rank,
            bs,
            topk,
            hidden,
            intermediate,
            fused_buffer.num_ring_tokens,
        )
        def prepare_separate() -> None:
            separate_stats.copy_(initial_stats)
            deep_gemm.mega_moe_pre_dispatch(
                x_bf16[:bs],
                topk_idx[:bs],
                topk_weights[:bs],
                routed_buffer.x,
                routed_buffer.x_sf,
                routed_buffer.topk_idx,
                routed_buffer.topk_weights,
                num_tokens=bs,
                group_size=32,
            )

        def prepare_fused() -> None:
            fused_stats.copy_(initial_stats)
            deep_gemm.mega_moe_pre_dispatch(
                x_bf16[:bs],
                topk_idx[:bs],
                topk_weights[:bs],
                fused_buffer.x,
                fused_buffer.x_sf,
                fused_buffer.topk_idx,
                fused_buffer.topk_weights,
                num_tokens=bs,
                group_size=32,
                buf_shared_x_sf=fused_buffer.shared_l1_acts_sf,
                block_m=block_m,
            )

        def run_separate() -> None:
            deep_gemm.fp8_fp8_mega_moe(
                separate_y[:bs],
                routed_l1,
                routed_l2,
                routed_buffer,
                cumulative_local_expert_recv_stats=separate_stats,
                activation_clamp=args.activation_clamp,
                fast_math=True,
                num_tokens=bs,
            )
            deep_gemm.fp8_gemm_nt(
                (x_fp8[:bs], dense_x_sf[bs]),
                shared_l1_external,
                shared_l1_out[:bs],
                recipe=(1, 1, 32),
                disable_ue8m0_cast=True,
            )
            shared_l2_in = tilelang_ops.swiglu_apply_weight_to_fp8(
                x=shared_l1_out[:bs],
                topk_weights=None,
                avail_tokens=None,
                num_per_channels=32,
                use_col_major_scales=True,
                clamp_value=args.activation_clamp,
                fast_math=True,
                round_scale=True,
                ue8m0_scale=True,
                output_bf16=False,
            )
            deep_gemm.fp8_gemm_nt(
                shared_l2_in,
                shared_l2_external,
                shared_y[:bs],
                recipe=(1, 1, 32),
                disable_ue8m0_cast=True,
            )
            qwen_gate_sigmoid_mul_add(
                x_bf16[:bs], gate_weight, shared_y[:bs], separate_y[:bs]
            )

        def run_fused() -> None:
            torch.mm(x_bf16[:bs], gate_weight[:, None], out=gate_logits[:bs])
            deep_gemm.fp8_fp8_shared_mega_moe(
                fused_y[:bs],
                routed_l1,
                routed_l2,
                shared_l1_fused,
                shared_l2_fused,
                gate_logits[:bs],
                fused_buffer,
                cumulative_local_expert_recv_stats=fused_stats,
                activation_clamp=args.activation_clamp,
                fast_math=True,
                num_tokens=bs,
            )

        prepare_separate()
        run_separate()
        prepare_fused()
        run_fused()
        torch.cuda.synchronize()
        assert torch.equal(separate_stats, fused_stats)
        abs_error = (separate_y[:bs].float() - fused_y[:bs].float()).abs().max()
        scale = separate_y[:bs].float().abs().max().clamp_min(1.0)
        normalized_error = abs_error / scale
        diff = float(calc_diff(separate_y[:bs], fused_y[:bs]))
        dist.all_reduce(normalized_error, op=dist.ReduceOp.MAX, group=group)
        assert torch.isfinite(separate_y[:bs]).all(), (bs, "non-finite separate output")
        assert torch.isfinite(fused_y[:bs]).all(), (bs, "non-finite fused output")
        assert float(normalized_error.item()) <= args.max_normalized_error, (
            bs,
            float(abs_error.item()),
            float(normalized_error.item()),
            diff,
        )

        arms = (
            ("separate", prepare_separate, run_separate),
            ("fused", prepare_fused, run_fused),
        )
        for _, prepare, run in arms:
            for _ in range(args.warmups):
                prepare()
                dist.barrier(group=group)
                run()
                torch.cuda.synchronize()

        values = {"separate": [], "fused": []}
        for sample_idx in range(args.samples):
            ordered_arms = arms if sample_idx % 2 == 0 else tuple(reversed(arms))
            for arm, prepare, run in ordered_arms:
                elapsed_us = measure(prepare, run, group)
                values[arm].append(elapsed_us)
                if rank == 0 and args.output:
                    with args.output.with_name(
                        args.output.stem + ".samples.tsv"
                    ).open("a") as handle:
                        handle.write(
                            f"{bs}\t{sample_idx}\t"
                            f"{'>'.join(name for name, _, _ in ordered_arms)}\t"
                            f"{arm}\t{elapsed_us:.3f}\n"
                        )

        summaries = {}
        for arm, samples in values.items():
            summaries[arm] = {
                "median_us": statistics.median(samples),
                "p10_us": percentile(samples, 0.10),
                "p90_us": percentile(samples, 0.90),
                "min_us": min(samples),
                "max_us": max(samples),
            }
            if rank == 0 and args.output:
                summary = summaries[arm]
                with args.output.open("a") as handle:
                    handle.write(
                        f"{arm}\t{bs}\t{summary['median_us']:.3f}\t"
                        f"{summary['p10_us']:.3f}\t{summary['p90_us']:.3f}\t"
                        f"{summary['min_us']:.3f}\t{summary['max_us']:.3f}\n"
                    )

        if rank == 0:
            speedup = summaries["separate"]["median_us"] / summaries["fused"][
                "median_us"
            ]
            row = {
                "bs": bs,
                "abs_error": float(abs_error.item()),
                "calc_diff": diff,
                "normalized_error": float(normalized_error.item()),
                "separate_us": summaries["separate"]["median_us"],
                "fused_us": summaries["fused"]["median_us"],
                "speedup": speedup,
                "gain_pct": 100.0 * (1.0 - 1.0 / speedup),
            }
            print("SHARED_MEGA_MOE_RESULT " + json.dumps(row, sort_keys=True), flush=True)

    dist.barrier(group=group)
    routed_buffer.destroy()
    fused_buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
