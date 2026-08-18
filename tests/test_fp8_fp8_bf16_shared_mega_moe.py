#!/usr/bin/env python3
"""Same-process EP64 A/B benchmark for BF16 shared-expert MegaMoE fusion.

This harness is intentionally separate from ``test_fp8_fp8_shared_mega_moe.py``
so the existing all-MXFP8 shared-expert test stays intact.

The comparison uses identical routed weights, BF16 shared weights, inputs,
routing, and already-sigmoided BF16 shared scales for both arms:

* ``separate_serial``: W4A8 or W8A8 routed MegaMoE followed by local BF16 shared
  L1/SwiGLU/L2 and external BF16 scale/combine on the same stream.
* ``separate_overlap``: the same operations and weights, with the routed
  MegaMoE on an alternate stream while the shared expert runs on the current
  stream, followed by an explicit join and final BF16 add. This mirrors the
  production SGLang unfused-shared scheduling shape.
* ``native_routed_only``: the DeepGEMM native routed MegaMoE path by itself.
  This is a diagnostic lower bound only because it excludes shared-expert,
  external-gate, and final-combine work.
* ``fused``: the matching mixed routed/BF16-shared MegaMoE API consuming the
  same routed tensors, BF16 shared tensors, and BF16 ``shared_scale``.

Input copies, pre-dispatch, stats reset, and distributed barriers are outside
the CUDA-event interval. Each sample records the EP64 maximum rank time.
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Callable, Dict, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import deep_gemm
from deep_gemm.testing import calc_diff
from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
from deep_gemm.utils.dist import init_dist


DEFAULT_BATCHES = (1, 2, 4, 8, 16, 24, 32, 64)


@triton.jit
def bf16_scale_mul_add_kernel(
    shared_scale_ptr,
    shared_output_ptr,
    final_hidden_states_ptr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    row_offset = pid * hidden_dim
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim
    scale = tl.load(shared_scale_ptr + pid).to(tl.float32)
    shared = tl.load(shared_output_ptr + row_offset + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    final = tl.load(
        final_hidden_states_ptr + row_offset + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(final_hidden_states_ptr + row_offset + offsets, final + scale * shared, mask=mask)


def bf16_scale_mul_add(
    shared_scale: torch.Tensor,
    shared_output: torch.Tensor,
    final_hidden_states: torch.Tensor,
) -> None:
    num_tokens, hidden_dim = shared_output.shape
    assert shared_scale.is_contiguous() and shared_scale.shape == (num_tokens, 1)
    assert shared_scale.dtype == torch.bfloat16
    assert shared_output.is_contiguous() and shared_output.dtype == torch.bfloat16
    assert final_hidden_states.is_contiguous()
    assert final_hidden_states.shape == shared_output.shape
    bf16_scale_mul_add_kernel[(num_tokens,)](
        shared_scale,
        shared_output,
        final_hidden_states,
        hidden_dim=hidden_dim,
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        num_warps=max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), 32), 4),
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


def cast_grouped_fp4(weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    groups, n, k = weights.shape
    quantized = torch.empty((groups, n, k // 2), device="cuda", dtype=torch.int8)
    scales = torch.empty((groups, n, k // 32), device="cuda", dtype=torch.float32)
    for group_idx in range(groups):
        quantized[group_idx], scales[group_idx] = per_token_cast_to_fp4(
            weights[group_idx], use_ue8m0=True, gran_k=32
        )
    scales = deep_gemm.transform_sf_into_required_layout(
        scales, n, k, (1, 32), groups
    )
    return quantized, scales


def percentile(values, q: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * q)))
    return ordered[index]


def reduce_max_us(local_ms: float, group) -> float:
    value = torch.tensor(local_ms * 1000.0, dtype=torch.float64, device="cuda")
    dist.all_reduce(value, op=dist.ReduceOp.MAX, group=group)
    return float(value.item())


def measure(prepare: Callable[[], None], run: Callable[[], None], group) -> float:
    prepare()
    dist.barrier(group=group)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    run()
    end.record()
    end.synchronize()
    return reduce_max_us(start.elapsed_time(end), group)


def bf16_swiglu(x: torch.Tensor, activation_clamp: float) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    gate = gate.clamp(max=activation_clamp)
    up = up.clamp(min=-activation_clamp, max=activation_clamp)
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-rank-idx", type=int, required=True)
    parser.add_argument("--num-processes", type=int, default=4)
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
    parser.add_argument(
        "--routed-weight-type", choices=("fp4", "fp8"), default="fp4"
    )
    parser.add_argument(
        "--timed-baseline",
        choices=("serial", "overlap", "native", "all"),
        default="all",
        help=(
            "Arm to time against fused. serial and overlap are equal-work "
            "separate shared-expert baselines; native is routed-only "
            "diagnostic; all preserves the full diagnostic sweep."
        ),
    )
    return parser.parse_args()


def write_method_files(output: Path, method: Dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("arm\tbs\tmedian_us\tp10_us\tp90_us\tmin_us\tmax_us\n")
    output.with_name(output.stem + ".samples.tsv").write_text(
        "bs\tsample\torder\tarm\tmax_rank_us\n"
    )
    output.with_suffix(".json").write_text(json.dumps(method, indent=2) + "\n")


def append_sample(output: Path, bs: int, sample_idx: int, order: str, arm: str, us: float) -> None:
    with output.with_name(output.stem + ".samples.tsv").open("a") as handle:
        handle.write(f"{bs}\t{sample_idx}\t{order}\t{arm}\t{us:.3f}\n")


def append_summary(output: Path, arm: str, bs: int, summary: Dict[str, float]) -> None:
    with output.open("a") as handle:
        handle.write(
            f"{arm}\t{bs}\t{summary['median_us']:.3f}\t{summary['p10_us']:.3f}\t"
            f"{summary['p90_us']:.3f}\t{summary['min_us']:.3f}\t{summary['max_us']:.3f}\n"
        )


def main() -> None:
    args = parse_args()
    mma_type = f"fp8x{args.routed_weight_type}"
    separate_op = (
        deep_gemm.fp8_fp4_mega_moe
        if args.routed_weight_type == "fp4"
        else deep_gemm.fp8_fp8_mega_moe
    )
    fused_op_name = f"fp8_{args.routed_weight_type}_bf16_shared_mega_moe"
    if not hasattr(deep_gemm, fused_op_name):
        print(f"SKIP: installed deep_gemm has no {fused_op_name}")
        return
    fused_op = getattr(deep_gemm, fused_op_name)

    rank, world, group = init_dist(args.local_rank_idx, args.num_processes)
    assert world == 64, f"Qwen EP64 benchmark requires 64 ranks, got {world}"
    assert args.num_experts % world == 0
    assert args.samples > 0 and args.warmups >= 0
    batches = tuple(sorted(set(args.batches)))
    assert batches and batches[0] > 0

    torch.manual_seed(20260813 + rank)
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
        mma_type=mma_type,
        num_shared_experts=0,
    )
    fused_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        max_tokens,
        topk,
        hidden,
        intermediate,
        mma_type=mma_type,
        num_shared_experts=1,
    )
    assert routed_buffer.x.dtype == torch.float8_e4m3fn
    assert fused_buffer.x.dtype == torch.float8_e4m3fn
    assert fused_buffer.l1_acts.dtype == torch.float8_e4m3fn
    assert fused_buffer.l2_acts.dtype == torch.float8_e4m3fn

    x_bf16 = torch.randn((max_tokens, hidden), dtype=torch.bfloat16, device="cuda")

    token_ids = torch.arange(max_tokens, device="cuda", dtype=torch.long)[:, None]
    choice_ids = torch.arange(topk, device="cuda", dtype=torch.long)[None, :]
    global_token_ids = token_ids * world + rank
    # Spread each token over ten distinct destination ranks while keeping the
    # aggregate load balanced across EP64. Cycle local expert ids as well so
    # BS=1 exercises all 512 experts instead of only a small consecutive set.
    destination_ranks = (global_token_ids + choice_ids * 7) % world
    local_expert_ids = (global_token_ids // world + choice_ids) % num_local_experts
    topk_idx = destination_ranks * num_local_experts + local_expert_ids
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
    cast_routed_weights = (
        cast_grouped_fp4 if args.routed_weight_type == "fp4" else cast_grouped_fp8
    )
    routed_l1, routed_l2 = deep_gemm.transform_weights_for_mega_moe(
        cast_routed_weights(routed_l1_bf16), cast_routed_weights(routed_l2_bf16)
    )
    del routed_l1_bf16, routed_l2_bf16

    # The shared expert is replicated model state, so keep it identical on all
    # EP ranks even though routed local-expert weights are rank-specific.
    torch.manual_seed(20260813)
    shared_l1_bf16 = torch.randn(
        (intermediate * 2, hidden), dtype=torch.bfloat16, device="cuda"
    ).contiguous()
    shared_l2_bf16 = torch.randn(
        (hidden, intermediate), dtype=torch.bfloat16, device="cuda"
    ).contiguous()
    shared_l1_fused, shared_l2_fused = deep_gemm.transform_weights_for_mega_moe(
        shared_l1_bf16, shared_l2_bf16
    )
    gate_weight = (torch.randn((hidden,), dtype=torch.bfloat16, device="cuda") * 0.02).contiguous()
    shared_scale = torch.sigmoid((x_bf16.float() @ gate_weight.float()[:, None])).to(
        torch.bfloat16
    )

    initial_stats = torch.arange(num_local_experts, dtype=torch.int32, device="cuda") + 17
    separate_stats = initial_stats.clone()
    overlap_stats = initial_stats.clone()
    fused_stats = initial_stats.clone()
    separate_y = torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    overlap_y = torch.empty_like(separate_y)
    native_y = torch.empty_like(separate_y)
    fused_y = torch.empty_like(separate_y)
    shared_l1_out = torch.empty(
        (max_tokens, intermediate * 2), dtype=torch.bfloat16, device="cuda"
    )
    shared_y = torch.empty_like(separate_y)
    shared_scaled_y = torch.empty_like(separate_y)
    no_scale_y = torch.empty_like(separate_y)
    unit_shared_scale = torch.ones_like(shared_scale)
    routed_stream = torch.cuda.Stream()

    method = {
        "comparison_scope": f"qwen_{mma_type}_bf16_shared_same_process",
        "world_size": world,
        "mma_type": mma_type,
        "shared_mma_type": "bf16xbf16",
        "hidden": hidden,
        "intermediate": intermediate,
        "experts": num_experts,
        "topk": topk,
        "shared_experts": 1,
        "batches": batches,
        "warmups": args.warmups,
        "samples": args.samples,
        "timed_baseline": args.timed_baseline,
        "routing": (
            "deterministic EP64-balanced; every token reaches 10 distinct ranks; "
            "BS=1 covers all 512 experts globally"
        ),
        "shared_scale": "precomputed torch.sigmoid(x @ gate_weight), stored BF16",
        "optional_shared_scale_smoke": "None matches an explicit BF16 unit scale",
        "separate_serial": (
            f"{mma_type} routed MegaMoE then BF16 shared L1/SwiGLU/L2 + BF16 "
            "scale/add on one stream"
        ),
        "separate_overlap": (
            f"{mma_type} routed MegaMoE on an alternate stream overlapped with BF16 "
            "shared L1/SwiGLU/L2/scale on the current stream, then join + BF16 add"
        ),
        "native_routed_only": (
            f"deep_gemm.fp8_{args.routed_weight_type}_mega_moe with no BF16 shared "
            "expert, no shared gate scale, and no routed+shared final add; "
            "reported only as diagnostic lower bound, not an equal-work speedup"
        ),
        "fused": f"deep_gemm.{fused_op_name}",
        "timing": (
            "rank-local CUDA events; per-sample EP64 maximum; casts, scale layout, "
            "input copies, pre-dispatch, stats reset, and barriers excluded"
        ),
        "results": [],
    }
    if rank == 0:
        print("BF16_SHARED_MEGA_MOE_METHOD " + json.dumps(method, sort_keys=True), flush=True)
        if args.output:
            write_method_files(args.output, method)

    for bs in batches:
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
            )

        def prepare_overlap() -> None:
            overlap_stats.copy_(initial_stats)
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

        def run_separate() -> None:
            separate_op(
                separate_y[:bs],
                routed_l1,
                routed_l2,
                routed_buffer,
                cumulative_local_expert_recv_stats=separate_stats,
                activation_clamp=args.activation_clamp,
                fast_math=True,
                num_tokens=bs,
            )
            torch.mm(x_bf16[:bs], shared_l1_bf16.t(), out=shared_l1_out[:bs])
            shared_l2_in = bf16_swiglu(shared_l1_out[:bs], args.activation_clamp)
            torch.mm(shared_l2_in, shared_l2_bf16.t(), out=shared_y[:bs])
            bf16_scale_mul_add(shared_scale[:bs], shared_y[:bs], separate_y[:bs])

        routed_done = torch.cuda.Event()

        def run_separate_overlap() -> None:
            current_stream = torch.cuda.current_stream()
            routed_stream.wait_stream(current_stream)
            with torch.cuda.stream(routed_stream):
                separate_op(
                    overlap_y[:bs],
                    routed_l1,
                    routed_l2,
                    routed_buffer,
                    cumulative_local_expert_recv_stats=overlap_stats,
                    activation_clamp=args.activation_clamp,
                    fast_math=True,
                    num_tokens=bs,
                )
                routed_done.record()

            torch.mm(x_bf16[:bs], shared_l1_bf16.t(), out=shared_l1_out[:bs])
            shared_l2_in = bf16_swiglu(shared_l1_out[:bs], args.activation_clamp)
            torch.mm(shared_l2_in, shared_l2_bf16.t(), out=shared_y[:bs])
            torch.mul(shared_y[:bs], shared_scale[:bs], out=shared_scaled_y[:bs])
            current_stream.wait_event(routed_done)
            overlap_y[:bs].add_(shared_scaled_y[:bs])

        def run_native_routed_only() -> None:
            separate_op(
                native_y[:bs],
                routed_l1,
                routed_l2,
                routed_buffer,
                cumulative_local_expert_recv_stats=overlap_stats,
                activation_clamp=args.activation_clamp,
                fast_math=True,
                num_tokens=bs,
            )

        def run_fused() -> None:
            fused_op(
                fused_y[:bs],
                routed_l1,
                routed_l2,
                x_bf16[:bs],
                shared_l1_fused,
                shared_l2_fused,
                shared_scale[:bs],
                fused_buffer,
                cumulative_local_expert_recv_stats=fused_stats,
                activation_clamp=args.activation_clamp,
                fast_math=True,
                num_tokens=bs,
            )

        prepare_separate()
        run_separate()
        prepare_overlap()
        run_separate_overlap()
        prepare_fused()
        run_fused()
        torch.cuda.synchronize()
        assert torch.equal(separate_stats, fused_stats)
        assert torch.equal(separate_stats, overlap_stats)
        separate_y_fp32 = separate_y[:bs].float()
        overlap_abs_error = (separate_y_fp32 - overlap_y[:bs].float()).abs().max()
        overlap_scale = separate_y_fp32.abs().max().clamp_min(1.0)
        overlap_normalized_error = overlap_abs_error / overlap_scale
        dist.all_reduce(overlap_abs_error, op=dist.ReduceOp.MAX, group=group)
        dist.all_reduce(overlap_normalized_error, op=dist.ReduceOp.MAX, group=group)
        assert float(overlap_normalized_error.item()) <= args.max_normalized_error, (
            bs,
            float(overlap_abs_error.item()),
            float(overlap_normalized_error.item()),
        )
        abs_error = (separate_y_fp32 - fused_y[:bs].float()).abs().max()
        scale = separate_y_fp32.abs().max().clamp_min(1.0)
        normalized_error = abs_error / scale
        diff_value = torch.tensor(
            float(calc_diff(separate_y[:bs], fused_y[:bs])), device="cuda"
        )
        dist.all_reduce(abs_error, op=dist.ReduceOp.MAX, group=group)
        dist.all_reduce(normalized_error, op=dist.ReduceOp.MAX, group=group)
        dist.all_reduce(diff_value, op=dist.ReduceOp.MAX, group=group)
        diff = float(diff_value.item())
        assert torch.isfinite(separate_y[:bs]).all(), (bs, "non-finite separate output")
        assert torch.isfinite(fused_y[:bs]).all(), (bs, "non-finite fused output")
        assert torch.isfinite(overlap_y[:bs]).all(), (bs, "non-finite overlap output")
        assert float(normalized_error.item()) <= args.max_normalized_error, (
            bs,
            float(abs_error.item()),
            float(normalized_error.item()),
            diff,
        )

        if bs == batches[0]:
            prepare_fused()
            fused_op(
                no_scale_y[:bs],
                routed_l1,
                routed_l2,
                x_bf16[:bs],
                shared_l1_fused,
                shared_l2_fused,
                None,
                fused_buffer,
                cumulative_local_expert_recv_stats=fused_stats,
                activation_clamp=args.activation_clamp,
                fast_math=True,
                num_tokens=bs,
            )
            prepare_fused()
            fused_op(
                fused_y[:bs],
                routed_l1,
                routed_l2,
                x_bf16[:bs],
                shared_l1_fused,
                shared_l2_fused,
                unit_shared_scale[:bs],
                fused_buffer,
                cumulative_local_expert_recv_stats=fused_stats,
                activation_clamp=args.activation_clamp,
                fast_math=True,
                num_tokens=bs,
            )
            torch.cuda.synchronize()
            assert torch.equal(no_scale_y[:bs], fused_y[:bs]), (
                "shared_scale=None must match an explicit BF16 unit scale"
            )

        separate_arms = {
            "serial": ("separate_serial", prepare_separate, run_separate),
            "overlap": ("separate_overlap", prepare_overlap, run_separate_overlap),
            "native": ("native_routed_only", prepare_overlap, run_native_routed_only),
        }
        arms = (
            tuple(separate_arms.values()) + (("fused", prepare_fused, run_fused),)
            if args.timed_baseline == "all"
            else (
                separate_arms[args.timed_baseline],
                ("fused", prepare_fused, run_fused),
            )
        )
        for _, prepare, run in arms:
            for _ in range(args.warmups):
                prepare()
                dist.barrier(group=group)
                run()
                torch.cuda.synchronize()

        values = {name: [] for name, _, _ in arms}
        for sample_idx in range(args.samples):
            rotation = sample_idx % len(arms)
            ordered_arms = arms[rotation:] + arms[:rotation]
            order = ">".join(name for name, _, _ in ordered_arms)
            for arm, prepare, run in ordered_arms:
                elapsed_us = measure(prepare, run, group)
                values[arm].append(elapsed_us)
                if rank == 0 and args.output:
                    append_sample(args.output, bs, sample_idx, order, arm, elapsed_us)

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
                append_summary(args.output, arm, bs, summaries[arm])

        if rank == 0:
            row = {
                "bs": bs,
                "abs_error": float(abs_error.item()),
                "overlap_abs_error": float(overlap_abs_error.item()),
                "overlap_normalized_error": float(overlap_normalized_error.item()),
                "calc_diff": diff,
                "normalized_error": float(normalized_error.item()),
                "fused_us": summaries["fused"]["median_us"],
            }
            for baseline in ("serial", "overlap"):
                arm = f"separate_{baseline}"
                if arm not in summaries:
                    continue
                baseline_us = summaries[arm]["median_us"]
                speedup = baseline_us / summaries["fused"]["median_us"]
                row[f"{arm}_us"] = baseline_us
                row[f"speedup_vs_{baseline}"] = speedup
                row[f"gain_pct_vs_{baseline}"] = 100.0 * (1.0 - 1.0 / speedup)
            if "native_routed_only" in summaries:
                row["native_routed_only_us"] = summaries["native_routed_only"]["median_us"]
                row["fused_over_native_routed_only"] = (
                    summaries["fused"]["median_us"]
                    / summaries["native_routed_only"]["median_us"]
                )
            print("BF16_SHARED_MEGA_MOE_RESULT " + json.dumps(row, sort_keys=True), flush=True)
            method["results"].append(row)
            if args.output:
                args.output.with_suffix(".json").write_text(json.dumps(method, indent=2) + "\n")

    dist.barrier(group=group)
    routed_buffer.destroy()
    fused_buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
