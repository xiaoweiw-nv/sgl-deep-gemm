#pragma once

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include <torch/python.h>

#include "../../jit/compiler.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/format.hpp"
#include "runtime_utils.hpp"

#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../heuristics/mega_moe.hpp"

namespace deep_gemm {

class SM100FP8FP4MegaMoERuntime final : public LaunchRuntime<SM100FP8FP4MegaMoERuntime> {
public:
    struct Args {
        // Templated arguments
        int num_max_tokens_per_rank;
        int hidden, intermediate_hidden;
        int num_experts, num_topk;
        int num_ranks;
        int num_producer_sms;
        float activation_clamp;
        bool fast_math;
        // Stream A0.1: enable FP4 (E2M1) activations from L1 epilogue.
        // Default false — keeps the FP8-acts baseline byte-identical.
        bool use_fp4_acts;
        // Stream A0.5: when set, run kind::mxf4 (K=64 dense) instead of
        // kind::mxf8f6f4 (K=32 with-padding) for both L1 and L2 mainloops.
        // Only honored when `use_fp4_acts` is also set.
        bool use_mxf4_kind;
        // Stream B (combine path): when set, the L2 epilogue writes FP8 E4M3
        // + per-(token,N=128) UE8M0 SF over NVLink instead of BF16. The
        // combine reduce dequantizes on the fly. Halves NVLink bytes/token
        // on the second a2a (kHidden + kHidden/128 vs kHidden*2).
        bool use_fp8_combine;
        bool weight_fp8;
        // Scheduler mode (env `DG_MEGA_DYNAMIC_SCHED`): 0 = static expert-wave
        // (default), 1 = stage-pool dynamic (FC1 pool / FC2+combine pool),
        // 2 = legacy interleaved dynamic (verbatim upstream 559d79f).
        int dynamic_sched_mode;
        // FC1 pool size in SMs for mode 1 (env `DG_MEGA_L1_SMS` or heuristic).
        int num_l1_pool_sms;
        // Debug-only mechanism trace (env `DG_MEGA_TRACE`).
        bool trace_enabled;
        MegaMoEConfig config;

        // Runtime arguments
        void* y;
        int* cumulative_local_expert_recv_stats;
        int num_tokens;
        layout::SymBuffer<> sym_buffer_ptrs;
        unsigned long long* trace_buf;

        // Tensormap
        CUtensorMap tensor_map_l1_acts;
        CUtensorMap tensor_map_l1_acts_sf;
        CUtensorMap tensor_map_l1_weights;
        CUtensorMap tensor_map_l1_weights_sf;
        CUtensorMap tensor_map_l1_output;
        CUtensorMap tensor_map_l2_acts;
        CUtensorMap tensor_map_l2_acts_sf;
        CUtensorMap tensor_map_l2_weights;
        CUtensorMap tensor_map_l2_weights_sf;

        // Launch configs
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_impl<
        {},
        {}, {},
        {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {}, {}, {},
        {}, {}, {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {}, {},
        {}
    >);
}};
)", args.num_max_tokens_per_rank,
    args.hidden, args.intermediate_hidden,
    args.num_experts, args.num_topk,
    args.config.num_experts_per_wave,
    args.config.block_m, args.config.block_n, args.config.block_k,
    args.config.store_block_m,
    args.config.sf_block_m, args.config.sf_block_n,
    args.config.num_ring_tokens,
    args.config.num_sf_ring_tokens,
    args.config.num_stages,
    args.config.num_combine_stages,
    args.config.num_bytes_per_pull,
    args.config.num_dispatch_threads, args.config.num_non_epilogue_threads, args.config.num_epilogue_threads,
    args.launch_args.grid_dim.first, args.num_producer_sms, args.num_ranks,
    to_string(args.activation_clamp),
    args.fast_math ? "true" : "false",
    args.use_fp4_acts ? "true" : "false",
    args.use_mxf4_kind ? "true" : "false",
    args.use_fp8_combine ? "true" : "false",
    args.weight_fp8 ? "true" : "false",
    args.config.streaming_combine ? "true" : "false",
    args.config.tma_l2_store ? "true" : "false",
    args.dynamic_sched_mode, args.num_l1_pool_sms,
    args.trace_enabled ? "true" : "false");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        // TODO: optimize `args` copy
        DG_CUDA_UNIFIED_CHECK(launch_kernel(kernel, config,
            args.y,
            args.cumulative_local_expert_recv_stats,
            args.num_tokens,
            args.sym_buffer_ptrs,
            args.tensor_map_l1_acts,
            args.tensor_map_l1_acts_sf,
            args.tensor_map_l1_weights,
            args.tensor_map_l1_weights_sf,
            args.tensor_map_l1_output,
            args.tensor_map_l2_acts,
            args.tensor_map_l2_acts_sf,
            args.tensor_map_l2_weights,
            args.tensor_map_l2_weights_sf,
            args.trace_buf
        ));
    }
};

// Debug-only mechanism-trace buffer (DG_MEGA_TRACE=1). Layout matches the
// kernel contract: [0]=cursor, [1]=capacity (events), [8..]=4xu64 per event.
// One lazily-allocated buffer per process; dumped and reset after every launch.
struct MegaTraceState {
    unsigned long long* buf = nullptr;
    unsigned long long capacity = 0;
};

static MegaTraceState& get_mega_trace_state() {
    static MegaTraceState state;
    return state;
}

static unsigned long long* prepare_mega_trace_buffer() {
    auto& state = get_mega_trace_state();
    const auto capacity = static_cast<unsigned long long>(
        get_env<int>("DG_MEGA_TRACE_EVENTS", 1 << 20));
    if (state.buf == nullptr) {
        const size_t bytes = (8 + capacity * 4) * sizeof(unsigned long long);
        DG_CUDA_RUNTIME_CHECK(cudaMalloc(&state.buf, bytes));
        state.capacity = capacity;
    }
    // Reset cursor and (re)write capacity
    const unsigned long long header[2] = {0ull, state.capacity};
    DG_CUDA_RUNTIME_CHECK(cudaMemcpy(state.buf, header, sizeof(header), cudaMemcpyHostToDevice));
    return state.buf;
}

static void dump_mega_trace_buffer(const int& rank_idx) {
    auto& state = get_mega_trace_state();
    if (state.buf == nullptr)
        return;
    // Debug-only: full-device sync is acceptable here
    DG_CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    unsigned long long header[2] = {0, 0};
    DG_CUDA_RUNTIME_CHECK(cudaMemcpy(header, state.buf, sizeof(header), cudaMemcpyDeviceToHost));
    const auto num_events = std::min(header[0], state.capacity);
    std::vector<unsigned long long> host_events(num_events * 4);
    if (num_events > 0) {
        DG_CUDA_RUNTIME_CHECK(cudaMemcpy(host_events.data(), state.buf + 8,
                                         num_events * 4 * sizeof(unsigned long long),
                                         cudaMemcpyDeviceToHost));
    }
    const auto path = get_env<std::string>(
        "DG_MEGA_TRACE_FILE", std::string("/tmp/dg_mega_trace_rank") + std::to_string(rank_idx) + ".bin");
    if (auto* f = std::fopen(path.c_str(), "ab")) {
        // Record header: magic, rank, claimed cursor, stored events
        const unsigned long long rec[4] = {0x4d454741545243ull /* 'MEGATRC' */,
                                           static_cast<unsigned long long>(rank_idx),
                                           header[0], num_events};
        std::fwrite(rec, sizeof(unsigned long long), 4, f);
        if (num_events > 0)
            std::fwrite(host_events.data(), sizeof(unsigned long long), num_events * 4, f);
        std::fclose(f);
    }
}

static void sm100_fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const std::optional<torch::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const bool& fast_math,
    const bool& use_fp4_acts = false,
    const bool& use_mxf4_kind = false,
    const bool& use_fp8_combine = false,
    const bool& weight_fp8 = false
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    // Stream A0.5 sanity: kind::mxf4 only accepts FP4 inputs.
    DG_HOST_ASSERT(not use_mxf4_kind or (use_fp4_acts and not weight_fp8));
    DG_HOST_ASSERT(not weight_fp8 or not use_fp4_acts);

    // Heuristics
    const auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        MmaKind::MXFP8FP4, use_fp4_acts, use_mxf4_kind, weight_fp8);

    // Make tensormap
    constexpr int kGranK = 32;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);
    // Stream A0.5: when `use_mxf4_kind` is on, BOTH L1 and L2 acts AND
    // weights TMA descriptors switch from `_ALIGN16B` (FP4 with-padding,
    // 8 data + 8 pad bytes per 16-byte atom) to `_ALIGN8B` (dense FP4,
    // 2 nibbles/byte). The smem byte stride per K-row halves accordingly,
    // and swizzle mode halves to match (128B → 64B). The gmem layout is
    // unchanged — the underlying `l1_acts` / `l1_weights` storage is still
    // packed FP4 nibbles; only how TMA expands them into smem changes.
    const bool fp4_unpacked = not use_mxf4_kind;
    const bool weights_fp4_unpacked = not weight_fp8 and not use_mxf4_kind;
    const int swizzle_acts = use_mxf4_kind ? config.swizzle_acts_mode / 2
                                           : config.swizzle_acts_mode;
    const int swizzle_weights = use_mxf4_kind ? config.swizzle_weights_mode / 2
                                              : config.swizzle_weights_mode;
    // Stream A0.0b: when `use_fp4_acts` is on, the L1 token pool buffer
    // (`l1_acts`) is already viewed as `kPackedFP4` (int8) by the symm-buffer
    // slice (see `csrc/apis/mega.hpp`), with shape `[num_pool_tokens, hidden/2]`
    // of packed E2M1 (low nibble = even col, high nibble = odd col).
    // `make_tma_2d_desc` then auto-selects `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`
    // via `aten_dtype_to_tensor_map_dtype` (runtime_utils.hpp:84-87) — or
    // `_ALIGN8B` under `use_mxf4_kind` (Stream A0.5).
    //
    // TMA descriptor: `gmem_inner_dim = hidden` U4 elements (the descriptor
    // reads `hidden/2` storage bytes per row); smem inner box has `config.block_k`
    // elements and swizzle follows the selected dense/with-padding FP4 mode.
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     hidden, config.num_ring_tokens,
                                                     config.block_k, config.load_block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     swizzle_acts, /*swizzle_base=*/0,
                                                     /*allow_tf32=*/false,
                                                     /*fp4_unpacked_smem=*/fp4_unpacked);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf,
                                                        config.num_sf_ring_tokens, hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim);
    const auto tensor_map_l1_weights = make_tma_2d_desc(l1_weights,
                                                        hidden, num_experts_per_rank * intermediate_hidden * 2,
                                                        config.block_k, config.load_block_n,
                                                        static_cast<int>(l1_weights.stride(-2)),
                                                        swizzle_weights, /*swizzle_base=*/0,
                                                        /*allow_tf32=*/false,
                                                        /*fp4_unpacked_smem=*/weights_fp4_unpacked);
    const auto tensor_map_l1_weights_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_weights_sf,
                                                           intermediate_hidden * 2, hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim);
    // NOTES: L1 output and L2 activations are essentially the same tensor.
    // Post-SwiGLU output has half the N width (`BLOCK_N / 2` per input tile),
    // so the swizzle mode is also halved (128 -> 64).
    //
    // Stream A0.2: when `use_fp4_acts` is on, the L1 epilogue emits packed
    // E2M1 (FP4) where each byte holds 2 elements. The kernel writes a
    // **dense canonical** smem layout (no swizzle XOR) — see the FP4 store
    // branch in `sm100_fp8_fp4_mega_moe.cuh`. To match, we build the L1
    // output TMA descriptor with `swizzle = 0`. The gmem result is the
    // canonical `[M, intermediate_hidden / 2]` packed FP4 layout, byte-
    // identical to what `kernels/fused_gemm_swiglu_fp4_quant_1cta` produces
    // (Stream A2). The L2 reader (built below) consumes this same canonical
    // layout via `_ALIGN16B`. The per-row gmem byte footprint halves
    // (`intermediate_hidden / 2` bytes vs `intermediate_hidden` for FP8);
    // outer stride in the underlying buffer is unchanged.
    const auto tensor_map_l1_output = use_fp4_acts
        ? make_tma_2d_desc(l2_acts,
                           intermediate_hidden / 2, config.num_ring_tokens,
                           config.block_n / 4, config.store_block_m,
                           static_cast<int>(l2_acts.stride(-2)),
                           /*swizzle_mode=*/0)
        : make_tma_2d_desc(l2_acts,
                           intermediate_hidden, config.num_ring_tokens,
                           config.block_n / 2, config.store_block_m,
                           static_cast<int>(l2_acts.stride(-2)),
                           config.swizzle_acts_mode / 2);
    // Stream A0.2: when FP4 acts on, L2 reads packed E2M1 via `_ALIGN16B`.
    // `make_tma_2d_desc` selects the descriptor dtype from the source
    // tensor's `scalar_type`; `l2_acts` is allocated as FP8 (1 byte/elem).
    // For the FP4 path we re-view the same byte buffer as `kPackedFP4` so
    // the descriptor dtype is `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`.
    //
    // gmem layout (FP4 path, set up by L1 epilogue):
    //   - per row: first `intermediate_hidden / 2` bytes are packed E2M1
    //     (low nibble = even col, high nibble = odd col — canonical MXFP4),
    //     remaining bytes in the row are stale FP8 from prior runs.
    //   - row stride: `l2_acts.stride(-2)` source bytes (= same as FP8
    //     because the buffer view's underlying allocation hasn't changed).
    //
    // TMA descriptor tells the hardware:
    //   - `gmem_inner_dim = intermediate_hidden` U4 elements (=
    //     `intermediate_hidden / 2` source bytes are read per row).
    //   - `gmem_outer_stride = stride(-2)` source bytes (the actual storage
    //     row pitch — leaves the unused tail of each FP8-sized row alone).
    //   - smem inner box = `BLOCK_K = 128` elements (= 64 source bytes per
    //     row, expands to 128 smem bytes after `_ALIGN16B` doubling); 128B
    //     swizzle aligns with the per-stage atom (same as B-side, which has
    //     used this layout for FP4 weights from day one).
    const auto tensor_map_l2_acts = use_fp4_acts
        ? make_tma_2d_desc(l2_acts.view(kPackedFP4),
                           intermediate_hidden, config.num_ring_tokens,
                           config.block_k, config.load_block_m,
                           static_cast<int>(l2_acts.stride(-2)),
                           swizzle_acts, /*swizzle_base=*/0,
                           /*allow_tf32=*/false,
                           /*fp4_unpacked_smem=*/fp4_unpacked)
        : make_tma_2d_desc(l2_acts,
                           intermediate_hidden, config.num_ring_tokens,
                           config.block_k, config.load_block_m,
                           static_cast<int>(l2_acts.stride(-2)),
                           config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf,
                                                        config.num_sf_ring_tokens, intermediate_hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim);
    const auto tensor_map_l2_weights = make_tma_2d_desc(l2_weights,
                                                        intermediate_hidden, num_experts_per_rank * hidden,
                                                        config.block_k, config.load_block_n,
                                                        static_cast<int>(l2_weights.stride(-2)),
                                                        swizzle_weights, /*swizzle_base=*/0,
                                                        /*allow_tf32=*/false,
                                                        /*fp4_unpacked_smem=*/weights_fp4_unpacked);
    const auto tensor_map_l2_weights_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_weights_sf,
                                                           hidden, intermediate_hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                        sf_smem_outer_dim);

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();

    // Launch
    const auto device_num_sms = device_runtime->get_num_sms();
    const bool use_target_batch_tuning =
        get_env<int>("DG_MEGA_AUTO_TUNE", 1) > 0 and weight_fp8 and
        num_ranks == 64 and num_experts == 512 and num_experts_per_rank == 8 and
        num_topk == 10 and hidden == 8192 and intermediate_hidden == 2048;
    int target_num_sms = device_num_sms, target_producer_sms = device_num_sms;
    if (use_target_batch_tuning) {
        switch (num_tokens) {
            case 1:   target_num_sms = 128; target_producer_sms = 1; break;
            case 4:   target_num_sms = 128; target_producer_sms = 1; break;
            case 8:   target_num_sms = 144; target_producer_sms = 4; break;
            case 16:  target_num_sms = 152; target_producer_sms = 8; break;
            case 24:
            case 32:  target_num_sms = 152; target_producer_sms = 16; break;
            case 64:
            case 128: target_num_sms = 128; target_producer_sms = 16; break;
            default:  break;
        }
    }
    const auto num_sms = get_env<int>("DG_MEGA_NUM_SMS", target_num_sms);
    DG_HOST_ASSERT(num_sms > 0 and num_sms <= device_num_sms and num_sms % 2 == 0);
    const auto num_producer_sms = get_env<int>(
        "DG_MEGA_PRODUCER_SMS", use_target_batch_tuning ? target_producer_sms : num_sms);
    DG_HOST_ASSERT(num_producer_sms > 0 and num_producer_sms <= num_sms);

    // Scheduler mode: 0 = static (default), 1 = stage-pool dynamic, 2 = legacy
    // interleaved dynamic (verbatim upstream 559d79f behavior)
    const int dynamic_sched_mode = get_env<int>("DG_MEGA_DYNAMIC_SCHED", 0);
    DG_HOST_ASSERT(dynamic_sched_mode >= 0 and dynamic_sched_mode <= 2);

    // FC1 pool size for mode 1. Default heuristic: split clusters proportional
    // to per-M-block K-block work (L1: kNumL1Clusters * (hidden/block_k);
    // L2: kNumL2Clusters * (intermediate/block_k)); for hidden 8192 /
    // intermediate 2048 this is 2:1 -> ~2/3 of SMs to FC1. Author's caveat:
    // do NOT assume more FC1 SMs is better — this is a starting point to sweep.
    int num_l1_pool_sms = 0;
    if (dynamic_sched_mode == 1) {
        DG_HOST_ASSERT(num_sms >= 4 and "Pool mode needs at least 4 SMs");
        // Cluster counts use BLOCK_N * 2 (2-CTA cluster spans two N blocks),
        // matching the scheduler's kNumL1Clusters/kNumL2Clusters formulas
        const long cluster_n = static_cast<long>(config.block_n) * 2;
        const long l1_work = (static_cast<long>(intermediate_hidden) * 2 / cluster_n) *
                             (hidden / config.block_k);
        const long l2_work = (static_cast<long>(hidden) / cluster_n) *
                             (intermediate_hidden / config.block_k);
        DG_HOST_ASSERT(l1_work > 0 and l2_work > 0);
        int derived = static_cast<int>(num_sms * l1_work / (l1_work + l2_work));
        derived = derived / 2 * 2;
        derived = std::max(2, std::min(derived, num_sms - 2));
        num_l1_pool_sms = get_env<int>("DG_MEGA_L1_SMS", derived);
        DG_HOST_ASSERT(num_l1_pool_sms >= 2 and num_l1_pool_sms % 2 == 0 and
                       num_l1_pool_sms < num_sms);
    }

    // Debug-only mechanism trace
    const bool trace_enabled = get_env<int>("DG_MEGA_TRACE", 0) > 0;
    unsigned long long* trace_buf = trace_enabled ? prepare_mega_trace_buffer() : nullptr;

    if (dynamic_sched_mode == 2) {
        // Legacy interleaved mode only. (Pool mode's FC1 run-ahead is bounded by
        // the l2 ring credits themselves; no live-frontier precondition.)
        // A ring smaller than the schedule's live L1->L2 frontier deadlocks:
        // dispatch cannot reuse a slot whose consumer is itself blocked behind
        // an unclaimed L1 task. The exact per-launch check runs in the kernel
        // (`DynamicMegaMoEScheduler::fetch_expert_recv_count`), because the
        // actual routed M-block count is only known after dispatch. Here we
        // only warn once if the CAP-level worst case exceeds the ring, since
        // real decode launches are usually far below the cap. Both bounds use
        // the EFFECTIVE launch SM count, not the physical device SM count.
        const int num_max_pool_tokens = layout::get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
        if (config.num_ring_tokens < num_max_pool_tokens) {
            const int num_ring_blocks = config.num_ring_tokens / config.block_m;
            const int num_worst_case_m_blocks =
                (num_max_pool_tokens + config.block_m - 1) / config.block_m;
            const int num_max_live_blocks = layout::get_num_max_live_pool_blocks(
                num_worst_case_m_blocks, num_sms, hidden, intermediate_hidden);
            if (num_ring_blocks < num_max_live_blocks) {
                static bool warned = false;
                if (not warned) {
                    warned = true;
                    printf("[DeepGEMM] Warning: DG_MEGA_DYNAMIC_SCHED ring (%d blocks) is below the "
                           "cap-level worst-case live frontier (%d blocks); launches whose routed "
                           "M-block count exceeds the ring's safe frontier will fail the in-kernel "
                           "assert. Enlarge the ring or reduce launch SMs for full-cap batches.\n",
                           num_ring_blocks, num_max_live_blocks);
                }
            }
        }
    }

    const SM100FP8FP4MegaMoERuntime::Args args = {
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .hidden = hidden, .intermediate_hidden = intermediate_hidden,
        .num_experts = num_experts, .num_topk = num_topk,
        .num_ranks = num_ranks,
        .num_producer_sms = num_producer_sms,
        .activation_clamp = activation_clamp,
        .fast_math = fast_math,
        .use_fp4_acts = use_fp4_acts,
        .use_mxf4_kind = use_mxf4_kind,
        .use_fp8_combine = use_fp8_combine,
        .weight_fp8 = weight_fp8,
        .dynamic_sched_mode = dynamic_sched_mode,
        .num_l1_pool_sms = num_l1_pool_sms,
        .trace_enabled = trace_enabled,
        .config = config,
        .y = y.data_ptr(),
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats_ptr,
        .num_tokens = num_tokens,
        .sym_buffer_ptrs = layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        .trace_buf = trace_buf,
        .tensor_map_l1_acts = tensor_map_l1_acts,
        .tensor_map_l1_acts_sf = tensor_map_l1_acts_sf,
        .tensor_map_l1_weights = tensor_map_l1_weights,
        .tensor_map_l1_weights_sf = tensor_map_l1_weights_sf,
        .tensor_map_l1_output = tensor_map_l1_output,
        .tensor_map_l2_acts = tensor_map_l2_acts,
        .tensor_map_l2_acts_sf = tensor_map_l2_acts_sf,
        .tensor_map_l2_weights = tensor_map_l2_weights,
        .tensor_map_l2_weights_sf = tensor_map_l2_weights_sf,
        .launch_args = LaunchArgs(num_sms,
                                  config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads,
                                  config.smem_size, 2)
    };

    const auto code = SM100FP8FP4MegaMoERuntime::generate(args);
    const auto runtime = compiler->build(
        weight_fp8 ? "sm100_fp8_fp8_mega_moe" : "sm100_fp8_fp4_mega_moe", code);
    SM100FP8FP4MegaMoERuntime::launch(runtime, args);

    // Debug-only: synchronize, dump and reset the mechanism trace
    if (trace_enabled)
        dump_mega_trace_buffer(rank_idx);
}

} // namespace deep_gemm
