#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_set>

#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/common/types.cuh>

#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "../../utils/system.hpp"
#include "sm100.hpp"

namespace deep_gemm {

struct MegaMoEConfig {
    // Block tiling
    int block_m, block_n, block_k;
    int load_block_m, load_block_n;
    int store_block_m;

    // SF block sizes (UTCCP 128-aligned)
    int sf_block_m, sf_block_n;

    // Ring capacity and SF ring token count
    int num_ring_tokens;
    int num_sf_ring_tokens;

    // Swizzle modes for TMA descriptors
    int swizzle_acts_mode, swizzle_weights_mode;

    // Number of experts to process per wave
    int num_experts_per_wave;

    // Pipeline stages and shared memory
    int num_stages, num_combine_stages, smem_size;

    // Thread layout
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;

    // Dispatch pull config
    int num_bytes_per_pull;

    // Overlap the cross-rank completion barrier with token combine reduction
    bool streaming_combine;

    // Repack L2 rows in shared memory and use one 256B remote TMA store per row
    bool tma_l2_store;

    friend std::ostream& operator << (std::ostream& os, const MegaMoEConfig& config) {
        os << "MegaMoEConfig("
           << "block_m=" << config.block_m << ", block_n=" << config.block_n << ", block_k=" << config.block_k
           << ", load_block_m=" << config.load_block_m << ", load_block_n=" << config.load_block_n
           << ", store_block_m=" << config.store_block_m
           << ", sf_block_m=" << config.sf_block_m << ", sf_block_n=" << config.sf_block_n
           << ", num_ring_tokens=" << config.num_ring_tokens
           << ", num_sf_ring_tokens=" << config.num_sf_ring_tokens
           << ", swizzle_acts_mode=" << config.swizzle_acts_mode << ", swizzle_weights_mode=" << config.swizzle_weights_mode
           << ", num_experts_per_wave=" << config.num_experts_per_wave
           << ", num_stages=" << config.num_stages
           << ", num_combine_stages=" << config.num_combine_stages
           << ", smem_size=" << config.smem_size
           << ", num_dispatch_threads=" << config.num_dispatch_threads
           << ", num_non_epilogue_threads=" << config.num_non_epilogue_threads
           << ", num_epilogue_threads=" << config.num_epilogue_threads
           << ", num_bytes_per_pull=" << config.num_bytes_per_pull
           << ", streaming_combine=" << config.streaming_combine
           << ", tma_l2_store=" << config.tma_l2_store << ")";
        return os;
    }
};

static MmaKind parse_mma_kind(const std::string& mma_type_str) {
    if (mma_type_str == "bf16xbf16")
        return MmaKind::BF16;
    DG_HOST_ASSERT(mma_type_str == "fp8xfp4" or mma_type_str == "fp8xfp8");
    return MmaKind::MXFP8FP4;
}

static int get_num_mma_elem_bytes(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::BF16 ? 2 : 1;
}

static bool is_mma_with_sf(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::MXFP8FP4;
}

static int get_num_wave_pool_tokens(
    const int& num_ranks, const int& num_topk, const int& num_max_tokens_per_rank, const int& num_experts_per_wave, const int& block_m) {
    DG_HOST_ASSERT(num_max_tokens_per_rank % block_m == 0);
    const auto num_tokens_from_all_ranks = num_max_tokens_per_rank * num_ranks;
    if (num_experts_per_wave == 1)
        return num_tokens_from_all_ranks;

    return std::min(
        // All tokens come to all local experts in the wave
        num_tokens_from_all_ranks * num_experts_per_wave,
        // All routed tokens come to this local wave, and each expert needs a padding
        math::align(num_tokens_from_all_ranks * num_topk + num_experts_per_wave * (block_m - 1), block_m)
    );
};

static std::tuple<int, int, int, int, int> get_block_config_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens,
    const MmaKind& mma_kind,
    const bool& use_mxf4_kind = false) {
    auto [cluster_size, block_m, store_block_m, block_k, num_epilogue_warpgroups] = [&]() -> std::tuple<int, int, int, int, int> {
        float num_expected_tokens_per_expert = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
        if (num_expected_tokens_per_expert <= 8.5) {
            // Really small token-per-expert (e.g. RL long-tail rollout), use larger BLOCK_K for less synchronization.
            // Under kind::mxf4, bump block_m so the dense FP4 A/B smem tiles remain comfortably aligned.
            return use_mxf4_kind ? std::tuple<int, int, int, int, int>{2, 32, 16, 128, 2}
                                 : std::tuple<int, int, int, int, int>{2, 16, 8, 256, 2};
        } else if (num_expected_tokens_per_expert <= 16.5) {
            // Small batch size, small EP, decoding, e.g. 6/384 experts, EP8, bsz 128
            return {2, 32, 16, 128, 2};
        } else if (num_expected_tokens_per_expert <= 32.5) {
            // Medium batch size, small EP, decoding, e.g. 6/384 experts, EP8, bsz 256
            return {2, 64, 32, 128, 1};
        } else if (num_expected_tokens_per_expert <= 64.5) {
            // Large batch size, small EP, decoding, e.g. 6/384 experts, EP8, bsz 512
            return {2, 96, 16, 128, 2};
        } else if (num_expected_tokens_per_expert <= 96.5) {
            // Medium batch size, Medium EP, decoding, e.g. 6/384 experts, EP16, bsz 256, or EP32, bsz128
            return {2, 128, 32, 128, 2};
        } else {
            // Prefill, or large EP decoding
            return {2, 192, 32, 128, 2};
        }
    }();
    const int block_m_override = get_env<int>("DG_MEGA_BLOCK_M", 0);
    const int store_block_m_override = get_env<int>("DG_MEGA_STORE_BLOCK_M", 0);
    const int epilogue_threads_override = get_env<int>("DG_MEGA_EPILOGUE_THREADS", 0);
    if (block_m_override > 0)
        block_m = block_m_override;
    if (store_block_m_override > 0)
        store_block_m = store_block_m_override;
    if (epilogue_threads_override > 0) {
        DG_HOST_ASSERT(epilogue_threads_override % 128 == 0);
        num_epilogue_warpgroups = epilogue_threads_override / 128;
    }
    block_k /= get_num_mma_elem_bytes(mma_kind);
    if (mma_kind == MmaKind::MXFP8FP4 and not use_mxf4_kind) {
        // K-major SM100 descriptors only support swizzles up to 128 bytes.
        // The non-MXF4 FP8/FP4 path stores both operands as 1 byte per K
        // element in smem, so a 256-element tile would require an illegal
        // 256-byte swizzle.
        block_k = std::min(block_k, 128);
    }
    const int block_k_override = get_env<int>("DG_MEGA_BLOCK_K", 0);
    if (block_k_override > 0)
        block_k = block_k_override;

    // Check whether our `block_m` lies in `kCandidateBlockM`
    DG_HOST_ASSERT(std::any_of(
        layout::kCandidateBlockM, layout::kCandidateBlockM + layout::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; })
    );
    DG_HOST_ASSERT(store_block_m > 0 and block_m % store_block_m == 0);
    DG_HOST_ASSERT(block_k > 0 and block_k % 128 == 0);
    DG_HOST_ASSERT(num_epilogue_warpgroups > 0);

    // Return configs
    return {cluster_size, block_m, store_block_m, block_k, num_epilogue_warpgroups * 128};
}

static int get_num_experts_per_wave_for_mega_moe(
    const int& num_experts_per_rank, const int& num_tokens, const int& num_topk,
    const int& intermediate_hidden, const int& block_m, const int& block_n, const int& num_sms,
    const int& num_ring_tokens, const int& num_max_tokens_per_rank, const int& num_ranks) {
    
    // Get max experts per wave limitation
    int num_max_experts_per_wave = num_experts_per_rank;
    while (num_max_experts_per_wave > 0 and
           get_num_wave_pool_tokens(num_ranks, num_topk, num_max_tokens_per_rank, num_max_experts_per_wave, block_m) > num_ring_tokens)
        num_max_experts_per_wave --;
    DG_HOST_ASSERT(num_max_experts_per_wave > 0 and "Buffer size is too small");

    // Reduce per-expert block count by this factor since uneven routing leaves some experts with fewer tokens
    constexpr int kImbalanceFactor = 2;

    // Count L1 blocks per expert assuming tokens are evenly spread across experts
    const float num_expected_tokens_per_expert = static_cast<float>(num_tokens * num_topk) / num_experts_per_rank;
    const int num_expected_m_blocks = std::max(ceil_div(static_cast<int>(std::ceil(num_expected_tokens_per_expert)), block_m), 1);
    const int num_l1_n_blocks = (2 * intermediate_hidden) / block_n;
    const int num_expected_l1_blocks_per_expert = num_expected_m_blocks * num_l1_n_blocks;

    // Pick the smallest value whose total blocks (after imbalance reduction) can keep all SMs busy
    int num_min_expected_experts_to_fill_sms = ceil_div(kImbalanceFactor * num_sms, num_expected_l1_blocks_per_expert);

    // Most experts don't have tokens, calculate all experts at once
    if (num_expected_tokens_per_expert < 1)
        num_min_expected_experts_to_fill_sms = num_experts_per_rank;

    // Ring capacity is the bottleneck
    if (num_min_expected_experts_to_fill_sms >= num_max_experts_per_wave)
        return num_max_experts_per_wave;

    // When each expert nearly fills all SMs, use the smallest wave to maximize L2 cache reuse
    if (num_expected_l1_blocks_per_expert >= num_sms) 
        return num_min_expected_experts_to_fill_sms;

    // Search to 2 * num_min_expected_experts_to_fill_sms for a value where the last partial
    // wave has as many experts as possible relative to a full wave
    const int num_sweep_max_experts_per_wave = std::min(num_max_experts_per_wave, num_min_expected_experts_to_fill_sms * 2);
    int best_num_experts_per_wave = num_min_expected_experts_to_fill_sms;
    float best_tail_ratio = -1.0f;
    for (int num_experts_per_wave = num_min_expected_experts_to_fill_sms; 
             num_experts_per_wave <= num_sweep_max_experts_per_wave; ++ num_experts_per_wave) {
        int remainder = num_experts_per_rank % num_experts_per_wave;
        float tail_ratio = (remainder == 0) ? 1.0f : static_cast<float>(remainder) / num_experts_per_wave;
        if (tail_ratio > best_tail_ratio) {
            best_tail_ratio = tail_ratio;
            best_num_experts_per_wave = num_experts_per_wave;
        }
    }
    return best_num_experts_per_wave;
}

static std::pair<int, int> get_pipeline_config_for_mega_moe(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k, 
    const int& num_bytes_per_pull, const int& store_block_m,
    const int& sf_block_m, const int& sf_block_n, const int& gran_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const int& num_combine_stages,
    const MmaKind& mma_kind,
    const bool& use_mxf4_kind = false) {
    constexpr int kSmemAlignment = 1024;
    constexpr int kNumEpilogueStages = 2;
    constexpr int kNumTMAStoreStages = 2;
    const int num_mma_elem_bytes = get_num_mma_elem_bytes(mma_kind);

    // Always multicast on A
    const int load_block_m = block_m / 2;

    // Dispatch region
    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int smem_send_buffers_size = align(
        static_cast<int>(layout::Buffer(layout::Data(num_bytes_per_pull), num_dispatch_warps, 1).get_num_bytes()),
        kSmemAlignment);
    const int smem_dispatch_size = smem_expert_count_size + smem_send_buffers_size;

    // C/D output region: max of L1 output staging and L2 BF16 staging.
    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m * (block_n / 2) * kNumTMAStoreStages * get_num_mma_elem_bytes(mma_kind);
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m * block_n * static_cast<int>(sizeof(nv_bfloat16));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    // Barriers (stage-independent): dispatch + tensor memory full/empty + combine
    // + 4 dynamic-scheduler task barriers (always present in SharedStorage)
    const int smem_barriers = (
        num_dispatch_warps + kNumEpilogueStages * 2 +
        num_epilogue_warps * num_combine_stages + 4) * 8;

    // Dynamic-scheduler task-info stream: 2 x 32B TaskInfo plus alignment slack
    const int smem_task_infos = 80;

    // Amax warp-pair reduction buffer for SwiGLU's cross-warp amax exchange.
    const int smem_amax_reduction = is_mma_with_sf(mma_kind) ?
        store_block_m * num_epilogue_warps * static_cast<int>(sizeof(float)) : 0;

    // Tensor memory pointer
    const int smem_tmem_ptr = 4;

    // SF is aligned to UTCCP 128-element granularity
    const int smem_sfa_per_stage = is_mma_with_sf(mma_kind) ? sf_block_m * (block_k / gran_k) : 0;
    const int smem_sfb_per_stage = is_mma_with_sf(mma_kind) ? sf_block_n * (block_k / gran_k) : 0;

    // Per-stage: A tile + B tile + optional SF tiles + full/empty barriers
    // Dense FP4 kind halves both A and B byte footprints in shared memory.
    const int smem_a_size_per_stage = use_mxf4_kind
        ? (load_block_m * block_k / 2)
        : (load_block_m * block_k * num_mma_elem_bytes);
    const int smem_b_size_per_stage = use_mxf4_kind
        ? (block_n * block_k / 2)
        : (block_n * block_k * num_mma_elem_bytes);
    const int smem_size_per_stage = smem_a_size_per_stage + smem_b_size_per_stage + smem_sfa_per_stage + smem_sfb_per_stage + 2 * 8;

    // Fixed total
    const int smem_fixed = smem_dispatch_size + smem_cd + smem_amax_reduction +
                           smem_task_infos + smem_barriers + smem_tmem_ptr;

    // Select maximum number of stages
    const int num_stages = (smem_capacity - smem_fixed) / smem_size_per_stage;
    DG_HOST_ASSERT(num_stages >= 2);

    return {num_stages, smem_fixed + num_stages * smem_size_per_stage};
}

static MegaMoEConfig get_mega_moe_config(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_ring_tokens,
    const int& num_sf_ring_tokens,
    const MmaKind& mma_kind,
    const bool& use_fp4_acts = false,
    const bool& use_mxf4_kind = false,
    const bool& weight_fp8 = false) {

    // Block config
    auto [cluster_size, block_m, store_block_m, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind, use_mxf4_kind);
    const bool use_target_batch_tuning =
        get_env<int>("DG_MEGA_AUTO_TUNE", 1) > 0 and weight_fp8 and
        num_ranks == 64 and num_experts == 512 and num_experts_per_rank == 8 and
        num_topk == 10 and hidden == 8192 and intermediate_hidden == 2048;
    if (use_target_batch_tuning) {
        int tuned_block_m = 0, tuned_block_k = 128, tuned_store_m = 0, tuned_epilogue_threads = 0;
        switch (num_tokens) {
            case 1:
            case 4:
            case 8:
                tuned_block_m = 16; tuned_block_k = 128; tuned_store_m = 8; tuned_epilogue_threads = 128; break;
            case 16:
                tuned_block_m = 32; tuned_store_m = 16; tuned_epilogue_threads = 128; break;
            case 24:
            case 32:
                tuned_block_m = 64; tuned_store_m = 32; tuned_epilogue_threads = 128; break;
            case 64:
                tuned_block_m = 96; tuned_store_m = 16; tuned_epilogue_threads = 256; break;
            case 128:
                tuned_block_m = 192; tuned_store_m = 32; tuned_epilogue_threads = 256; break;
            default:
                break;
        }
        if (tuned_block_m > 0) {
            if (get_env<int>("DG_MEGA_BLOCK_M", 0) == 0)
                block_m = tuned_block_m;
            if (get_env<int>("DG_MEGA_BLOCK_K", 0) == 0)
                block_k = tuned_block_k;
            if (get_env<int>("DG_MEGA_STORE_BLOCK_M", 0) == 0)
                store_block_m = tuned_store_m;
            if (get_env<int>("DG_MEGA_EPILOGUE_THREADS", 0) == 0)
                num_epilogue_threads = tuned_epilogue_threads;
        }
    }
    DG_HOST_ASSERT(std::any_of(
        layout::kCandidateBlockM, layout::kCandidateBlockM + layout::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; }));
    DG_HOST_ASSERT(store_block_m > 0 and block_m % store_block_m == 0);
    DG_HOST_ASSERT(block_k > 0 and block_k % 128 == 0);
    DG_HOST_ASSERT(not weight_fp8 or block_k == 128);
    DG_HOST_ASSERT(num_epilogue_threads > 0 and num_epilogue_threads % 128 == 0);
    const int block_n = 128;
    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const auto [sf_block_m, sf_block_n] = is_mma_with_sf(mma_kind) ?
        SM100ArchSpec::get_sf_uttcp_aligned_block_sizes(block_m, block_n, MmaKind::MXFP8FP4) : std::pair(0, 0);
    // NOTES: FP8 activations and FP4 weights (unpacked to 8-bit in smem) both use 128B swizzle
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;
    const int gran_k = 32;
    const int num_max_pool_tokens = layout::get_num_max_pool_tokens(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const bool use_full_pool_fp8_fp4_path =
        mma_kind == MmaKind::MXFP8FP4 and num_ring_tokens >= num_max_pool_tokens;

    // Waves: clamp by pool capacity
    // TODO: more delicated wave calculation for BF16
    const int num_sms = device_runtime->get_num_sms();
    int num_experts_per_wave = get_num_experts_per_wave_for_mega_moe(
        num_experts_per_rank, num_tokens, num_topk,
        intermediate_hidden, block_m, block_n, num_sms,
        num_ring_tokens, num_max_tokens_per_rank, num_ranks);
    const int experts_per_wave_override = get_env<int>("DG_MEGA_EXPERTS_PER_WAVE", 0);
    if (experts_per_wave_override > 0) {
        DG_HOST_ASSERT(experts_per_wave_override <= num_experts_per_rank);
        DG_HOST_ASSERT(get_num_wave_pool_tokens(
            num_ranks, num_topk, num_max_tokens_per_rank,
            experts_per_wave_override, block_m) <= num_ring_tokens);
        num_experts_per_wave = experts_per_wave_override;
    }

    // Thread layout
    const int num_dispatch_threads = get_env<int>("DG_MEGA_DISPATCH_THREADS", 128);
    DG_HOST_ASSERT(num_dispatch_threads > 0 and num_dispatch_threads % 128 == 0);
    const int num_non_epilogue_threads = 128;
    const int target_combine_stages =
        use_target_batch_tuning and num_tokens <= 32 ? 4 : 2;
    const int num_combine_stages = is_mma_with_sf(mma_kind) ?
        get_env<int>("DG_MEGA_COMBINE_STAGES", target_combine_stages) : 2;
    DG_HOST_ASSERT(num_combine_stages >= 2 and num_combine_stages <= 4);

    // Pull: divide token bytes by 2 until <= kPullThreshold
    constexpr int kPullThreshold = 4096;
    int num_bytes_per_pull = use_full_pool_fp8_fp4_path ?
        hidden * get_num_mma_elem_bytes(mma_kind) :
        (use_fp4_acts ? (hidden / 2) : hidden * get_num_mma_elem_bytes(mma_kind));
    while (not use_full_pool_fp8_fp4_path and num_bytes_per_pull > kPullThreshold) {
        DG_HOST_ASSERT(num_bytes_per_pull % 2 == 0);
        num_bytes_per_pull /= 2;
    }
    const int pull_bytes_override = get_env<int>(
        "DG_MEGA_PULL_BYTES", use_target_batch_tuning ? 8192 : 0);
    if (pull_bytes_override > 0) {
        DG_HOST_ASSERT(pull_bytes_override % 16 == 0);
        DG_HOST_ASSERT(hidden * get_num_mma_elem_bytes(mma_kind) % pull_bytes_override == 0);
        num_bytes_per_pull = pull_bytes_override;
    }
    const bool streaming_combine = get_env<int>("DG_MEGA_STREAMING_COMBINE", 0) > 0;
    const bool tma_l2_store = get_env<int>(
        "DG_MEGA_TMA_L2_STORE",
        use_target_batch_tuning and num_tokens == 128 ? 1 : 0) > 0;
    // Pipeline
    const auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe(
        SM100ArchSpec::smem_capacity,
        num_experts, hidden,
        block_m, block_n, block_k, num_bytes_per_pull, store_block_m,
        sf_block_m, sf_block_n, gran_k,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        num_combine_stages,
        mma_kind, use_mxf4_kind);

    const auto config = MegaMoEConfig {
        block_m, block_n, block_k,
        load_block_m, load_block_n, store_block_m,
        sf_block_m, sf_block_n,
        num_ring_tokens, is_mma_with_sf(mma_kind) ? num_sf_ring_tokens : 0,
        swizzle_acts_mode, swizzle_weights_mode,
        num_experts_per_wave,
        num_stages, num_combine_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        num_bytes_per_pull,
        streaming_combine,
        tma_l2_store
    };

    // Print configs for the first time
    if (get_env<int>("DG_JIT_DEBUG") or get_env<int>("DG_PRINT_CONFIGS")) {
        const auto key = fmt::format(
            "MegaMoEConfig(num_ranks={}, num_experts={}, hidden={}, intermediate_hidden={}, num_max_tokens_per_rank={}, num_tokens={}, num_topk={})",
            num_ranks, num_experts, hidden, intermediate_hidden, num_max_tokens_per_rank, num_tokens, num_topk);
        static std::unordered_set<std::string> printed;
        if (printed.count(key) == 0) {
            std::cout << key << ": " << config << std::endl;
            printed.insert(key);
        }
    }
    return config;
}

} // namespace deep_gemm
