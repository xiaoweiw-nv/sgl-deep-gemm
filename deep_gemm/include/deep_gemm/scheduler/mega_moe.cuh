#pragma once

#include <cutlass/arch/barrier.h>
#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::sched {

// Computation phase for the current block
// NOTES: fixed 32-bit underlying type — `TaskInfo` (16B-aligned, transferred via
// cluster `st.async`) stores it as its first member.
enum class BlockPhase : uint32_t {
    None = 0,
    Linear1 = 1,
    Linear2 = 2
};

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumExpertsPerWave,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumProducerSMs = kNumSMs,
          uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
          uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N,
          uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N,
          uint32_t kNumL1BlockKs = L1_SHAPE_K / BLOCK_K,
          uint32_t kNumL2BlockKs = L2_SHAPE_K / BLOCK_K,
          typename WorkspaceT = layout::Workspace>
struct MegaMoEScheduler {
    DG_STATIC_ASSERT(L1_SHAPE_N % BLOCK_N == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_N % BLOCK_N == 0, "Invalid shape");
    DG_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(kNumExpertsPerWave > 0 and kNumExpertsPerWave <= kNumExpertsPerRank, "Invalid wave config");
    DG_STATIC_ASSERT(kNumProducerSMs > 0 and kNumProducerSMs <= kNumSMs, "Invalid producer SM count");

    // NOTES: N block counts must be even so that 2 adjacent CTAs in a cluster
    // always land on the same m_block_idx with n_block_idx differing by 1
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    DG_STATIC_ASSERT(kNumL1BlockNs % 2 == 0, "L1 N block count must be even for 2-CTA cluster");
    DG_STATIC_ASSERT(kNumL2BlockNs % 2 == 0, "L2 N block count must be even for 2-CTA cluster");

    // Arrival counts
    const WorkspaceT& workspace;

    // Scheduler state
    BlockPhase next_phase = BlockPhase::Linear1;

    // Current expert and block indices
    uint32_t current_local_expert_idx = 0;
    uint32_t current_num_tokens = 0;
    uint32_t current_pool_block_offset = 0;
    uint32_t block_idx = 0;
    uint32_t m_block_idx = 0;
    uint32_t n_block_idx = 0;

    // Pre-cached per-expert token counts (filled during `for_each_block` init)
    // Layout: `stored_num_tokens_per_expert[i]` holds expert (i * 32 + lane_idx)'s count
    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};

    CUTLASS_DEVICE explicit MegaMoEScheduler(const WorkspaceT& workspace): workspace(workspace) {
        block_idx = blockIdx.x;
    }

    CUTLASS_DEVICE uint32_t get_wave_expert_end_idx() const {
        // Align up to wave boundary, clamped for the last partial wave
        const auto aligned = math::align(current_local_expert_idx + 1, kNumExpertsPerWave);
        return cute::min(aligned, kNumExpertsPerRank);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {
        uint32_t valid_value;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
        return ptx::exchange(valid_value, expert_idx % 32);
    }

    // Get pool block offset for a given expert index from a per-lane token count array
    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) {
        uint32_t num_blocks = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
        }
        return __reduce_add_sync(0xffffffff, num_blocks);
    }

    CUTLASS_DEVICE void advance_expert_idx() {
        current_pool_block_offset += get_current_num_m_blocks();
        current_local_expert_idx += 1;
        current_num_tokens = get_num_tokens(current_local_expert_idx);
    }

    CUTLASS_DEVICE void set_expert_idx(const uint32_t& expert_idx) {
        current_local_expert_idx = expert_idx;
        current_num_tokens = get_num_tokens(expert_idx);
        current_pool_block_offset = get_pool_block_offset(expert_idx);
    }

    CUTLASS_DEVICE uint32_t get_current_pool_block_offset() const {
        return current_pool_block_offset;
    }

    CUTLASS_DEVICE uint32_t get_current_num_m_blocks() const {
        return math::ceil_div(current_num_tokens, BLOCK_M);
    }

    template <bool kDoUMMAAligned = false>
    CUTLASS_DEVICE uint32_t get_valid_m() const {
        const auto m = cute::min(current_num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
        return kDoUMMAAligned ? math::align(m, 16u) : m;
    }

    CUTLASS_DEVICE bool fetch_next_l1_block() {
        const auto wave_end_expert_idx = get_wave_expert_end_idx();
        while (current_local_expert_idx < wave_end_expert_idx) {
            const auto num_m_blocks = get_current_num_m_blocks();
            m_block_idx = block_idx / kNumL1BlockNs;
            if (m_block_idx < num_m_blocks)
                return true;

            // Current expert is fully assigned, move to the next
            block_idx -= num_m_blocks * kNumL1BlockNs;
            advance_expert_idx();
        }
        return false;
    }

    CUTLASS_DEVICE bool fetch_next_l2_block() {
        const auto wave_end_expert_idx = get_wave_expert_end_idx();
        while (current_local_expert_idx < wave_end_expert_idx) {
            const auto num_m_blocks = get_current_num_m_blocks();
            if (block_idx < num_m_blocks * kNumL2BlockNs) {
                m_block_idx = block_idx / kNumL2BlockNs;
                return true;
            }

            // Current expert is fully assigned, move to the next
            block_idx -= num_m_blocks * kNumL2BlockNs;
            advance_expert_idx();
        }
        return false;
    }

    // Core state machine: assigns the next block
    CUTLASS_DEVICE cute::tuple<BlockPhase, uint32_t, uint32_t, uint32_t> get_next_block() {
        while (true) {
            if (current_local_expert_idx >= kNumExpertsPerRank)
                break;

            if (next_phase == BlockPhase::Linear1) {
                if (fetch_next_l1_block()) {
                    // Found a new L1 block
                    n_block_idx = block_idx - m_block_idx * kNumL1BlockNs;
                    // Jump to next block
                    block_idx += kNumSMs;
                    return {BlockPhase::Linear1, current_local_expert_idx, m_block_idx, n_block_idx};
                } else {
                    // L1 for the current wave is complete, transition to L2
                    next_phase = BlockPhase::Linear2;
                    set_expert_idx(math::align<uint32_t, false>(current_local_expert_idx - 1, kNumExpertsPerWave));
                }
            } else {
                if (fetch_next_l2_block()) {
                    // Found a new L2 block
                    n_block_idx = block_idx - m_block_idx * kNumL2BlockNs;
                    // Jump to next block
                    block_idx += kNumSMs;
                    return {BlockPhase::Linear2, current_local_expert_idx, m_block_idx, n_block_idx};
                } else {
                    // Move to L1 of the next wave
                    next_phase = BlockPhase::Linear1;
                }
            }
        }

        // All waves and experts are fully processed
        return {BlockPhase::None, 0, 0, 0};
    }

    CUTLASS_DEVICE void fetch_expert_recv_count() {
        // NOTES: each lane caches experts at indices (i * 32 + lane_idx)
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + ptx::get_lane_idx();
            uint64_t value = 0;
            if (expert_idx < kNumExpertsPerRank) {
                do {
                    value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                } while (static_cast<uint32_t>(value >> 32) != kNumProducerSMs * kNumRanks);
            }
            stored_num_tokens_per_expert[i] = static_cast<uint32_t>(value);
        }
        __syncwarp();
    }

    // Static schedule reconstructs identical block order per role; nothing to release.
    // Kept so role loops can call `release_task_info()` unconditionally under both schedulers.
    CUTLASS_DEVICE void release_task_info() const {}

    template <typename Func>
    CUTLASS_DEVICE void for_each_block(Func&& func) {
        // Wait for all expert counters to be finalized
        fetch_expert_recv_count();

        // Initialize current expert with 0
        set_expert_idx(0);

        // Iterate over all blocks
        // TODO: add swizzle within expert waves for better L2 cache utilization
        while (true) {
            CUTE_TIE_DECL(get_next_block(), block_phase, current_local_expert_idx, m_block_idx, n_block_idx);
            if (block_phase == BlockPhase::None)
                break;

            func(block_phase, current_local_expert_idx,
                 block_phase == BlockPhase::Linear2 ? kNumL2BlockKs : kNumL1BlockKs,
                 m_block_idx, n_block_idx);
        }
    }
};

// ====== Dynamic task-stream scheduler (ported from upstream DeepGEMM 559d79f) ======
// One scheduler warp claims routed L1/L2 tasks from global atomic counters after a
// deadlock-safe Linear1 warmup, then publishes a single `TaskInfo` stream through a
// two-stage cluster-barrier pipeline. Every role (A/SFA loader, B/SFB loader, UMMA,
// epilogue) consumes the identical dynamic order. Differences vs upstream:
//   - the expert-count wait keeps the local producer-SM contract
//     (`kNumProducerSMs * kNumRanks`, not `kNumSMs * kNumRanks`);
//   - shared-expert phases are excluded (kernel has no shared-expert fusion);
//   - a `for_each_block` adapter and the static scheduler's accessor surface are
//     provided so the four role loops stay shape-compatible with both schedulers.
//
// The warmup-wave / live-frontier ring estimators live in `layout/mega_moe.cuh`
// (`layout::get_num_l1_warmup_waves` / `layout::get_num_max_live_pool_blocks`) so
// the host heuristics and the in-kernel assert share one implementation.

// Task descriptor published by the scheduler warp and consumed by every role.
struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t local_expert_idx;
    uint32_t m_block_idx;
    uint32_t n_cluster_idx;
    uint32_t pool_block_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;

    CUTLASS_HOST_DEVICE
    TaskInfo(): TaskInfo(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0) {}

    CUTLASS_HOST_DEVICE
    TaskInfo(const BlockPhase& block_phase,
             const uint32_t& local_expert_idx,
             const uint32_t& m_block_idx,
             const uint32_t& n_cluster_idx,
             const uint32_t& pool_block_idx,
             const uint32_t& valid_m,
             const uint32_t& shape_n,
             const uint32_t& shape_k):
        block_phase(block_phase),
        local_expert_idx(local_expert_idx),
        m_block_idx(m_block_idx),
        n_cluster_idx(n_cluster_idx),
        pool_block_idx(pool_block_idx),
        valid_m(valid_m), shape_n(shape_n), shape_k(shape_k) {}

    CUTLASS_DEVICE
    uint32_t is_valid() const {
        return (block_phase != BlockPhase::None);
    }

    CUTLASS_DEVICE
    uint32_t get_umma_aligned_valid_m() const {
        return math::align(valid_m, 16u);
    }
};

DG_STATIC_ASSERT(sizeof(TaskInfo) % 16 == 0, "Invalid TaskInfo layout");

#if defined(__CUDACC__) or defined(__CLION_IDE__)

// kSchedMode semantics:
//   1 = STAGE-POOL mode (corrected design): CTA-pairs (clusters) with
//       cluster_idx < kNumL1PoolClusters form the FC1 pool and claim ONLY Linear1
//       tasks; the remaining clusters form the FC2/combine pool and claim ONLY
//       Linear2 tasks. Each pool claims dynamically within itself from the global
//       counters. No warmup, no alternation: FC1<->FC2 backpressure is carried
//       entirely by the bounded l2 token-ring credits (l2_full/l2_empty), and the
//       L2 claim gate on the global l1_task_count keeps L2 claims ordered behind
//       L1 claims. Deadlock-freedom: every generation-g ring-credit wait grounds
//       inductively in generation 0 (which waits on nothing) as long as both
//       pools are non-empty — asserted at instantiation.
//   2 = LEGACY interleaved mode (verbatim upstream 559d79f behavior): L1 warmup
//       then strict 1:1 L1/L2 alternation per CTA-pair.
template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumProducerSMs,
          uint32_t kNumRingBlocks,
          uint32_t kSchedMode = 2,
          uint32_t kNumL1PoolClusters = 0,
          uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
          uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N,
          uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N,
          uint32_t kNumL1BlockKs = L1_SHAPE_K / BLOCK_K,
          uint32_t kNumL2BlockKs = L2_SHAPE_K / BLOCK_K,
          uint32_t kNumL1Clusters = kNumL1BlockNs / 2,
          uint32_t kNumL2Clusters = kNumL2BlockNs / 2,
          typename WorkspaceT = layout::Workspace>
struct DynamicMegaMoEScheduler {
    DG_STATIC_ASSERT(kSchedMode == 1 or kSchedMode == 2, "Invalid scheduler mode");
    // Pool mode requires both pools non-empty (see deadlock note above)
    DG_STATIC_ASSERT(kSchedMode != 1 or
                     (kNumL1PoolClusters > 0 and kNumL1PoolClusters < kNumSMs / 2),
                     "Pool mode requires 0 < kNumL1PoolClusters < num clusters");
    DG_STATIC_ASSERT(L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(kNumProducerSMs > 0 and kNumProducerSMs <= kNumSMs, "Invalid producer SM count");
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    DG_STATIC_ASSERT(kNumRingBlocks > 0, "Invalid ring buffer config");
    // The layout ring estimators hardcode a MegaMoE BLOCK_N of 128; keep them coupled.
    DG_STATIC_ASSERT(BLOCK_N == 128, "Ring estimators assume BLOCK_N == 128");

    using task_info_t = TaskInfo;

    // Workspace
    const WorkspaceT& workspace;

    // Scheduler pipeline state
    static constexpr uint32_t kNumScheduleStages = 2;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t sched_stage_idx = 0;
    uint32_t sched_phase = 0;
    Barrier* task_info_full_barriers = nullptr;
    Barrier* task_info_empty_barriers = nullptr;
    task_info_t* task_infos = nullptr;

    // Debug-only mechanism trace buffer (same contract as the kernel's
    // trace_event: [0]=cursor, [1]=capacity, events at [8..], 4 x u64).
    // nullptr when tracing is disabled; only the claim-gate spin records.
    unsigned long long* trace_buf = nullptr;

    CUTLASS_DEVICE void trace_gate_event(const uint32_t& event, const uint32_t& task_id,
                                         const unsigned long long& aux) const {
        if (trace_buf != nullptr and ptx::get_lane_idx() == 0) {
            const unsigned long long cap = trace_buf[1];
            const auto slot = atomicAdd(trace_buf, 1ull);
            if (slot < cap) {
                auto e = trace_buf + 8 + slot * 4;
                e[0] = static_cast<unsigned long long>(clock64());
                e[1] = (static_cast<unsigned long long>(blockIdx.x) << 32) |
                       (3ull /*stage=sched*/ << 8) | event;
                e[2] = static_cast<unsigned long long>(task_id) << 32;
                e[3] = aux;
            }
        }
    }

    // Consumer-side view of the current task (for the `for_each_block` adapter)
    task_info_t current_task;

    // Pre-cached per-expert token counts.
    // Layout: `stored_num_tokens_per_expert[i]` holds expert (i * 32 + lane_idx)'s count.
    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};
    uint32_t num_total_m_blocks = 0;

    // Per-scheduler warmup waves; all CTA-pair schedulers together form one global wave.
    static constexpr uint32_t kNumSchedL1WavesDone = 0xffffffffu;
    uint32_t num_sched_l1_waves = 0;

    CUTLASS_DEVICE explicit DynamicMegaMoEScheduler(const WorkspaceT& workspace):
        workspace(workspace) {}

    CUTLASS_DEVICE DynamicMegaMoEScheduler(const WorkspaceT& workspace,
                                           Barrier* task_info_full_barriers,
                                           Barrier* task_info_empty_barriers,
                                           task_info_t* task_infos):
        workspace(workspace),
        task_info_full_barriers(task_info_full_barriers),
        task_info_empty_barriers(task_info_empty_barriers),
        task_infos(task_infos) {}

    CUTLASS_DEVICE void advance_sched_pipeline() {
        DG_STATIC_ASSERT(kNumScheduleStages == 2, "Invalid stages");
        sched_stage_idx ^= 1;
        sched_phase ^= sched_stage_idx == 0;
    }

    // Consumer side: wait for the next published task
    CUTLASS_DEVICE bool get_next_task(task_info_t& task_info) {
        task_info_full_barriers[sched_stage_idx].wait(sched_phase);
        task_info = task_infos[sched_stage_idx];
        advance_sched_pipeline();
        return task_info.is_valid();
    }

    // Consumer side: release the previously consumed schedule slot.
    // Must be called by exactly the threads counted in the empty-barrier init.
    CUTLASS_DEVICE void release_task_info() const {
        task_info_empty_barriers[sched_stage_idx ^ 1].arrive(0u);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
        return ptx::exchange(valid_value, expert_idx % 32);
    }

    // Get pool block offset for a given expert index from a per-lane token count array.
    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) const {
        uint32_t num_blocks = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
        }
        return __reduce_add_sync(0xffffffff, num_blocks);
    }

    CUTLASS_DEVICE uint32_t get_num_total_pool_blocks() const {
        return get_pool_block_offset(kNumExpertsPerRank);
    }

    // Accessor parity with the static scheduler: pool block offset of the
    // current task's expert (consumers add `m_block_idx` back).
    CUTLASS_DEVICE uint32_t get_current_pool_block_offset() const {
        return current_task.pool_block_idx - current_task.m_block_idx;
    }

    template <bool kDoUMMAAligned = false>
    CUTLASS_DEVICE uint32_t get_valid_m() const {
        return kDoUMMAAligned ? current_task.get_umma_aligned_valid_m() : current_task.valid_m;
    }

    CUTLASS_DEVICE void fetch_expert_recv_count() {
        // NOTES: each lane caches experts at indices (i * 32 + lane_idx)
        // NOTES: unlike upstream, only producer SMs contribute per-SM completion
        // signals, so the completion target is `kNumProducerSMs * kNumRanks`
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + ptx::get_lane_idx();
            uint64_t value = 0;
            if (expert_idx < kNumExpertsPerRank) {
                do {
                    value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                } while (static_cast<uint32_t>(value >> 32) != kNumProducerSMs * kNumRanks);
            }
            stored_num_tokens_per_expert[i] = static_cast<uint32_t>(value);
        }
        __syncwarp();
    }

    // Scheduler-warp-only schedule initialization (kept out of
    // `fetch_expert_recv_count` so dispatch warps, which only need the token
    // counts, do not pay for the warmup math or the ring assert).
    CUTLASS_DEVICE void init_schedule() {
        num_total_m_blocks = get_num_total_pool_blocks();
        if constexpr (kSchedMode == 1) {
            // Pool mode needs no warmup schedule and no live-frontier ring bound:
            // FC1's run-ahead is bounded by the l2 ring credits themselves, and
            // every credit wait grounds inductively in generation 0 while the
            // FC2 pool progresses independently.
            return;
        }
        const uint32_t num_total_l1_tasks = num_total_m_blocks * kNumL1Clusters;
        const uint32_t num_total_l1_waves = math::ceil_div(num_total_l1_tasks, kNumSMs / 2);
        const uint32_t min_l1_warmup_waves = layout::get_num_l1_warmup_waves(
            num_total_m_blocks, kNumSMs / 2, kNumL1Clusters, kNumL2Clusters);
        num_sched_l1_waves = cute::min<uint32_t>(min_l1_warmup_waves, num_total_l1_waves);

        // The ring must cover this launch's worst-case live L1->L2 frontier,
        // otherwise dispatch/consumer ring reuse can deadlock against the
        // dynamic claim order. Exact per-launch check (uses actual routed
        // M-block count and the effective launch SM count); the host side
        // only warns on the cap-level bound.
        DG_DEVICE_ASSERT(num_total_m_blocks <= kNumRingBlocks or
                         static_cast<int>(kNumRingBlocks) >= layout::get_num_max_live_pool_blocks(
                             static_cast<int>(num_total_m_blocks), kNumSMs, L1_SHAPE_K, L2_SHAPE_K));
    }

    CUTLASS_DEVICE task_info_t create_task(const BlockPhase& block_phase,
                                           const uint32_t& task_idx,
                                           const uint32_t& num_clusters,
                                           const uint32_t& shape_n,
                                           const uint32_t& shape_k) const {
        const uint32_t lane_idx = ptx::get_lane_idx();
        const uint32_t m_block_idx = task_idx / num_clusters;
        const uint32_t n_cluster_idx = task_idx % num_clusters;

        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);
        uint32_t block_offset = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            // Reduce whether task fall in the expert
            const uint32_t expert_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const uint32_t inclusive_num_m_blocks = math::warp_inclusive_sum(num_m_blocks, lane_idx);
            const uint32_t lane_pool_block_offset = block_offset + inclusive_num_m_blocks - num_m_blocks;
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            // Exchange the expert info
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;
                const uint32_t owner_valid_m = cute::min(num_tokens - owner_m_block_idx * BLOCK_M, BLOCK_M);
                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
            }
            block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
        }
        return result;
    }

    static CUTLASS_DEVICE uint32_t get_next_task_idx(const uint32_t* global_task_count_ptr) {
        uint32_t result = 0;
        if (cute::elect_one_sync())
            result = ptx::atomic_add(global_task_count_ptr, 1u);
        return ptx::exchange(result, 0);
    }

    // Pool-mode claim loops: each pool claims only its own stage's tasks.
    CUTLASS_DEVICE task_info_t get_next_l1_pool_task() {
        const uint32_t l1_task_idx = get_next_task_idx(workspace.get_l1_task_count_ptr());
        if (l1_task_idx >= num_total_m_blocks * kNumL1Clusters)
            return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
        return create_task(BlockPhase::Linear1, l1_task_idx, kNumL1Clusters, L1_SHAPE_N, L1_SHAPE_K);
    }

    CUTLASS_DEVICE task_info_t get_next_l2_pool_task() {
        const uint32_t l2_task_idx = get_next_task_idx(workspace.get_l2_task_count_ptr());
        if (l2_task_idx >= num_total_m_blocks * kNumL2Clusters)
            return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
        auto task_info = create_task(BlockPhase::Linear2, l2_task_idx, kNumL2Clusters, L2_SHAPE_N, L2_SHAPE_K);

        // Wait until all required L1 tasks are CLAIMED (the FC1 pool advances this
        // monotonically; data readiness is separately enforced by the l2_full wait)
        const auto num_required_l1_tasks = (task_info.pool_block_idx + 1) * kNumL1Clusters;
        const auto observed = ptx::ld_volatile(workspace.get_l1_task_count_ptr());
        const bool did_stall = observed < num_required_l1_tasks;
        if (did_stall)
            trace_gate_event(/*stall_begin*/ 2u, task_info.pool_block_idx,
                             (static_cast<unsigned long long>(observed) << 32) | num_required_l1_tasks);
        while (ptx::ld_volatile(workspace.get_l1_task_count_ptr()) < num_required_l1_tasks) {}
        if (did_stall)
            trace_gate_event(/*stall_end*/ 3u, task_info.pool_block_idx, num_required_l1_tasks);
        return task_info;
    }

    // Scheduler side: claim the next routed task from the global counters
    CUTLASS_DEVICE task_info_t get_next_task() {
        if constexpr (kSchedMode == 1) {
            const bool is_l1_pool = (blockIdx.x / 2) < kNumL1PoolClusters;
            return is_l1_pool ? get_next_l1_pool_task() : get_next_l2_pool_task();
        }
        while (true) {
            if (num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves) {
                // One local L1 task per scheduler; globally this is one CTA-pair wave.
                -- num_sched_l1_waves;

                // No more L1 tasks
                const uint32_t l1_task_idx = get_next_task_idx(workspace.get_l1_task_count_ptr());
                if (l1_task_idx >= num_total_m_blocks * kNumL1Clusters) {
                    num_sched_l1_waves = kNumSchedL1WavesDone;
                    continue;
                }

                // Create task
                return create_task(BlockPhase::Linear1, l1_task_idx, kNumL1Clusters, L1_SHAPE_N, L1_SHAPE_K);
            } else {
                const uint32_t l2_task_idx = get_next_task_idx(workspace.get_l2_task_count_ptr());
                if (l2_task_idx >= num_total_m_blocks * kNumL2Clusters)
                    break;

                // The next task should be L1
                if (num_sched_l1_waves != kNumSchedL1WavesDone)
                    num_sched_l1_waves = 1;

                // Create task
                auto task_info = create_task(BlockPhase::Linear2, l2_task_idx, kNumL2Clusters, L2_SHAPE_N, L2_SHAPE_K);

                // Wait until all required L1 tasks are fetched
                const auto num_required_l1_tasks = (task_info.pool_block_idx + 1) * kNumL1Clusters;
                while (ptx::ld_volatile(workspace.get_l1_task_count_ptr()) < num_required_l1_tasks) {}
                return task_info;
            }
        }
        return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
    }

    CUTLASS_DEVICE void publish_task(const task_info_t& task_info, const uint32_t& lane_idx) {
        if (lane_idx < 2) {
            task_info_full_barriers[sched_stage_idx].arrive_and_expect_tx(sizeof(task_info_t), lane_idx);
            ptx::st_async_cluster(
                task_infos + sched_stage_idx, task_info,
                lane_idx, task_info_full_barriers[sched_stage_idx]
            );
        }
        __syncwarp();
        advance_sched_pipeline();
    }

    // Scheduler warp entry (leader CTA only)
    // NOTES: `num_tokens` is unused without shared-expert phases; kept for
    // upstream signature parity.
    CUTLASS_DEVICE void mainloop([[maybe_unused]] const uint32_t& num_tokens) {
        const auto lane_idx = ptx::get_lane_idx();

        // Wait dispatch's results, then derive warmup waves and validate the ring
        fetch_expert_recv_count();
        init_schedule();

        // Generate routed tasks. Keep the wait -> claim -> publish ordering:
        // `get_next_task()` advances global task counters and must not run before the
        // schedule slot is released by consumers.
        task_info_t task_info;
        do {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            task_info = get_next_task();
            if (task_info.is_valid()) publish_task(task_info, lane_idx);
        } while (task_info.is_valid());

        // Sentinel.
        task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
        publish_task(task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0), lane_idx);
    }

    // Consumer adapter: same shape as the static scheduler's `for_each_block`, so
    // role loops work unchanged under either scheduler. The callback additionally
    // relies on `get_current_pool_block_offset()` / `get_valid_m()` accessor parity.
    template <typename Func>
    CUTLASS_DEVICE void for_each_block(Func&& func) {
        const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
        while (get_next_task(current_task)) {
            const uint32_t n_block_idx = current_task.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            func(current_task.block_phase, current_task.local_expert_idx,
                 current_task.block_phase == BlockPhase::Linear2 ? kNumL2BlockKs : kNumL1BlockKs,
                 current_task.m_block_idx, n_block_idx);
        }
    }
};

#endif

} // namespace deep_gemm::sched
