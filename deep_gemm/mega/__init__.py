import os

import torch
import types
import warnings
from typing import Tuple, Optional, Union
from ..utils.math import align

# noinspection PyBroadException
try:
    # noinspection PyProtectedMember
    import torch.distributed._symmetric_memory as symm_mem
    import torch.distributed as dist
except Exception as exception:
    print(f'Failed to load mega kernels, please check your PyTorch version: {exception}')

from .. import _C

_MAX_CANDIDATE_BLOCK_M = 192


class SymmBuffer:
    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_ring_tokens: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str = 'swiglu'):
        assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_ring_tokens = num_ring_tokens
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        if self.mma_type == 'fp8xfp8' and os.environ.get('DG_USE_FP4_ACTS', '0') != '0':
            raise AssertionError('DG_USE_FP4_ACTS is not supported with fp8xfp8 MegaMoE')

        # Allocate a symmetric buffer
        if num_shared_experts:
            assert mma_type in ('fp8xfp8', 'fp8xfp4')
            assert os.environ.get('DG_USE_FP4_ACTS', '0') == '0', (
                'BF16-shared MegaMoE requires MXFP8 routed activations')
            # W4 and W8 routed weights are external to the symmetric buffer.
            # TMA expands packed W4 into the same one-byte K=128 smem stages,
            # so both formats intentionally share this activation/SF layout.
            num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_fp8_shared_mega_moe(
                group.size(), num_experts, num_max_tokens_per_rank, num_topk,
                hidden, intermediate_hidden, num_ring_tokens, num_shared_experts)
        else:
            num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
                group.size(), num_experts,
                num_max_tokens_per_rank, num_topk,
                hidden, intermediate_hidden,
                mma_type, activation,
                num_ring_tokens
            )
        allocator = torch if group.size() == 1 else symm_mem
        self.buffer = allocator.empty(num_bytes, dtype=torch.int8, device='cuda')
        self.handle = (
            types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
            if group.size() == 1
            else symm_mem.rendezvous(self.buffer, group=group)
        )
        self.buffer.zero_()
        self.group.barrier()
        torch.cuda.synchronize()

        # Create input buffer views (as torch tensors, not tvm-ffi tensors).
        views = tuple(map(torch.from_dlpack, slice_input_buffers(self.buffer)))
        if num_shared_experts:
            (self.x, self.x_sf, self.topk_idx, self.topk_weights,
             self.shared_l1_acts, self.shared_l1_acts_sf,
             self.shared_l2_acts, self.shared_l2_acts_sf,
             self.l1_acts, self.l1_acts_sf,
             self.l2_acts, self.l2_acts_sf) = views
        else:
            (self.x, self.x_sf, self.topk_idx, self.topk_weights,
             self.l1_acts, self.l1_acts_sf,
             self.l2_acts, self.l2_acts_sf) = views
            self.shared_l1_acts = self.shared_l1_acts_sf = None
            self.shared_l2_acts = self.shared_l2_acts_sf = None

        # TVM-FFI exports x/L1/L2 through DLPack as int8 byte views because
        # float8 is not portable across all supported DLPack consumers. Restore
        # the semantic dtype here so copy_ performs a byte-preserving FP8 copy
        # instead of a numeric float8-to-int8 conversion.
        if mma_type == 'bf16xbf16':
            activation_dtype = torch.bfloat16
        elif os.environ.get('DG_USE_FP4_ACTS', '0') != '0':
            activation_dtype = torch.int8
        else:
            activation_dtype = torch.float8_e4m3fn
        self.x = self.x.view(activation_dtype)
        self.l1_acts = self.l1_acts.view(activation_dtype)
        self.l2_acts = self.l2_acts.view(activation_dtype)
        if num_shared_experts:
            self.shared_l1_acts = self.shared_l1_acts.view(torch.float8_e4m3fn)
            self.shared_l2_acts = self.shared_l2_acts.view(torch.float8_e4m3fn)

    def get_bf16_shared_l2_acts(self) -> torch.Tensor:
        """Return the source-local BF16 shared-expert intermediate scratch."""
        assert self.num_shared_experts == 1
        scratch = getattr(self, '_bf16_shared_l2_acts', None)
        expected_shape = (self.num_max_tokens_per_rank, self.intermediate_hidden)
        if scratch is None or scratch.shape != expected_shape:
            scratch = torch.empty(expected_shape, dtype=torch.bfloat16, device=self.buffer.device)
            self._bf16_shared_l2_acts = scratch
        return scratch

    def destroy(self):
        self._bf16_shared_l2_acts = None
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = None
        self.x_sf = None


def get_symm_buffer_for_mega_moe(group: dist.ProcessGroup,
                                 num_experts: int,
                                 num_max_tokens_per_rank: int, num_topk: int,
                                 hidden: int, intermediate_hidden: int,
                                 use_fp8_dispatch: Union[bool, None] = None,
                                 mma_type: str = 'fp8xfp4',
                                 activation: str = 'swiglu',
                                 num_shared_experts: int = 0) -> SymmBuffer:
    # Align token count
    num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())

    # To save buffer size, we enable ring buffer
    # TODO: move the wave concept into kernel and dynamically schedule
    # TODO: currently decoding may consume more memory than prefill
    # TODO: finer-grained wave
    num_min_ring_tokens, num_max_ring_tokens = \
        _C.get_ring_limit_for_mega_moe(num_max_tokens_per_rank, num_experts // group.size(), num_topk, group.size())
    if num_max_tokens_per_rank >= 6144:
        # We assume must be prefill (decode cannot have such size)
        # Use the full-pool capacity so prefill keeps the tuned non-wrapping
        # access pattern from the original MegaMoE implementation.
        num_experts_per_rank = num_experts // group.size()
        num_max_recv_tokens = group.size() * num_max_tokens_per_rank
        num_max_experts_per_token = min(num_topk, num_experts_per_rank)
        num_ring_tokens = align(
            num_max_recv_tokens * num_max_experts_per_token +
            num_experts_per_rank * (_MAX_CANDIDATE_BLOCK_M - 1),
            _C.get_token_alignment_for_mega_moe())
    else:
        # Otherwise, we must ensure, like for EP64, 4K decoding batch size,
        # the wave heuristics can select the best number of experts per wave
        # In this case, the budget is roughly ~18 GB
        num_ring_tokens = _C.get_ring_limit_for_mega_moe(
            align(4096, _C.get_token_alignment_for_mega_moe()), 432 // 72, 6, 72)[1]
    num_ring_tokens = max(num_ring_tokens, num_min_ring_tokens)
    num_ring_tokens = min(num_ring_tokens, num_max_ring_tokens)

    # Backward compat: derive `mma_type` from `use_fp8_dispatch` if provided
    if use_fp8_dispatch is not None:
        assert use_fp8_dispatch == (mma_type.split('x')[0] == 'fp8')
        warnings.warn(
            f'`use_fp8_dispatch` will be deprecated in the future, please use `mma_type`',
            DeprecationWarning, stacklevel=3
        )

    return SymmBuffer(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        num_ring_tokens,
        num_shared_experts,
        mma_type=mma_type, activation=activation
    )


def get_block_m_for_fp8_shared_mega_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ring_tokens: int,
) -> int:
    return _C.get_block_m_for_fp8_shared_mega_moe(
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        num_tokens,
        num_topk,
        hidden,
        intermediate_hidden,
        num_ring_tokens,
    )


def _interleave_weights(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # [gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...] instead of [gate | up]
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)
    g, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(g, half // gran, gran, *rest)
    up = t[:, half:].reshape(g, half // gran, gran, *rest)
    result = torch.empty_like(t).copy_(torch.stack([gate, up], dim=2).reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _transpose_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    assert sf.dtype == torch.int and sf.dim() in (2, 3)
    squeeze_group_dim = sf.dim() == 2
    if squeeze_group_dim:
        sf = sf.unsqueeze(0)
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
    result = torch.empty_like(sf).copy_(result)
    return result.squeeze(0) if squeeze_group_dim else result


def _assert_megamoe_contract(
    op_name: str,
    expected_mma_type: str,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    sym_buffer: SymmBuffer,
):
    assert sym_buffer.mma_type == expected_mma_type, (
        f'{op_name} requires a {expected_mma_type} SymmBuffer, got {sym_buffer.mma_type}')
    if expected_mma_type == 'fp8xfp8':
        assert l1_weights.dtype == torch.float8_e4m3fn, (
            f'{op_name} requires FP8 l1 weights, got {l1_weights.dtype}')
        assert l2_weights.dtype == torch.float8_e4m3fn, (
            f'{op_name} requires FP8 l2 weights, got {l2_weights.dtype}')
    else:
        assert l1_weights.dtype == torch.int8, (
            f'{op_name} requires int8-packed FP4 l1 weights, got {l1_weights.dtype}')
        assert l2_weights.dtype == torch.int8, (
            f'{op_name} requires int8-packed FP4 l2 weights, got {l2_weights.dtype}')


def _resolve_num_tokens(y: torch.Tensor, num_tokens: Optional[int]) -> int:
    y_rows = y.size(0)
    if num_tokens is None:
        return y_rows
    if not isinstance(num_tokens, int) or isinstance(num_tokens, bool):
        raise TypeError(f'num_tokens must be an integer, got {type(num_tokens).__name__}')
    if num_tokens < 0 or num_tokens > y_rows:
        raise ValueError(f'num_tokens must satisfy 0 <= num_tokens <= y.size(0), got {num_tokens} and {y_rows}')
    return num_tokens


def transform_weights_for_mega_moe(
    l1_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    l2_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    activation: str = 'swiglu'
) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
             Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
    if isinstance(l1_weights, tuple):
        # FP8: interleave gate/up for weight and SF, then transpose L1 SF for UTCCP
        l1_w = _interleave_weights(l1_weights[0])
        l1_sf = _transpose_sf_for_utccp(_interleave_weights(l1_weights[1]))
        l1_transformed = (l1_w, l1_sf)
        # L2: only transpose SF for UTCCP
        l2_transformed = (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1]))
    else:
        # BF16: L1 interleave gate/up, L2 unchanged
        l1_transformed = _interleave_weights(l1_weights)
        l2_transformed = l2_weights
    return l1_transformed, l2_transformed



def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True,
                     num_tokens: Optional[int] = None):
    num_tokens = _resolve_num_tokens(y, num_tokens)
    (l1_weights_data, l1_weights_sf) = l1_weights
    (l2_weights_data, l2_weights_sf) = l2_weights
    _assert_megamoe_contract('fp8_fp4_mega_moe', 'fp8xfp4',
                             l1_weights_data, l2_weights_data, sym_buffer)
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights_data, l1_weights_sf,
        l2_weights_data, l2_weights_sf,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math,
        sym_buffer.num_ring_tokens,
        num_tokens
    )


def fp8_fp8_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True,
                     num_tokens: Optional[int] = None):
    num_tokens = _resolve_num_tokens(y, num_tokens)
    (l1_weights_data, l1_weights_sf) = l1_weights
    (l2_weights_data, l2_weights_sf) = l2_weights
    _assert_megamoe_contract('fp8_fp8_mega_moe', 'fp8xfp8',
                             l1_weights_data, l2_weights_data, sym_buffer)
    _C.fp8_fp8_mega_moe(
        y,
        l1_weights_data, l1_weights_sf,
        l2_weights_data, l2_weights_sf,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math,
        sym_buffer.num_ring_tokens,
        num_tokens
    )


def fp8_fp8_shared_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    shared_l1_weights: Tuple[torch.Tensor, torch.Tensor],
    shared_l2_weights: Tuple[torch.Tensor, torch.Tensor],
    shared_gate_logits: torch.Tensor,
    sym_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Tuple[int, int, int] = (1, 1, 32),
    activation: str = 'swiglu',
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    num_tokens: Optional[int] = None,
):
    num_tokens = _resolve_num_tokens(y, num_tokens)
    assert sym_buffer.num_shared_experts == 1
    assert shared_gate_logits.dtype == torch.bfloat16
    assert shared_gate_logits.is_contiguous()
    assert shared_gate_logits.dim() == 2
    assert shared_gate_logits.shape[1] == 1
    assert shared_gate_logits.shape[0] >= max(num_tokens, 1)
    _C.fp8_fp8_shared_mega_moe(
        y,
        l1_weights[0], l1_weights[1], l2_weights[0], l2_weights[1],
        shared_l1_weights[0], shared_l1_weights[1],
        shared_l2_weights[0], shared_l2_weights[1],
        shared_gate_logits,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank, sym_buffer.num_experts, sym_buffer.num_topk,
        recipe, activation, activation_clamp, fast_math,
        sym_buffer.num_ring_tokens, num_tokens,
    )


def _fp8_bf16_shared_mega_moe(
    op_name: str,
    expected_mma_type: str,
    y: torch.Tensor,
    routed_l1: Tuple[torch.Tensor, torch.Tensor],
    routed_l2: Tuple[torch.Tensor, torch.Tensor],
    shared_l1_acts_bf16: torch.Tensor,
    shared_l1_weights_bf16: torch.Tensor,
    shared_l2_weights_bf16: torch.Tensor,
    shared_scale_bf16_or_none: Optional[torch.Tensor],
    symm_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Tuple[int, int, int] = (1, 1, 32),
    activation: str = 'swiglu',
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    num_tokens: Optional[int] = None,
):
    num_tokens = _resolve_num_tokens(y, num_tokens)
    _assert_megamoe_contract(
        op_name, expected_mma_type, routed_l1[0], routed_l2[0], symm_buffer)
    assert symm_buffer.num_shared_experts == 1
    assert shared_l1_acts_bf16.dtype == torch.bfloat16
    assert shared_l1_acts_bf16.is_contiguous()
    assert shared_l1_acts_bf16.dim() == 2
    assert shared_l1_acts_bf16.shape[0] >= max(num_tokens, 1)
    assert shared_l1_acts_bf16.shape[1] == symm_buffer.hidden
    assert shared_l1_weights_bf16.dtype == torch.bfloat16
    assert shared_l1_weights_bf16.is_contiguous()
    assert shared_l1_weights_bf16.shape == (
        2 * symm_buffer.intermediate_hidden, symm_buffer.hidden)
    assert shared_l2_weights_bf16.dtype == torch.bfloat16
    assert shared_l2_weights_bf16.is_contiguous()
    assert shared_l2_weights_bf16.shape == (
        symm_buffer.hidden, symm_buffer.intermediate_hidden)
    if shared_scale_bf16_or_none is not None:
        assert shared_scale_bf16_or_none.dtype == torch.bfloat16
        assert shared_scale_bf16_or_none.is_contiguous()
        assert shared_scale_bf16_or_none.dim() == 2
        assert shared_scale_bf16_or_none.shape[0] >= max(num_tokens, 1)
        assert shared_scale_bf16_or_none.shape[1] == 1

    getattr(_C, op_name)(
        y,
        routed_l1[0], routed_l1[1], routed_l2[0], routed_l2[1],
        shared_l1_acts_bf16, symm_buffer.get_bf16_shared_l2_acts(),
        shared_l1_weights_bf16, shared_l2_weights_bf16,
        shared_scale_bf16_or_none,
        cumulative_local_expert_recv_stats,
        symm_buffer.buffer, symm_buffer.handle.buffer_ptrs, symm_buffer.group.rank(),
        symm_buffer.num_max_tokens_per_rank, symm_buffer.num_experts, symm_buffer.num_topk,
        recipe, activation, activation_clamp, fast_math,
        symm_buffer.num_ring_tokens, num_tokens,
    )


def fp8_fp8_bf16_shared_mega_moe(
    y: torch.Tensor,
    routed_l1: Tuple[torch.Tensor, torch.Tensor],
    routed_l2: Tuple[torch.Tensor, torch.Tensor],
    shared_l1_acts_bf16: torch.Tensor,
    shared_l1_weights_bf16: torch.Tensor,
    shared_l2_weights_bf16: torch.Tensor,
    shared_scale_bf16_or_none: Optional[torch.Tensor],
    symm_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Tuple[int, int, int] = (1, 1, 32),
    activation: str = 'swiglu',
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    num_tokens: Optional[int] = None,
):
    """Run W8A8 routed experts with a source-local dense BF16 shared expert."""
    return _fp8_bf16_shared_mega_moe(
        'fp8_fp8_bf16_shared_mega_moe', 'fp8xfp8', y, routed_l1, routed_l2,
        shared_l1_acts_bf16, shared_l1_weights_bf16, shared_l2_weights_bf16,
        shared_scale_bf16_or_none, symm_buffer, cumulative_local_expert_recv_stats,
        recipe, activation, activation_clamp, fast_math, num_tokens)


def fp8_fp4_bf16_shared_mega_moe(
    y: torch.Tensor,
    routed_l1: Tuple[torch.Tensor, torch.Tensor],
    routed_l2: Tuple[torch.Tensor, torch.Tensor],
    shared_l1_acts_bf16: torch.Tensor,
    shared_l1_weights_bf16: torch.Tensor,
    shared_l2_weights_bf16: torch.Tensor,
    shared_scale_bf16_or_none: Optional[torch.Tensor],
    symm_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Tuple[int, int, int] = (1, 1, 32),
    activation: str = 'swiglu',
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    num_tokens: Optional[int] = None,
):
    """Run W4A8 routed experts with a source-local dense BF16 shared expert.

    ``shared_scale_bf16_or_none`` contains external, already-sigmoided BF16
    scales. Passing ``None`` applies scale 1 for models without a shared gate.
    """
    return _fp8_bf16_shared_mega_moe(
        'fp8_fp4_bf16_shared_mega_moe', 'fp8xfp4', y, routed_l1, routed_l2,
        shared_l1_acts_bf16, shared_l1_weights_bf16, shared_l2_weights_bf16,
        shared_scale_bf16_or_none, symm_buffer, cumulative_local_expert_recv_stats,
        recipe, activation, activation_clamp, fast_math, num_tokens)

def bf16_mega_moe(y: torch.Tensor,
                  l1_weights: torch.Tensor,
                  l2_weights: torch.Tensor,
                  sym_buffer: SymmBuffer,
                  cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                  activation: str = 'swiglu',
                  activation_clamp: Optional[float] = None,
                  fast_math: bool = True,
                  num_tokens: Optional[int] = None):
    num_tokens = _resolve_num_tokens(y, num_tokens)
    _C.bf16_mega_moe(
        y,
        l1_weights,
        l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts,
        sym_buffer.num_topk,
        activation, activation_clamp,
        fast_math,
        sym_buffer.num_ring_tokens,
        num_tokens
    )


def mega_moe_pre_dispatch(x: torch.Tensor,
                          topk_idx: torch.Tensor,
                          topk_weights: torch.Tensor,
                          buf_x: torch.Tensor,
                          buf_x_sf: torch.Tensor,
                          buf_topk_idx: torch.Tensor,
                          buf_topk_weights: torch.Tensor,
                          num_tokens: int,
                          group_size: int = 32,
                          use_fp4_acts: bool = False,
                          buf_shared_x_sf: Optional[torch.Tensor] = None,
                          block_m: int = 0) -> None:
    _C.mega_moe_pre_dispatch(
        x, topk_idx, topk_weights,
        buf_x, buf_x_sf, buf_shared_x_sf, buf_topk_idx, buf_topk_weights,
        num_tokens, group_size, use_fp4_acts, block_m,
    )


def mega_moe_pre_dispatch_sm90(x: torch.Tensor,
                               topk_idx: torch.Tensor,
                               topk_weights: torch.Tensor,
                               buf_x: torch.Tensor,
                               buf_x_sf: torch.Tensor,
                               buf_topk_idx: torch.Tensor,
                               buf_topk_weights: torch.Tensor,
                               num_tokens: int,
                               group_size: int = 128,
                               routed_scaling_factor: float = 1.0) -> None:
    _C.mega_moe_pre_dispatch_sm90(
        x, topk_idx, topk_weights,
        buf_x, buf_x_sf, buf_topk_idx, buf_topk_weights,
        num_tokens, group_size, float(routed_scaling_factor),
    )
