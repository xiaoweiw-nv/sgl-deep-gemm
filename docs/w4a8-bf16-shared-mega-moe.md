# W4A8 MegaMoE with a BF16 shared expert

`fp8_fp4_bf16_shared_mega_moe` fuses two precision domains into one
MegaMoE launch:

- Routed experts use MXFP8 activations and MXFP4 weights.
- One source-local shared expert uses BF16 for L1, SwiGLU, and L2.
- The kernel applies an optional BF16 shared scale and adds the shared result
  to the routed result before returning BF16 output.

The shared-gate projection and sigmoid are external. Pass an already-sigmoided
BF16 scale for models such as Qwen, or pass `None` for models without a
shared gate. The existing all-MXFP8 APIs remain separate and unchanged.

## Prerequisites

- NVIDIA SM100 GPUs.
- PyTorch 2.9 or newer for symmetric-memory support.
- A multi-process `torch.distributed` group containing every EP rank.
- MXFP4 routed weights with one UE8M0 scale for each group of 32 elements along K.
- Exactly one BF16 shared expert whose intermediate size equals the routed
  expert intermediate size.
- `activation="swiglu"` and `recipe=(1, 1, 32)`.

The function validates this contract on the host and does not fall back to
another kernel.

## Operation

For source-local BF16 activations `x`, the kernel computes:

```text
routed = MegaMoE_MXFP8xMXFP4(x, topk_idx, topk_weights)
shared = BF16_L2(SwiGLU(BF16_L1(x)))
output = routed + shared_scale * shared
```

MegaMoE performs routed dispatch, routed L1, routed SwiGLU, routed L2, and
routed combine. The BF16 pipeline runs inside the same kernel on every source
rank. The shared expert is not dispatched to routed-expert destination ranks.

## Prepare the buffer and weights

Allocate one symmetric buffer per stable shape and reuse it. The allocator
rounds `num_max_tokens_per_rank` up to MegaMoE's token alignment.

```python
import torch
import torch.distributed as dist

import deep_gemm

group = dist.group.WORLD
num_experts = 512
max_tokens = 64
top_k = 10
hidden = 8192
intermediate = 2048

buffer = deep_gemm.get_symm_buffer_for_mega_moe(
    group,
    num_experts,
    max_tokens,
    top_k,
    hidden,
    intermediate,
    mma_type="fp8xfp4",
    num_shared_experts=1,
)
```

Routed inputs to the transform are pairs of packed MXFP4 data and transformed
UE8M0 scales. Keep the shared weights in their original BF16 precision.

```python
routed_l1, routed_l2 = deep_gemm.transform_weights_for_mega_moe(
    routed_l1_pair,
    routed_l2_pair,
)

# Before the transform:
# shared_l1_bf16: [2 * intermediate, hidden]
# shared_l2_bf16: [hidden, intermediate]
shared_l1, shared_l2 = deep_gemm.transform_weights_for_mega_moe(
    shared_l1_bf16.contiguous(),
    shared_l2_bf16.contiguous(),
)
```

## Run the kernel

Stage source-local activations and routing metadata before each call.
`mega_moe_pre_dispatch` quantizes BF16 input to MXFP8 and writes the
symmetric buffer.

```python
num_tokens = x_bf16.shape[0]
assert num_tokens <= buffer.num_max_tokens_per_rank

deep_gemm.mega_moe_pre_dispatch(
    x_bf16,
    topk_idx.to(torch.int32),
    topk_weights.to(torch.float32),
    buffer.x,
    buffer.x_sf,
    buffer.topk_idx,
    buffer.topk_weights,
    num_tokens=num_tokens,
    group_size=32,
)

# Qwen-style gate: projection and sigmoid stay outside MegaMoE.
shared_scale = torch.sigmoid(shared_gate(x_bf16)).to(torch.bfloat16).contiguous()

y = torch.empty(
    (max(num_tokens, 1), hidden),
    dtype=torch.bfloat16,
    device=x_bf16.device,
)
deep_gemm.fp8_fp4_bf16_shared_mega_moe(
    y,
    routed_l1,
    routed_l2,
    x_bf16.contiguous(),
    shared_l1,
    shared_l2,
    shared_scale,
    buffer,
    recipe=(1, 1, 32),
    activation="swiglu",
    activation_clamp=10.0,
    fast_math=True,
    num_tokens=num_tokens,
)
y = y[:num_tokens]
```

All EP ranks must enter the call in the same collective order, including ranks
with zero source-local tokens. For a zero-token call, provide tensors whose
leading dimension is at least one and pass `num_tokens=0`.

## Tensor contract

| Argument | Dtype and shape | Notes |
| --- | --- | --- |
| `y` | BF16, `[capacity, hidden]` | `capacity >= max(num_tokens, 1)`. |
| `routed_l1` | transformed MXFP4 pair | Local routed experts, L1 gate/up layout. |
| `routed_l2` | transformed MXFP4 pair | Local routed experts, L2 layout. |
| `shared_l1_acts_bf16` | BF16, `[capacity, hidden]` | Contiguous source-local activations. |
| `shared_l1_weights_bf16` | BF16, `[2 * intermediate, hidden]` | Contiguous transformed gate/up layout. |
| `shared_l2_weights_bf16` | BF16, `[hidden, intermediate]` | Contiguous transformed L2 layout. |
| `shared_scale_bf16_or_none` | BF16, `[capacity, 1]`, or `None` | Already sigmoided; `None` means scale one. |
| `symm_buffer` | `SymmBuffer` | Use `mma_type="fp8xfp4"` and `num_shared_experts=1`. |
| `cumulative_local_expert_recv_stats` | optional INT32 vector | One element per local routed expert. |

Only `swiglu` is accepted. `activation_clamp=None` disables clamping.

## Gate semantics

- For Qwen-style shared gates, pass
  `sigmoid(shared_gate(x)).to(torch.bfloat16).contiguous()`.
- For a shared expert without a gate, pass `None`.
- Do not pass raw logits. The kernel multiplies by the supplied value and does
  not apply sigmoid.

Keeping projection and sigmoid external makes the kernel independent of the
model-specific gate implementation.

## Correctness and performance testing

`tests/test_fp8_fp8_bf16_shared_mega_moe.py` contains the distributed
same-process comparison. Despite its historical filename, select W4A8 with
`--routed-weight-type fp4`. It reuses identical inputs, routing, routed
weights, BF16 shared weights, and shared scales for the separate and fused
arms. Timing uses CUDA events and reports the maximum duration across EP
ranks; correctness is checked against the separate BF16 reference.
