import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest


class FakeY:
    def __init__(self, rows):
        self.rows = rows

    def size(self, dim):
        assert dim == 0
        return self.rows


class FakeTensor:
    def __init__(self, dtype='bf16', contiguous=True, shape=(1, 1)):
        self.dtype = dtype
        self._contiguous = contiguous
        self.shape = shape

    def is_contiguous(self):
        return self._contiguous

    def dim(self):
        return len(self.shape)


class FakeGroup:
    def rank(self):
        return 3


class FakeSymBuffer:
    def __init__(self):
        self.buffer = object()
        self.handle = types.SimpleNamespace(buffer_ptrs=[1234])
        self.group = FakeGroup()
        self.num_max_tokens_per_rank = 8
        self.num_experts = 16
        self.num_topk = 2
        self.num_ring_tokens = 192
        self.mma_type = 'fp8xfp4'
        self.num_shared_experts = 0


def load_mega_module():
    for root in Path(__file__).resolve().parents:
        if (root / 'deep_gemm' / 'mega' / '__init__.py').exists():
            break
    else:
        raise RuntimeError('could not locate repository root')
    fake_c = types.SimpleNamespace(
        get_token_alignment_for_mega_moe=lambda: 128,
        get_ring_limit_for_mega_moe=lambda *args: (128, 256),
    )
    fake_pkg = types.ModuleType('deep_gemm')
    fake_pkg.__path__ = [str(root / 'deep_gemm')]
    fake_pkg._C = fake_c
    fake_utils = types.ModuleType('deep_gemm.utils')
    fake_math = types.ModuleType('deep_gemm.utils.math')
    fake_math.align = lambda value, alignment: value

    saved = {name: sys.modules.get(name) for name in (
        'deep_gemm', 'deep_gemm._C', 'deep_gemm.utils', 'deep_gemm.utils.math', 'deep_gemm.mega')}
    sys.modules.update({
        'deep_gemm': fake_pkg,
        'deep_gemm._C': fake_c,
        'deep_gemm.utils': fake_utils,
        'deep_gemm.utils.math': fake_math,
    })
    sys.modules.pop('deep_gemm.mega', None)
    spec = importlib.util.spec_from_file_location(
        'deep_gemm.mega', root / 'deep_gemm' / 'mega' / '__init__.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['deep_gemm.mega'] = module
    try:
        spec.loader.exec_module(module)
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    module._assert_megamoe_contract = lambda *args, **kwargs: None
    return module, fake_c


def install_recorder(fake_c, name):
    calls = []

    def record(*args):
        calls.append(args)

    setattr(fake_c, name, record)
    return calls


@pytest.mark.parametrize('fn_name,args', [
    ('fp8_fp4_mega_moe', (('l1d', 'l1sf'), ('l2d', 'l2sf'))),
    ('fp8_fp8_mega_moe', (('l1d', 'l1sf'), ('l2d', 'l2sf'))),
    ('bf16_mega_moe', ('l1', 'l2')),
])
def test_mega_moe_defaults_num_tokens_to_y_rows(fn_name, args):
    mega, fake_c = load_mega_module()
    calls = install_recorder(fake_c, fn_name)

    getattr(mega, fn_name)(FakeY(3), *args, FakeSymBuffer())

    assert calls[0][-1] == 3


@pytest.mark.parametrize('fn_name,args', [
    ('fp8_fp4_mega_moe', (('l1d', 'l1sf'), ('l2d', 'l2sf'))),
    ('fp8_fp8_mega_moe', (('l1d', 'l1sf'), ('l2d', 'l2sf'))),
    ('bf16_mega_moe', ('l1', 'l2')),
])
def test_mega_moe_accepts_explicit_zero_with_one_output_row(fn_name, args):
    mega, fake_c = load_mega_module()
    calls = install_recorder(fake_c, fn_name)

    getattr(mega, fn_name)(FakeY(1), *args, FakeSymBuffer(), num_tokens=0)

    assert calls[0][-1] == 0


@pytest.mark.parametrize('invalid_num_tokens', [-1, 2, 1.5, True])
def test_mega_moe_rejects_invalid_num_tokens(invalid_num_tokens):
    mega, fake_c = load_mega_module()
    install_recorder(fake_c, 'bf16_mega_moe')

    with pytest.raises((TypeError, ValueError)):
        mega.bf16_mega_moe(FakeY(1), 'l1', 'l2', FakeSymBuffer(), num_tokens=invalid_num_tokens)


def test_fp8_shared_mega_moe_forwards_gate_and_semantic_num_tokens():
    mega, fake_c = load_mega_module()
    calls = install_recorder(fake_c, 'fp8_fp8_shared_mega_moe')
    mega.torch.bfloat16 = 'bf16'
    buffer = FakeSymBuffer()
    buffer.mma_type = 'fp8xfp8'
    buffer.num_shared_experts = 1
    gate = FakeTensor()

    mega.fp8_fp8_shared_mega_moe(
        FakeY(1),
        ('routed_l1', 'routed_l1_sf'),
        ('routed_l2', 'routed_l2_sf'),
        ('shared_l1', 'shared_l1_sf'),
        ('shared_l2', 'shared_l2_sf'),
        gate,
        buffer,
        num_tokens=0,
    )

    assert calls[0][9] is gate
    assert calls[0][-1] == 0


@pytest.mark.parametrize('shape', [(1,), (1, 2), (0, 1)])
def test_fp8_shared_mega_moe_rejects_invalid_gate_shape(shape):
    mega, fake_c = load_mega_module()
    install_recorder(fake_c, 'fp8_fp8_shared_mega_moe')
    mega.torch.bfloat16 = 'bf16'
    buffer = FakeSymBuffer()
    buffer.mma_type = 'fp8xfp8'
    buffer.num_shared_experts = 1

    with pytest.raises(AssertionError):
        mega.fp8_fp8_shared_mega_moe(
            FakeY(1),
            ('routed_l1', 'routed_l1_sf'),
            ('routed_l2', 'routed_l2_sf'),
            ('shared_l1', 'shared_l1_sf'),
            ('shared_l2', 'shared_l2_sf'),
            FakeTensor(shape=shape),
            buffer,
            num_tokens=0,
        )


def test_mega_moe_pre_dispatch_preserves_legacy_positional_order():
    mega, fake_c = load_mega_module()
    calls = install_recorder(fake_c, 'mega_moe_pre_dispatch')
    legacy = [object() for _ in range(7)]

    mega.mega_moe_pre_dispatch(*legacy, 3)

    assert calls[0][0:5] == tuple(legacy[0:5])
    assert calls[0][5] is None
    assert calls[0][6:8] == tuple(legacy[5:7])
    assert calls[0][8:] == (3, 32, False, 0)


def test_get_symm_buffer_keeps_legacy_positional_option_order():
    mega, fake_c = load_mega_module()
    params = list(inspect.signature(mega.get_symm_buffer_for_mega_moe).parameters)
    assert params[6:9] == ['use_fp8_dispatch', 'mma_type', 'activation']
    assert params[9] == 'num_shared_experts'
