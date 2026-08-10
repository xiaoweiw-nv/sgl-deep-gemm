import importlib.util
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
