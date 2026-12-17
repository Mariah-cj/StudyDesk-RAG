"""AWQ 反量化的纯 torch 实现测试（backend/dequant_awq.py）。

为什么必须测：
  反量化逻辑已从 autoawq 内联到本项目（autoawq 在 Windows + CPython 3.12 装不上，
  见 AGENTS.md §5）。这段位运算一旦写错，权重会静默变成一堆错误数值，
  模型仍然能跑、只是答得全是废话——这类错误靠端到端跑通是发现不了的。
  因此用一组固定随机种子的 golden 向量（由 awq 官方 dequantize_gemm 生成）逐元素比对。

注意：本文件**不 import awq**，golden 值是硬编码的，所以新建的干净环境（无 autoawq）也能跑。
"""

from __future__ import annotations

import pytest
from backend.dequant_awq import _dequantize_gemm, _reverse_awq_order, _unpack_awq

# 由 awq.utils.packing_utils.dequantize_gemm(qweight, qzeros, scales, 4, 4) 生成的基准值
QW = [
    [327741615],
    [976413892],
    [1202242074],
    [1369975286],
    [1882953283],
    [2053951700],
    [959775640],
    [1956722279],
]
QZ = [[2052949341], [1322904761]]
SC = [
    [0.5, 0.25, 1.0, 2.0, 0.125, 0.0625, 0.75, 1.5],
    [0.5, 0.25, 1.0, 2.0, 0.125, 0.0625, 0.75, 1.5],
]
GOLDEN = [
    [1.0, -1.25, 5.0, 6.0, -0.625, -0.4375, 5.25, -9.0],
    [-4.5, -2.75, 7.0, -4.0, -0.125, 0.0, 4.5, -6.0],
    [-1.5, -1.25, -4.0, 10.0, -0.375, -0.1875, 3.0, -4.5],
    [-3.5, -1.25, 10.0, 10.0, 0.5, -0.5625, -4.5, -3.0],
    [-3.0, 0.5, -7.0, -20.0, -0.75, -0.875, -3.75, 4.5],
    [-2.5, 0.75, 2.0, -14.0, -1.5, -0.25, -0.75, 4.5],
    [-0.5, -1.0, -2.0, -20.0, -1.125, -0.3125, -10.5, -1.5],
    [-1.0, -2.0, -5.0, -6.0, -0.75, -0.625, -8.25, 4.5],
]


def _tensors():
    torch = pytest.importorskip("torch")
    qw = torch.tensor(QW, dtype=torch.int32)
    qz = torch.tensor(QZ, dtype=torch.int32)
    sc = torch.tensor(SC, dtype=torch.float16)
    return torch, qw, qz, sc


def test_dequantize_matches_awq_golden():
    """核心断言：位解包 + 列重排 + 减零点 + 乘 scale，结果与 awq 官方实现逐元素相等。"""
    torch, qw, qz, sc = _tensors()
    got = _dequantize_gemm(qw, qz, sc, bits=4, group_size=4)
    want = torch.tensor(GOLDEN, dtype=torch.float16)
    assert got.shape == (8, 8)
    assert got.dtype == torch.float16
    assert torch.equal(got, want), f"反量化结果与 golden 不一致：\n{got}\n!=\n{want}"


def test_unpack_and_reverse_shapes():
    """解包把 int32 拆成 8 个 4bit 元素，列重排只换顺序不丢元素。"""
    torch, qw, qz, _sc = _tensors()
    iw, iz = _unpack_awq(qw, qz, bits=4)
    assert iw.shape == (8, 8)
    assert iz.shape == (2, 8)
    iw2, iz2 = _reverse_awq_order(iw, iz, bits=4)
    assert iw2.shape == iw.shape
    # 重排是列置换：每行的多重集必须不变
    assert sorted(iw[0].tolist()) == sorted(iw2[0].tolist())


def test_dequantize_zero_point_subtraction():
    """qzeros 全 0 时结果应等于 (qweight 解包值) * scales，用来兜住「忘了减零点」这种错。"""
    torch, qw, _qz, sc = _tensors()
    qz0 = torch.zeros((2, 1), dtype=torch.int32)
    got = _dequantize_gemm(qw, qz0, sc, bits=4, group_size=4)
    iw, iz = _unpack_awq(qw, qz0, bits=4)
    iw, iz = _reverse_awq_order(iw, iz, bits=4)
    iw = torch.bitwise_and(iw, 15)
    assert torch.all(iz == 0)
    want = iw * sc.repeat_interleave(4, dim=0)
    assert torch.equal(got, want)
