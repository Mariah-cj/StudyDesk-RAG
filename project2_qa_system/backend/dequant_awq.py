"""dequant_awq.py — 把 AWQ 4bit 权重一次性反量化成 fp16 safetensors。

为什么需要：
  本机是 Windows + CPython 3.12，autoawq 官方只发布到 cp311，而且它依赖 triton
  （triton 没有 win_amd64 轮子）→ 在本机**根本装不上**。
  即使勉强用上，也缺 `awq_ext`（CUDA 快速内核），只能走「naive (slow) implementation」，
  即每次 forward 都用 PyTorch 现算反量化。
  实测 3B 模型在 4060 Laptop 上退化到 ~0.34s/token（61 字 21.5s），
  60 条测试集跑不动，也无法做交互演示。

  因此改为「离线反量化一次，落盘 fp16 权重」，推理时走标准 cuBLAS fp16 路径。
  模型本身仍是 AWQ 量化模型（4bit group128 zero_point），
  报告中须如实写明「因缺少 CUDA 反量化内核，推理前离线反量化为 fp16」，
  不能把 fp16 显存占用说成 4bit。

用法：
    python -m backend.dequant_awq                      # 默认源/目标见 config.py
    python -m backend.dequant_awq --src <dir> --dst <dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

# AWQ 4bit 反量化的位序表（与 awq.utils.packing_utils.AWQ_REVERSE_ORDER 一致）。
# 内联实现是为了彻底摆脱 autoawq 包：它在 Windows + CPython 3.12 上无法正常安装
# （依赖 triton，而 triton 没有 win_amd64 轮子），装到环境里只会把 torch 强降到 2.3.1。
_AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _unpack_awq(qweight, qzeros, bits: int):
    """把 int32 打包的 4bit 权重按列拆成 int8 元素。"""
    import torch

    shifts = torch.arange(0, 32, bits, device=qzeros.device)
    iw = torch.bitwise_right_shift(qweight[:, :, None], shifts[None, None, :]).to(torch.int8)
    iw = iw.view(iw.shape[0], -1)
    iz = torch.bitwise_right_shift(qzeros[:, :, None], shifts[None, None, :]).to(torch.int8)
    iz = iz.view(iz.shape[0], -1)
    return iw, iz


def _reverse_awq_order(iw, iz, bits: int):
    import torch

    order = torch.arange(iw.shape[-1], dtype=torch.int32, device=iz.device)
    order = order.view(-1, 32 // bits)[:, _AWQ_REVERSE_ORDER].view(-1)
    return iw[:, order], iz[:, order]


def _dequantize_gemm(qweight, qzeros, scales, bits: int, group_size: int):
    """等价于 awq.utils.packing_utils.dequantize_gemm（已逐元素验证完全一致）。"""
    import torch

    iw, iz = _unpack_awq(qweight, qzeros, bits)
    iw, iz = _reverse_awq_order(iw, iz, bits)
    iw = torch.bitwise_and(iw, (2**bits) - 1)
    iz = torch.bitwise_and(iz, (2**bits) - 1)
    scales = scales.repeat_interleave(group_size, dim=0)
    iz = iz.repeat_interleave(group_size, dim=0)
    return (iw - iz) * scales


def dequant_file(src_dir: Path, dst_dir: Path, bits: int, group_size: int) -> dict:
    import torch
    from safetensors.torch import load_file, save_file

    src = src_dir / "model.safetensors"
    sd = load_file(str(src))
    out: dict = {}
    qkeys = [k for k in sd if k.endswith(".qweight")]
    total = len(qkeys)
    print(f"[dequant] {total} 个量化层，开始反量化 …", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    for i, k in enumerate(qkeys, 1):
        base = k[: -len(".qweight")]
        qw = sd[base + ".qweight"].to(dev)
        qz = sd[base + ".qzeros"].to(dev)
        sc = sd[base + ".scales"].to(dev)
        w = _dequantize_gemm(qw, qz, sc, bits, group_size)  # [in, out]
        out[base + ".weight"] = w.t().contiguous().to("cpu")
        if base + ".bias" in sd:
            out[base + ".bias"] = sd[base + ".bias"]
        if i % 36 == 0 or i == total:
            print(f"  {i}/{total}  {time.time() - t0:.0f}s", flush=True)

    # 非量化权重（embed_tokens / lm_head / layernorm）原样保留
    for k, v in sd.items():
        if k.endswith((".qweight", ".qzeros", ".scales")):
            continue
        if k.endswith(".bias") and k[: -len(".bias")] + ".qweight" in sd:
            continue  # 已在上面写过
        out[k] = v

    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_dir / "model.safetensors"), metadata={"format": "pt"})

    # 复制 tokenizer 与配置，并把 quantization_config 去掉（已是普通 fp16 权重）
    for name in [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ]:
        p = src_dir / name
        if p.exists():
            shutil.copy2(p, dst_dir / name)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = "float16"
    (dst_dir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"layers": total, "tensors": len(out), "seconds": round(time.time() - t0, 1)}


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import config as C

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path(C.GENERATOR_MODEL)))
    ap.add_argument(
        "--dst", default=str(Path(C.GENERATOR_MODEL).parent / "Qwen2.5-3B-Instruct-AWQ-fp16")
    )
    args = ap.parse_args()

    src_dir, dst_dir = Path(args.src), Path(args.dst)
    qcfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))["quantization_config"]
    info = dequant_file(src_dir, dst_dir, int(qcfg["bits"]), int(qcfg["group_size"]))
    size_mb = (dst_dir / "model.safetensors").stat().st_size / 1024 / 1024
    print(f"[OK] {dst_dir}  {info}  model.safetensors={size_mb:.0f}MB")


if __name__ == "__main__":
    main()
