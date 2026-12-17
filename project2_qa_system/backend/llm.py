"""生成模型接入层。

路线：本地 transformers（主案，Qwen2.5-1.5B-Instruct，bf16）
      → 失败按 A(1.5B bf16) / B(0.5B) / C(API) 降级（M0③ 裁决）。

对外只有 generate(prompt) -> str，实验②③ 靠切换 backend 做消融。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def _has_awq_config(model_name: str) -> bool:
    """判断模型目录是否为 AWQ 量化权重（config.json 里有 quantization_config）。"""
    import json
    from pathlib import Path as _P

    cfg = _P(model_name) / "config.json"
    if not cfg.exists():
        return False
    try:
        return "quantization_config" in json.loads(cfg.read_text(encoding="utf-8"))
    except Exception:
        return False


def _config_dtype(model_name: str) -> str:
    """读 config.json 里声明的 torch_dtype（拿不到就返回空串）。"""
    import json
    from pathlib import Path as _P

    cfg = _P(model_name) / "config.json"
    if not cfg.exists():
        return ""
    try:
        return str(json.loads(cfg.read_text(encoding="utf-8")).get("torch_dtype") or "")
    except Exception:
        return ""


class LocalGenerator:
    """本地 transformers 后端。延迟加载，避免 import 即占显存。"""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or C.GENERATOR_MODEL
        self._tok = None
        self._model = None
        self.backend = "local"

    def _load(self):
        if self._model is not None:
            return
        import os

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # transformers 5.x 会通过 kernels 库从 HF 远端拉 rotary kernel，
        # 无外网时直接抛「could not verify publisher trust status」。
        # 用 use_kernels=False 走纯 PyTorch 实现，模型小、性能损失可忽略。
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

        # ⚠️ 关键性能修复（2026-12-14 实测）：关闭 cuDNN 的 SDPA 后端。
        # 本机 torch 2.5.0+cu121 / cuDNN 9.1 / RTX 4060 Laptop 组合下，
        # SDPA 会选到 aten::_scaled_dot_product_cudnn_attention，
        # 而它在「单 token decode」形状上性能病态：
        #   profile 显示 180 次调用占 3122ms，同期全部 linear 仅 377ms。
        # 实测单步耗时：cudnn 开 0.401s/token → 关 0.035s/token（快 11.5 倍）。
        # 关掉后自动回落到 flash / mem_efficient / math，数值等价、结果不变。
        # 这不是「优化」，是把一个环境级 bug 绕开，必须写进报告 §4.5。
        try:
            import torch as _t

            if _t.cuda.is_available():
                _t.backends.cuda.enable_cudnn_sdp(False)
        except Exception:
            pass

        print(f"[llm] loading {self.model_name} …", flush=True)
        self._tok = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        # dtype 选择：
        #   · AWQ 的 GEMM 反量化内核只支持 fp16，传 bf16 会在 matmul 处抛
        #     「expected mat1 and mat2 to have the same dtype, got Half != BFloat16」；
        #   · 离线反量化出来的 fp16 权重也按 fp16 加载，与 benchmark 口径一致
        #     （见 backend/dequant_awq.py 的说明）；
        #   · 其余情况用 bf16（数值范围更安全）。
        _is_awq = _has_awq_config(self.model_name)
        _ckpt_dtype = _config_dtype(self.model_name)
        if torch.cuda.is_available():
            _fp16 = _is_awq or _ckpt_dtype == "float16"
            dtype = torch.float16 if _fp16 else torch.bfloat16
        else:
            dtype = torch.float32
        # 兼容 transformers 4.46（torch_dtype + 无 use_kernels）与 5.x（dtype + use_kernels）。
        import transformers as _tf

        _major = int(_tf.__version__.split(".")[0])
        if _major >= 5:
            kw = {"dtype": dtype, "local_files_only": True, "use_kernels": False}
        else:
            kw = {"torch_dtype": dtype, "local_files_only": True}
        if torch.cuda.is_available():
            kw["device_map"] = "auto"
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kw)
        self._model.eval()
        print(f"[llm] ready on {'cuda' if torch.cuda.is_available() else 'cpu'}", flush=True)

    def generate(self, prompt: str, max_new_tokens: int = None) -> str:
        self._load()
        import torch

        msgs = [{"role": "user", "content": prompt}]
        text = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # 显式给 attention_mask：Qwen2.5 的 pad_token == eos_token，
        # transformers 无法自动推断 mask，会警告「unexpected behavior」。
        inputs = self._tok(text, return_tensors="pt", return_attention_mask=True).to(
            self._model.device
        )
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or C.MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self._tok.eos_token_id or 0,
            )
        gen = out[0][inputs["input_ids"].shape[1] :]
        return self._tok.decode(gen, skip_special_tokens=True).strip()

    def generate_with_metrics(self, prompt: str, max_new_tokens: int = None) -> dict:
        """带首 token 延迟的生成 —— 与 GlmGenerator.generate_with_metrics 同口径。

        为什么要流式：实验③对照本地与云端，关键差异在 prefill 与 decode 的配比。
        只报总时长的旧口径会把「云端 prefill 快但 decode 也快」和
        「本地 prefill 慢但 decode 也慢」混成同一个数字。
        """
        from threading import Thread

        from transformers import TextIteratorStreamer

        self._load()
        msgs = [{"role": "user", "content": prompt}]
        text = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self._tok(text, return_tensors="pt", return_attention_mask=True).to(
            self._model.device
        )
        n_in = inputs["input_ids"].shape[1]
        streamer = TextIteratorStreamer(
            self._tok, skip_prompt=True, skip_special_tokens=True, timeout=600.0
        )
        kw = dict(
            **inputs,
            max_new_tokens=max_new_tokens or C.MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=self._tok.eos_token_id or 0,
            streamer=streamer,
        )
        t0 = time.perf_counter()
        th = Thread(target=self._model.generate, kwargs=kw, daemon=True)
        th.start()
        pieces: list[str] = []
        ttft = None
        try:
            for chunk in streamer:
                if chunk:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    pieces.append(chunk)
        except Exception:
            pass
        th.join(timeout=600)
        total_ms = (time.perf_counter() - t0) * 1000
        answer = "".join(pieces).strip()
        return {
            "text": answer,
            "ttft_ms": round(ttft if ttft is not None else total_ms, 1),
            "total_ms": round(total_ms, 1),
            # 本地拿不到 usage，用 tokenizer 对答案重新编码得到 completion_tokens 的本地口径
            "completion_tokens": len(self._tok(answer).input_ids) if answer else 0,
            "prompt_tokens": int(n_in),
            "tokens_est": True,
            "raw_len": len(answer),
        }

    def stream(self, prompt: str, max_new_tokens: int | None = None):
        """流式逐 token yield 回答，供 SSE 端点实时推送。"""
        from threading import Thread

        from transformers.generation.streamers import TextIteratorStreamer

        self._load()
        from typing import Any

        tok: Any = self._tok
        model: Any = self._model
        assert tok is not None and model is not None
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt", return_attention_mask=True).to(model.device)
        streamer = TextIteratorStreamer(
            tok, skip_prompt=True, skip_special_tokens=True, timeout=600.0
        )
        kw = dict(
            **inputs,
            max_new_tokens=max_new_tokens or C.MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tok.eos_token_id or 0,
            streamer=streamer,
        )
        th = Thread(target=model.generate, kwargs=kw, daemon=True)
        th.start()
        try:
            for chunk in streamer:
                if chunk:
                    yield chunk
        finally:
            th.join(timeout=600)


class ExtractiveGenerator:
    """零依赖兜底：无模型时抽取检索段落作为回答。

    作用有两个：
      ① 实验②「RAG vs 裸 LLM」中的 RAG 侧可以永远跑出结果，不被模型下载阻塞；
      ② 演示现场模型崩了也不至于全黑。

    ⚠️ 这不是生成模型：它只是把检索到的段落摘要式返回。
    报告与答辩必须如实标注 backend="extractive"，
    且实验②的 RAG 侧结论不能只用它——本地 LLM 接入后需重跑对比。

    实现要点：用明确的块标记 CONTEXT_BEGIN/END 取资料，
    不再依赖「【参考资料】」这类会同时出现在指令句里的字样
    （早期版本因此把 prompt 指令误当成答案输出，已修）。
    """

    backend = "extractive"

    def generate(self, prompt: str, max_new_tokens: int = None) -> str:
        from backend.prompt_utils import CONTEXT_BEGIN, CONTEXT_END

        if CONTEXT_BEGIN not in prompt:
            return "资料不足，无法回答。"
        body = prompt.split(CONTEXT_BEGIN, 1)[1]
        if CONTEXT_END in body:
            body = body.split(CONTEXT_END, 1)[0]
        lines = [ln.strip() for ln in body.split("\n") if ln.strip()]
        # 丢掉纯标记行与来源行（以 "[" 开头的短行），保留正文
        keep = [ln for ln in lines if len(ln) > 25 and not ln.startswith("[")]
        if not keep:
            return "资料不足，无法回答。"
        picked = keep[:6]
        return "根据检索到的资料：\n" + "\n".join(picked)

    def stream(self, prompt: str, max_new_tokens: int | None = None):
        """按行模拟流式输出，确保零 GPU 模式下 SSE 链路同样可测可用。"""
        _ = max_new_tokens
        full = self.generate(prompt)
        step = 24
        for i in range(0, len(full), step):
            yield full[i : i + step]


def make_generator(backend: str | None = None):
    """backend: local | openai | ollama | extractive"""
    b = (backend or os.environ.get("QA_BACKEND", "local")).lower()
    if b == "extractive":
        return ExtractiveGenerator()
    if b in ("openai", "ollama"):
        from backend.api_llm import OpenAICompatGenerator

        return OpenAICompatGenerator()
    return LocalGenerator()
