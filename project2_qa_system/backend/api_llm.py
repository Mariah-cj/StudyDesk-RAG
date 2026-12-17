"""GLM 免费档 API 生成后端（实验③「本地 vs 云端」的 API 侧）。

为什么单独一个模块而不是塞进 llm.py：
  · llm.py 的 LocalGenerator 与 transformers 深度耦合（dtype/AWQ/device_map），
    而这里只依赖 requests，两条路线没有共享状态，混在一起会让 `make_generator` 的
    分支越来越多。
  · 实验③要把「后端」做成对照维度，接口必须和 LocalGenerator 一致：
    都提供 generate(prompt) -> str 与 generate_with_metrics(prompt) -> dict。

⚠️ 只允许使用免费档模型（2026-12-14 用户给定）：
  GLM-4-Flash-250414 / GLM-4.7-Flash / GLM-Z1-Flash
  实测 `glm-4.7`（不带 -Flash）返回 1113「余额不足」，属付费档，**不得**在本项目使用。

⚠️ 模型 id 大小写敏感：全小写 glm-4.7-flash / glm-z1-flash 会返回 1305「访问量过大」
    与 1302「已达速率限制」，看起来像限流实为 id 不存在。必须按原样大小写书写。
"""

from __future__ import annotations

import json
import os
import re
import time

DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

# 免费档模型登记表：键是短名（落盘文件名用），值是官方 model id（大小写敏感）
FREE_MODELS: dict[str, str] = {
    "GLM4F": "GLM-4-Flash-250414",
    "GLM47F": "GLM-4.7-Flash",
    "GLMZ1F": "GLM-Z1-Flash",
}

# 模型类型：chat = 直接给答案；reasoning = 先输出思维链再给答案。
# 实测（2026-12-14）：GLM-4.7-Flash 与 GLM-Z1-Flash 都是推理模型——
#   · 4.7-Flash 把全部输出放在 delta.reasoning_content，delta.content 恒为空；
#   · Z1-Flash 把思维链写在 content 里的  thinking 段，同样吃 token。
# 两者都必须给足 max_tokens，否则 256 全被思维链吃掉、答案一个字都没有
# （实测 4.7-Flash 耗 256 tok 用时 35.7s，answer_len=0）。
MODEL_KIND: dict[str, str] = {
    "GLM4F": "chat",
    "GLM47F": "reasoning",
    "GLMZ1F": "reasoning",
}

# 各类型默认 max_tokens。推理模型留 2048：思维链常占 300–800 tok。
MAX_TOKENS_BY_KIND: dict[str, int] = {"chat": 256, "reasoning": 2048}

# Z1 是推理模型，输出以  thinking 开头，思维链不属于答案，必须剥离后再计分
_THINK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)


def strip_reasoning(text: str) -> str:
    """剥掉 GLM-Z1 的思维链，只留最终答案。

    未闭合的  thinking（被 max_tokens 截断）也一并丢掉——那种情况下模型还没开始回答，
    留着思维链会把「截断」误记成长答案。
    """
    if not text:
        return ""
    out = _THINK.sub("", text)
    if "<think" in out.lower():
        out = out[: out.lower().index("<think")]
    return out.strip()


class ApiError(RuntimeError):
    """API 调用失败。code 保留上游错误码，便于区分限流与配置错误。"""

    def __init__(self, code, message):
        super().__init__(f"code={code} {message}"[:200])
        self.code = code
        self.message = message


class GlmGenerator:
    """bigmodel 兼容 OpenAI 协议的 chat/completions 客户端（流式）。

    为什么流式：实验③要报「首 token 延迟」。非流式只能拿到总时长，
    而本地与云端的差异恰恰在 prefill（首 token）与 decode（每 token）两段的配比上。
    """

    backend = "api"

    def __init__(self, model_id: str, api_key: str | None = None, short_name: str = ""):
        self.model_id = model_id
        self.model_name = model_id  # 与 LocalGenerator 对齐的字段名
        self.short_name = short_name or model_id
        self.api_key = (api_key or os.environ.get("QA_API_KEY") or "").strip()
        self.base_url = os.environ.get("QA_API_BASE", DEFAULT_BASE_URL)
        self.timeout = float(os.environ.get("QA_API_TIMEOUT", "600"))
        self._include_usage = True
        if not self.api_key:
            raise ApiError("no_api_key", "未配置 QA_API_KEY")

    # ---------- 底层请求 ----------
    def _payload(self, prompt: str, max_tokens: int) -> dict:
        body = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "temperature": 0.0,  # 与本地 do_sample=False 对齐，追求可复现
        }
        if self._include_usage:
            body["stream_options"] = {"include_usage": True}
        return body

    def _post(self, body: dict):
        import requests

        return requests.post(
            self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=(30, self.timeout),
            stream=True,
        )

    def _raise(self, resp):
        try:
            err = resp.json().get("error", {})
        except Exception:
            err = {}
        raise ApiError(err.get("code", resp.status_code), err.get("message", resp.text[:160]))

    # ---------- 对外接口 ----------
    def generate(self, prompt: str, max_new_tokens: int | None = None) -> str:
        return self.generate_with_metrics(prompt, max_new_tokens)["text"]

    def generate_with_metrics(self, prompt: str, max_new_tokens: int | None = None) -> dict:
        """返回 {text, ttft_ms, total_ms, completion_tokens, tokens_est}。

        重试策略：1305「该模型当前访问量过大」在免费档上是**持续数分钟级**的拥塞，
        不是瞬时抖动——实测 GLM-4.7-Flash 连续 10+ 分钟稳定返回 1305。
        原来的 max 30s 退避会在一分钟内耗尽 5 次重试然后放弃，等于直接判死。
        现在按 QA_API_RETRIES 次数（默认 6）× 阶梯退避（最长 120s），
        总等待预算约 10 分钟，够跨过一次拥塞窗口；仍失败就如实抛错，不编造。
        """
        kind = MODEL_KIND.get(self.short_name, "chat")
        default_mt = MAX_TOKENS_BY_KIND.get(kind, 256)
        max_tokens = int(max_new_tokens or os.environ.get("QA_MAX_NEW_TOKENS", default_mt))
        retries = int(os.environ.get("QA_API_RETRIES", "6"))
        last = None
        for attempt in range(retries):
            try:
                out = self._stream_once(prompt, max_tokens)
                # 自适应放大：推理模型（尤其 GLM-4.7-Flash）会把整个预算烧在 reasoning_content 上，
                # 预算用完时 content 还是空的、finish_reason=length。这不是「模型不会答」，
                # 而是预算不够。实测 256 tok → content=0 / reasoning=1073；翻倍重试即可拿到答案。
                # 上限 8192，最多翻 3 次（256→512→1024→2048），避免无限放大打爆配额。
                if out["empty_answer"] and max_tokens < 4096 and kind == "reasoning":
                    bigger = min(max_tokens * 2, 4096)
                    print(
                        f"  [api {self.short_name}] 答案为空（reasoning {len(out.get('reasoning') or '')} 字），"
                        f"预算 {max_tokens}→{bigger} 重试",
                        flush=True,
                    )
                    max_tokens = bigger
                    continue
                return out
            except ApiError as e:
                last = e
                # 1302=速率限制 / 1305=访问量过大 / 429=HTTP 限流：可重试
                if str(e.code) not in ("1302", "1305", "429"):
                    raise
                if attempt == retries - 1:
                    break
                wait = min(15 * (2**attempt), 120)
                print(
                    f"  [api {self.short_name}] {e.code} 第 {attempt + 1} 次重试，等 {wait}s",
                    flush=True,
                )
                time.sleep(wait)
        raise last

    def _stream_once(self, prompt: str, max_tokens: int) -> dict:
        t0 = time.perf_counter()
        resp = self._post(self._payload(prompt, max_tokens))
        if resp.status_code != 200:
            self._raise(resp)

        chunks: list[str] = []  # delta.content —— 最终答案
        think: list[str] = []  # delta.reasoning_content —— 思维链（不计分）
        ttft = None  # 首个可见 token（含思维链）延迟
        ans_start = None  # 首个「答案」token 延迟
        usage = None
        try:
            for raw in resp.iter_lines(decode_unicode=False):
                if not raw:
                    continue
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or ""
                    rpiece = delta.get("reasoning_content") or ""
                    if (piece or rpiece) and ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    if rpiece:
                        think.append(rpiece)
                    if piece:
                        # Z1 的思维链混在 content 里，首个 content token 未必是答案；
                        # 真正的答案起点在  response 之后，由 strip 阶段判定。
                        if ans_start is None and "</think>" not in "".join(chunks):
                            ans_start = (time.perf_counter() - t0) * 1000
                        chunks.append(piece)
        finally:
            resp.close()

        total_ms = (time.perf_counter() - t0) * 1000
        raw_text = "".join(chunks)
        text = strip_reasoning(raw_text)
        ctoks = (usage or {}).get("completion_tokens")
        return {
            "text": text,
            "empty_answer": not text,
            "reasoning": "".join(think),
            "ttft_ms": round(ttft if ttft is not None else total_ms, 1),
            "answer_start_ms": round(ans_start if ans_start is not None else total_ms, 1),
            "total_ms": round(total_ms, 1),
            "completion_tokens": int(ctoks) if ctoks else 0,
            "tokens_est": not bool(ctoks),
            "raw_len": len(raw_text),
        }


def make_api_generator(short_name: str, api_key: str | None = None) -> GlmGenerator:
    """short_name 取 FREE_MODELS 的键（GLM4F / GLM47F / GLMZ1F）。"""
    key = short_name.upper()
    if key not in FREE_MODELS:
        raise ValueError(f"未知 API 档 {short_name}；可选 {sorted(FREE_MODELS)}")
    return GlmGenerator(FREE_MODELS[key], api_key=api_key, short_name=key)


class OpenAICompatGenerator:
    """通用 OpenAI 兼容协议客户端：通吃本地 Ollama / LM Studio 与云端 DeepSeek / GLM / vLLM。

    环境变量：
      - QA_API_BASE  : 接口地址（Ollama 默认 http://127.0.0.1:11434/v1/chat/completions）
      - QA_API_MODEL : 模型名称（如 qwen2.5:3b / deepseek-chat / GLM-4-Flash-250414）
      - QA_API_KEY   : API Key（本地 Ollama 可留空）
    """

    backend = "openai"

    def __init__(
        self,
        model_id: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ):
        self.base_url = (
            base_url
            or os.environ.get("QA_API_BASE")
            or "http://127.0.0.1:11434/v1/chat/completions"
        ).strip()
        self.model_id = (model_id or os.environ.get("QA_API_MODEL") or "qwen2.5:3b").strip()
        self.model_name = self.model_id
        self.api_key = (
            api_key if api_key is not None else os.environ.get("QA_API_KEY", "")
        ).strip()
        self.timeout = float(os.environ.get("QA_API_TIMEOUT", "600"))

    def stream(self, prompt: str, max_new_tokens: int | None = None):
        """流式逐块 yield 生成文本，适配 SSE 接口。"""
        import requests

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_new_tokens or os.environ.get("QA_MAX_NEW_TOKENS", "512")),
            "stream": True,
            "temperature": 0.1,
        }
        resp = requests.post(
            self.base_url, headers=headers, json=body, timeout=(30, self.timeout), stream=True
        )
        if resp.status_code != 200:
            raise ApiError(resp.status_code, resp.text[:200])
        try:
            for raw in resp.iter_lines(decode_unicode=False):
                if not raw:
                    continue
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                for ch in obj.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        yield piece
        finally:
            resp.close()

    def generate(self, prompt: str, max_new_tokens: int | None = None) -> str:
        return strip_reasoning("".join(self.stream(prompt, max_new_tokens)))
