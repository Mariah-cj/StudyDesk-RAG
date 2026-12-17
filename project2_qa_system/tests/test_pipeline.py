"""生成链路测试：prompt 拼装 / 兜底生成器 / 真实 3B 冒烟。

分层原则：
  - 默认全部用例跑 extractive 兜底（零显存、零下载），保证 CI 与日常门禁秒级通过；
  - 真实 3B 链路标 @pytest.mark.slow，只在 `-m slow` 时执行，
    因为它要占 6.5GB 显存且冷启动约 40s。
"""

from __future__ import annotations

import pytest
from backend.llm import ExtractiveGenerator, make_generator
from backend.prompt_utils import CONTEXT_BEGIN, CONTEXT_END, build_bare_prompt, build_rag_prompt

HITS = [
    {
        "title": "第1章 引言",
        "source": "浙江大学《信号与系统》2022 课程讲义 ch01_引言.pdf 第1章",
        "content": "单位阶跃信号 u(t) 定义为 t>0 时取 1、t<0 时取 0，在 t=0 处发生跳变。",
    },
    {
        "title": "第2章 卷积应用专题",
        "source": "浙江大学《信号与系统》2022 课程讲义 ch02_卷积.pdf 第2章",
        "content": "卷积积分用于求线性时不变系统的零状态响应，满足交换律与分配律。",
    },
]


# ---------------------------------------------------------------- prompt
def test_rag_prompt_has_block_markers():
    p = build_rag_prompt("单位阶跃信号是什么？", HITS)
    assert CONTEXT_BEGIN in p and CONTEXT_END in p
    assert p.index(CONTEXT_BEGIN) < p.index(CONTEXT_END), "标记顺序颠倒"
    assert "单位阶跃信号是什么？" in p
    # 上下文必须落在两个标记之间，否则 extractive 生成器取不到
    ctx = p.split(CONTEXT_BEGIN, 1)[1].split(CONTEXT_END, 1)[0]
    for h in HITS:
        assert h["content"] in ctx
        assert h["title"] in ctx


def test_rag_prompt_task_differs():
    qa = build_rag_prompt("x", HITS, task="qa")
    mk = build_rag_prompt("x", HITS, task="mistake")
    assert qa != mk
    assert "资料不足" in qa, "问答 prompt 必须含拒答指令"
    assert "点评" in mk, "错题 prompt 必须要求点评"


def test_bare_prompt_has_no_context():
    p = build_bare_prompt("单位阶跃信号是什么？")
    assert CONTEXT_BEGIN not in p
    for h in HITS:
        assert h["content"] not in p, "裸 LLM 对照组不能带检索上下文"


# ---------------------------------------------------------------- 兜底生成器
def test_extractive_without_context_refuses():
    """无上下文时必须拒答，不能凭空输出。"""
    g = ExtractiveGenerator()
    assert "资料不足" in g.generate("你是助教，请回答问题。")


def test_extractive_returns_context_not_instructions():
    """回归：早期版本把 prompt 指令句当答案输出。"""
    g = ExtractiveGenerator()
    out = g.generate(build_rag_prompt("单位阶跃信号是什么？", HITS))
    assert "单位阶跃信号 u(t) 定义为" in out
    assert "你是《信号与系统》课程的助教" not in out, "把指令句当答案了"
    assert CONTEXT_BEGIN not in out and CONTEXT_END not in out, "标记泄漏到答案里"


def test_extractive_drops_short_marker_lines():
    g = ExtractiveGenerator()
    prompt = (
        f"{CONTEXT_BEGIN}\n[1] 标题\n"
        "这是一段足够长的正文内容，用来验证短标记行会被过滤掉而正文保留下来。\n"
        f"{CONTEXT_END}\n【问题】x"
    )
    out = g.generate(prompt)
    assert "这是一段足够长的正文内容" in out
    assert "[1] 标题" not in out


def test_extractive_empty_context_refuses():
    g = ExtractiveGenerator()
    assert "资料不足" in g.generate(f"{CONTEXT_BEGIN}\n[1] 短\n{CONTEXT_END}")


def test_make_generator_selects_backend(monkeypatch):
    monkeypatch.setenv("QA_BACKEND", "extractive")
    assert isinstance(make_generator(), ExtractiveGenerator)
    assert isinstance(make_generator("extractive"), ExtractiveGenerator)


# ---------------------------------------------------------------- 真实 3B 冒烟
@pytest.mark.slow
def test_local_generator_smoke():
    """真实 3B-AWQ-fp16 端到端：能加载、能出中文、显存不炸。

    运行：pytest project2_qa_system/tests/test_pipeline.py -m slow
    实测：峰值显存 6480MB / 8GB，128 token 约 4-12s。
    """
    import torch

    g = make_generator("local")
    assert g.backend == "local"
    out = g.generate(build_rag_prompt("单位阶跃信号是什么？", HITS), max_new_tokens=64)
    assert out.strip(), "生成结果为空"
    assert any("\u4e00" <= ch <= "\u9fff" for ch in out), "输出里没有中文"
    if torch.cuda.is_available():
        used = torch.cuda.max_memory_allocated() / 1024**2
        assert used < 7900, f"显存占用 {used:.0f}MB 接近 8GB 上限"
