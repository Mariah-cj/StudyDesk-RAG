"""Prompt 拼装：集中管理上下文标记，支持任意学科知识库动态配置。

设计要点：
  - 使用显式边界标记 CONTEXT_BEGIN / CONTEXT_END，供抽取式兜底生成器安全解析；
  - 支持按知识库名称（kb_name）与自定义 system_prompt 动态构造角色指令，不硬编码单一学科。
"""

from __future__ import annotations

CONTEXT_BEGIN = "<<<CONTEXT_BEGIN>>>"
CONTEXT_END = "<<<CONTEXT_END>>>"


def build_rag_prompt(
    question: str,
    hits: list[dict],
    task: str = "qa",
    kb_name: str = "",
    system_prompt: str = "",
) -> str:
    """带检索上下文的 prompt。"""
    ctx = "\n\n".join(
        f"[{i + 1}] {h.get('title', '')}（{h.get('source', '')}）\n{h.get('content', '')}"
        for i, h in enumerate(hits)
    )
    scope = f"「{kb_name.strip()}」知识库" if kb_name.strip() else "个人学习知识库"
    custom = system_prompt.strip()
    if task == "mistake":
        head = custom or (
            f"你是{scope}的智能复习助教。请依据【参考资料/相似习题】给出结构化点评："
            "① 指出错误所在与核心概念偏差；② 给出正确推导思路；③ 提醒常见易错点。只依据资料，不要编造。"
        )
        tail = "【点评】"
    else:
        head = custom or (
            f"你是{scope}的智能学习助教。请仅依据给出的参考资料准确回答问题，"
            "不要编造资料之外的内容。若资料不足以回答，直接说「资料不足」。"
        )
        tail = "【回答】"
    return f"{head}\n\n{CONTEXT_BEGIN}\n{ctx}\n{CONTEXT_END}\n\n【问题】{question}\n\n{tail}"


def build_bare_prompt(question: str, kb_name: str = "") -> str:
    """无检索上下文的 prompt —— 裸 LLM 对照组。"""
    scope = f"「{kb_name.strip()}」" if kb_name.strip() else "个人学习"
    return f"你是{scope}的智能助教。请回答下面的问题。\n\n【问题】{question}\n\n【回答】"
