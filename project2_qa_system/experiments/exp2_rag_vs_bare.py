"""实验②：RAG vs 裸 LLM 对比。

设计：同一批问题，两种条件
  A) RAG   : 检索 top-k 上下文 + prompt 约束「只依据资料」
  B) 裸 LLM : 不给上下文，直接问

评价：无法依赖人工打分到每题，因此用两层可复现指标
  1. grounded_rate  : 回答中出现的「可归因于检索文本的数字/术语」比例
  2. source_hit     : 回答是否至少命中一个检索片段的高频专业词
  3. 人工标定子集   : 10 题由脚本打印，人工按 对/错/编造 打标签（写进 csv 的 label 列）

输出：results/exp2_rag_vs_bare.csv
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from backend.retriever import Retriever
from backend.llm import make_generator
from backend.prompt_utils import build_rag_prompt, build_bare_prompt

QUESTIONS = [
    "傅里叶变换的时移性质是什么",
    "卷积定理怎么描述",
    "采样定理的适用条件是什么",
    "什么是线性时不变系统",
    "滤波器有哪些类型",
    "拉普拉斯变换的收敛域怎么确定",
    "周期信号的傅里叶级数怎么求",
    "什么是吉布斯现象",
    "信号的调制与解调原理",
    "系统因果稳定的判定条件",
]

_TERM = re.compile(r"[\u4e00-\u9fff]{2,}|[A-Za-z]{3,}")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _cjk_ngrams(text: str, n: int = 2) -> set[str]:
    """汉字 n-gram 集合。

    为什么不用词：中文没有空格，而 `_TERM` 的「连续汉字串」会把整句当一个 token，
    与上下文几乎不可能完全相等，导致 grounding 恒为 0（第一版实测即如此）。
    字符 n-gram 对分词和 LaTeX 噪声都稳健。
    """
    chars = "".join(_CJK.findall(text))
    if len(chars) < n:
        return set()
    return {chars[i:i + n] for i in range(len(chars) - n + 1)}


def grounding_score(answer: str, ctx: str) -> float:
    """回答的汉字 2-gram 有多少能在检索上下文中找到 —— 近似「有据可依」比例。

    取值 [0,1]，越高表示回答越多用到了检索文本里的表述。
    注意：这是**可归因性**代理指标，不等于「正确性」。
    模型可以照抄上下文却抄错（0.5B 实测出现过），所以还需人工标注列。
    """
    a = _cjk_ngrams(answer, 2)
    c = _cjk_ngrams(ctx, 2)
    if not a:
        return 0.0
    return round(len(a & c) / len(a), 4)


def main():
    rt = Retriever()
    g = make_generator()
    rows = []
    print(f"generator backend = {g.backend}", flush=True)

    for q in QUESTIONS:
        hits = rt.search(q, top_k=C.DEFAULT_TOP_K)
        ctx = "\n".join(h["content"] for h in hits)
        top_score = hits[0]["score"] if hits else 0.0

        # A) RAG
        try:
            a_rag = g.generate(build_rag_prompt(q, hits, task="qa"))
        except Exception as e:
            a_rag = f"<ERROR {type(e).__name__}>"
        # B) 裸 LLM
        try:
            a_bare = g.generate(build_bare_prompt(q))
        except Exception as e:
            a_bare = f"<ERROR {type(e).__name__}>"

        rows.append({
            "question": q,
            "retrieval_top1_score": round(top_score, 4),
            "rag_answer_len": len(a_rag),
            "bare_answer_len": len(a_bare),
            "rag_grounding": grounding_score(a_rag, ctx),
            "bare_grounding": grounding_score(a_bare, ctx),
            "rag_answer": a_rag.replace("\n", " ")[:400],
            "bare_answer": a_bare.replace("\n", " ")[:400],
            "label_rag": "",     # 人工标注：对 / 错 / 编造
            "label_bare": "",
        })
        print(f"  [{top_score:.3f}] {q}  rag_g={rows[-1]['rag_grounding']:.2f} "
              f"bare_g={rows[-1]['bare_grounding']:.2f}", flush=True)

    # 文件名带模型档位：3B 主案与 1.5B 对照必须分开落盘，避免跨口径混用。
    tier = os.environ.get("QA_TIER", "A").upper()
    out = C.RESULTS / f"exp2_rag_vs_bare_{tier}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 汇总
    n = len(rows)
    summary = {
        "backend": g.backend,
        "model_tier": tier,
        "model_path": getattr(g, "model_name", ""),
        "n_questions": n,
        "mean_rag_grounding": round(sum(r["rag_grounding"] for r in rows) / n, 4),
        "mean_bare_grounding": round(sum(r["bare_grounding"] for r in rows) / n, 4),
        "mean_rag_len": round(sum(r["rag_answer_len"] for r in rows) / n, 1),
        "mean_bare_len": round(sum(r["bare_answer_len"] for r in rows) / n, 1),
    }
    (C.RESULTS / f"exp2_summary_{tier}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[OK] {out}")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
