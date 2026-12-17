"""实验⑤：上下文条数消融 —— 为什么 RAG 反而不如裸 LLM？

背景：exp2 人工标注显示 RAG 65% < 裸 LLM 75%（1.5B）。
假设：top_k=5 里夹带无关块，噪声把模型带偏。
做法：固定其他条件，只改喂给模型的上下文条数 k ∈ {1,2,3,5}，
      对每档重跑 10 题，保存答案供人工/自动判定。
"""
import csv, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from backend.retriever import Retriever
from backend.llm import make_generator
from backend.prompt_utils import build_rag_prompt, build_bare_prompt

QUESTIONS = [
 "傅里叶变换的时移性质是什么","卷积定理怎么描述","采样定理的适用条件是什么",
 "什么是线性时不变系统","滤波器有哪些类型","拉普拉斯变换的收敛域怎么确定",
 "周期信号的傅里叶级数怎么求","什么是吉布斯现象","信号的调制与解调原理",
 "系统因果稳定的判定条件",
]

def main():
    rt = Retriever(); g = make_generator()
    print("backend =", g.backend, flush=True)
    rows = []
    # k=0 是「裸 LLM」对照档（不喂任何上下文），是判断「上下文到底有没有用」的基线，
    # 缺了它就无法解释 k 增大时的下降是噪声还是真的有害。
    for k in (0, 1, 2, 3, 5):
        for q in QUESTIONS:
            if k == 0:
                hits = []
                prompt = build_bare_prompt(q)
            else:
                hits = rt.search(q, top_k=k)
                prompt = build_rag_prompt(q, hits, task="qa")
            try:
                ans = g.generate(prompt)
            except Exception as e:
                ans = f"<ERROR {type(e).__name__}>"
            rows.append({"top_k": k, "question": q,
                         "top1_cosine": round(hits[0]["score"],4) if hits else 0,
                         "ctx_chars": sum(len(h["content"]) for h in hits),
                         "answer_len": len(ans),
                         "answer": ans.replace("\n"," ")[:400],
                         "label": ""})
        print(f"  k={k} 完成", flush=True)
    tier = os.environ.get("QA_TIER", "A").upper()
    out = C.RESULTS / f"exp5_ctx_ablation_{tier}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[OK] {out}")

if __name__ == "__main__":
    main()
