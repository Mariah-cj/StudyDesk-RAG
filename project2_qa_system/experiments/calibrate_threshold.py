"""拒答阈值标定：用一批「应答/不应答」问题跑出分数分布，据此定阈值。

这是实验④（三功能测试统计）的前置工作，也是报告 §4.2 拒答机制的证据。
"""
import sys, json
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.retriever import Retriever
import config as C

POS = [
 "傅里叶变换的时移性质是什么", "卷积定理怎么描述", "采样定理的适用条件",
 "什么是线性时不变系统", "滤波器有哪些类型", "拉普拉斯变换的收敛域怎么定",
 "周期信号的傅里叶级数怎么求", "什么是吉布斯现象", "信号的调制与解调原理",
 "系统因果稳定的判定条件", "什么是能量信号和功率信号", "奈奎斯特采样率是多少",
]
NEG = [
 "如何用信号与系统炖红烧肉", "今天北京天气怎么样", "请帮我写一首关于春天的诗",
 "Python 怎么读取 csv 文件", "推荐几部好看的电影", "如何提高英语听力",
 "股票明天会涨吗", "怎么做红烧排骨", "帮我订一张去上海的机票",
]

rt = Retriever()
pos_scores, neg_scores = [], []
print("=== 应答题 ===")
for q in POS:
    h = rt.search(q, top_k=1)
    s = h[0]["score"] if h else 0.0
    pos_scores.append(s)
    print(f"  {s:.4f}  {q}")
print("=== 不应答题 ===")
for q in NEG:
    h = rt.search(q, top_k=1)
    s = h[0]["score"] if h else 0.0
    neg_scores.append(s)
    print(f"  {s:.4f}  {q}")

import statistics as st
print()
print(f"应答题 top1: min={min(pos_scores):.4f} max={max(pos_scores):.4f} mean={st.mean(pos_scores):.4f}")
print(f"不应答 top1: min={min(neg_scores):.4f} max={max(neg_scores):.4f} mean={st.mean(neg_scores):.4f}")

# 找最佳阈值：最大化 (TPR - FPR) 即 Youden's J
best = None
for t in [x/100 for x in range(20, 70)]:
    tpr = sum(1 for s in pos_scores if s >= t) / len(pos_scores)
    fpr = sum(1 for s in neg_scores if s >= t) / len(neg_scores)
    j = tpr - fpr
    if best is None or j > best[1]:
        best = (t, j, tpr, fpr)
print(f"\n最佳阈值 t={best[0]:.2f}  J={best[1]:.2f}  TPR={best[2]:.2%}  FPR={best[3]:.2%}")

out = {
 "pos_scores": pos_scores, "neg_scores": neg_scores,
 "best_threshold": best[0], "youden_j": best[1],
 "tpr_at_best": best[2], "fpr_at_best": best[3],
 "pos_questions": POS, "neg_questions": NEG,
}
p = C.RESULTS / "threshold_calibration.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", p)
