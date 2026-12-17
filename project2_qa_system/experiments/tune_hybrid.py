"""调优加权 RRF 的 BM25 权重：在新语料（chunk=200, 137 条）上网格扫描。

目标：找到既提升 hit@5/MRR、又不拖慢延迟的 w_bm25。
"""
import sys, time, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from backend.retriever import Retriever
from backend.hybrid import rrf_fuse

GOLD = [
 ("傅里叶变换的时移性质是什么", {"3","4","5"}), ("卷积定理怎么描述", {"2","5"}),
 ("采样定理的适用条件是什么", {"4","7","10"}), ("什么是线性时不变系统", {"1","2","10"}),
 ("滤波器有哪些类型", {"6"}), ("拉普拉斯变换的收敛域怎么确定", {"6","10"}),
 ("周期信号的傅里叶级数怎么求", {"3"}), ("什么是吉布斯现象", {"3"}),
 ("信号的调制与解调原理", {"7"}), ("系统因果稳定的判定条件", {"10","1"}),
 ("什么是能量信号和功率信号", {"1","10"}), ("奈奎斯特采样率是多少", {"4","10"}),
]

rt = Retriever()
rt._ensure_bm25()
n = len(GOLD)

def evaluate(w_bm25, w_vec=1.0, top_k=5, pool=20):
    hit=0; rr=0.0
    for q, chs in GOLD:
        vec = rt._search_vector(q, pool, None)
        bm = rt._bm25.search(q, top_k=pool)
        bm_hits = [(rt._records[i], s) for i, s in bm]
        fused = rrf_fuse(vec, bm_hits, k=60, w_vec=w_vec, w_bm25=w_bm25)[:top_k]
        for i,h in enumerate(fused,1):
            if str(h.get("chapter","")) in chs:
                hit+=1; rr+=1.0/i; break
    return hit/n, rr/n

print(f"语料 {rt.col.count()} 条，金标 {n} 题\n")
print(f"{'w_bm25':>8} {'hit@5':>8} {'MRR':>8}")
rows=[]
# w_bm25=0 等价纯向量
for w in [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0]:
    h,m = evaluate(w)
    rows.append({"w_bm25": w, "hit@5": round(h,4), "mrr": round(m,4)})
    flag = " <- 纯向量" if w==0 else ""
    print(f"{w:>8.2f} {h:>8.4f} {m:>8.4f}{flag}")

best = max(rows, key=lambda r: (r["hit@5"], r["mrr"]))
print(f"\n最优 w_bm25 = {best['w_bm25']}  hit@5={best['hit@5']:.3f} MRR={best['mrr']:.3f}")

import pathlib
pathlib.Path(C.RESULTS/"tune_hybrid.json").write_text(
    json.dumps({"rows": rows, "best": best, "n_chunks": rt.col.count()}, ensure_ascii=False, indent=1),
    encoding="utf-8")
print("saved results/tune_hybrid.json")
