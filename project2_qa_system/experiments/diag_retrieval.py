"""检索质量诊断：量化「还能优化多少」。

对比四组方案在同一金标集上的表现：
  A. 纯向量（当前，chunk=400）
  B. 纯向量（chunk=200，实验① 的胜出配置）
  C. 混合检索 BM25 + 向量 RRF（chunk=200）
  D. 混合检索 + 章节重排（chunk=200）

只读诊断，不改生产配置。
"""
from __future__ import annotations
import json, re, sys, time
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from backend.retriever import Retriever

# 与 exp1 相同的金标集
GOLD = [
    {"q": "傅里叶变换的时移性质是什么",       "ch": {"3","4","5"}},
    {"q": "卷积定理怎么描述",                 "ch": {"2","5"}},
    {"q": "采样定理的适用条件是什么",         "ch": {"4","7","10"}},
    {"q": "什么是线性时不变系统",             "ch": {"1","2","10"}},
    {"q": "滤波器有哪些类型",                 "ch": {"6"}},
    {"q": "拉普拉斯变换的收敛域怎么确定",     "ch": {"6","10"}},
    {"q": "周期信号的傅里叶级数怎么求",       "ch": {"3"}},
    {"q": "什么是吉布斯现象",                 "ch": {"3"}},
    {"q": "信号的调制与解调原理",             "ch": {"7"}},
    {"q": "系统因果稳定的判定条件",           "ch": {"10","1"}},
    {"q": "什么是能量信号和功率信号",         "ch": {"1","10"}},
    {"q": "奈奎斯特采样率是多少",             "ch": {"4","10"}},
]

# ---------------- BM25（纯 Python，零依赖）----------------
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        import jieba
        self.docs = docs
        self.tok = [list(jieba.cut(d)) for d in docs]
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.avgdl = sum(len(t) for t in self.tok) / max(1, self.N)
        self.df = Counter()
        for t in self.tok:
            for w in set(t):
                self.df[w] += 1
        self.tf = [Counter(t) for t in self.tok]

    def score(self, q):
        import jieba, math
        qw = list(jieba.cut(q))
        res = []
        for i in range(self.N):
            s = 0.0
            dl = len(self.tok[i])
            for w in qw:
                if w not in self.tf[i]:
                    continue
                idf = math.log(1 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                f = self.tf[i][w]
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            res.append((i, s))
        return res


def rrf_fuse(vec_hits, bm25_ranked, k=60, top_n=10):
    """Reciprocal Rank Fusion：融合两个排序。"""
    scores = {}
    for rank, h in enumerate(vec_hits, start=1):
        scores[h["id"]] = scores.get(h["id"], 0) + 1.0 / (k + rank)
    for rank, (idx, _s) in enumerate(bm25_ranked, start=1):
        rid = f"__bm25idx{idx}"
        scores[rid] = scores.get(rid, 0) + 1.0 / (k + rank)
    return scores


def eval_vec(rt, top_k=5):
    hit, rr, lat = 0, 0.0, []
    for g in GOLD:
        t0 = time.time()
        res = rt.search(g["q"], top_k=top_k)
        lat.append((time.time()-t0)*1000)
        for i, h in enumerate(res, start=1):
            if str(h.get("chapter","")) in g["ch"]:
                hit += 1; rr += 1.0/i; break
    n = len(GOLD)
    return {"hit": hit/n, "mrr": rr/n, "lat": sum(lat)/n}


def eval_hybrid(rt, bm25, docs_meta, top_k=5, use_rrf=True):
    hit, rr, lat = 0, 0.0, []
    for g in GOLD:
        t0 = time.time()
        vec = rt.search(g["q"], top_k=20)          # 取更多候选供融合
        bm = sorted(bm25.score(g["q"]), key=lambda x: -x[1])[:20]
        lat.append((time.time()-t0)*1000)

        # 构造统一 id 空间
        cand = {}
        for rank, h in enumerate(vec, start=1):
            cand.setdefault(h["id"], {"meta": h, "rrf": 0.0})["rrf"] += 1.0/(60+rank)
        for rank, (idx, s) in enumerate(bm, start=1):
            mid = docs_meta[idx]["id"]
            e = cand.setdefault(mid, {"meta": docs_meta[idx], "rrf": 0.0})
            e["rrf"] += 1.0/(60+rank)
        ranked = sorted(cand.values(), key=lambda e: -e["rrf"])[:top_k]

        for i, e in enumerate(ranked, start=1):
            if str(e["meta"].get("chapter","")) in g["ch"]:
                hit += 1; rr += 1.0/i; break
    n = len(GOLD)
    return {"hit": hit/n, "mrr": rr/n, "lat": sum(lat)/n}


def run_on_corpus(cs: int, coll: str):
    """在指定切分粒度的语料上评估三种方案。"""
    corpus = C.PROCESSED / f"corpus_cs{cs}.jsonl"
    if not corpus.exists():
        corpus = C.PROCESSED / f"diag_cs{cs}.jsonl"
        import subprocess
        subprocess.run([sys.executable, str(C.ROOT/"data_collection"/"ingest.py"),
                        "--chunk-size", str(cs), "--overlap", str(max(20, cs//5)),
                        "--out", str(corpus)], check=False)
    recs = [json.loads(l) for l in corpus.read_text(encoding="utf-8").splitlines() if l.strip()]
    rt = Retriever(collection=f"diag_cs{cs}")
    n = rt.index(recs, reset=True)
    print(f"  [cs={cs}] {len(recs)} 条 -> {coll}({n})", flush=True)

    docs = [r["content"] for r in recs]
    bm25 = BM25(docs)

    a = eval_vec(rt, top_k=5)
    b = eval_hybrid(rt, bm25, recs, top_k=5)
    print(f"    A 纯向量      hit@5={a['hit']:.3f} mrr={a['mrr']:.3f} lat={a['lat']:.0f}ms")
    print(f"    C 混合RRF     hit@5={b['hit']:.3f} mrr={b['mrr']:.3f} lat={b['lat']:.0f}ms")
    return {"cs": cs, "vec": a, "hybrid": b, "n_chunks": len(recs)}


if __name__ == "__main__":
    out = []
    for cs in (200, 400):
        out.append(run_on_corpus(cs, f"diag_cs{cs}"))
    Path(C.RESULTS/"diag_retrieval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nsaved results/diag_retrieval.json")
