"""实验①：chunk_size × top_k 网格消融。

指标：
  - hit@k      : top_k 命中「正确答案所在章」的比例（用金标问题集）
  - mrr        : 平均倒数排名
  - mean_score : 命中块的余弦相似度均值（衡量检索置信度）
  - latency_ms : 单次检索耗时

输出：results/exp1_chunk_topk.csv
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from backend.retriever import Retriever, load_corpus

# 金标问题集：每个问题标注「答案应落在哪一章」（chapter 字段）
GOLD: list[dict] = [
    {"q": "傅里叶变换的时移性质是什么",       "ch": {"3", "4", "5"}},
    {"q": "卷积定理怎么描述",                 "ch": {"2", "5"}},
    {"q": "采样定理的适用条件是什么",         "ch": {"4", "7", "10"}},
    {"q": "什么是线性时不变系统",             "ch": {"1", "2", "10"}},
    {"q": "滤波器有哪些类型",                 "ch": {"6"}},
    {"q": "拉普拉斯变换的收敛域怎么确定",     "ch": {"6", "10"}},
    {"q": "周期信号的傅里叶级数怎么求",       "ch": {"3"}},
    {"q": "什么是吉布斯现象",                 "ch": {"3"}},
    {"q": "信号的调制与解调原理",             "ch": {"7"}},
    {"q": "系统因果稳定的判定条件",           "ch": {"10", "1"}},
    {"q": "什么是能量信号和功率信号",         "ch": {"1", "10"}},
    {"q": "奈奎斯特采样率是多少",             "ch": {"4", "10"}},
]


def evaluate(rt: Retriever, chunk_size: int, top_k: int, hybrid: bool = True) -> dict:
    """hybrid=True 时用当前生产的混合检索（与线上一致），False 为纯向量消融。"""
    hits_at_k = 0
    rr = 0.0
    scores, lat = [], []
    for g in GOLD:
        t0 = time.time()
        res = rt.search(g["q"], top_k=top_k, hybrid=hybrid)
        lat.append((time.time() - t0) * 1000)
        rank = None
        for i, h in enumerate(res, start=1):
            if str(h.get("chapter", "")) in g["ch"]:
                rank = i
                scores.append(h["score"])
                break
        if rank is not None:
            hits_at_k += 1
            rr += 1.0 / rank
    n = len(GOLD)
    return {
        "chunk_size": chunk_size,
        "top_k": top_k,
        "hit_rate": round(hits_at_k / n, 4),
        "mrr": round(rr / n, 4),
        "mean_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "avg_latency_ms": round(sum(lat) / len(lat), 1),
        "n_gold": n,
    }


def main():
    chunk_sizes = [200, 400, 800]
    top_ks = [1, 3, 5, 10]
    rows = []

    for cs in chunk_sizes:
        # 用该 chunk_size 重新生成语料并入库到独立 collection
        corpus_path = C.PROCESSED / f"corpus_cs{cs}.jsonl"
        # 语料来源说明（2026-12-14 本机复现时的裁决）：
        #   原始 PDF 未随交付包（版权），ingest.py 依赖 C.RAW/lectures/*.pdf，
        #   在本机跑不起来。但 corpus_cs{200,400,800}.jsonl 三份已随包提供，
        #   且都是同一版 ingest 逻辑（含碎片过滤）产出的，与主库 corpus.jsonl 同源。
        #   因此：文件存在就直接复用并记录来源；只有缺文件时才尝试重建（会因缺 PDF 失败）。
        #   报告 §4.1 必须写明「语料复用孙交付的 cs 切片，非本机重跑 ingest」。
        if corpus_path.exists() and corpus_path.stat().st_size > 1000:
            print(f"[cs={cs}] 复用随包语料 {corpus_path.name} "
                  f"({corpus_path.stat().st_size} B)", flush=True)
        else:
            import subprocess
            subprocess.run([sys.executable, str(C.ROOT / "data_collection" / "ingest.py"),
                            "--chunk-size", str(cs), "--overlap", str(max(20, cs // 5)),
                            "--out", str(corpus_path)], check=False)
        recs = load_corpus(corpus_path)
        coll = f"exp1_cs{cs}"
        rt = Retriever(collection=coll)
        n = rt.index(recs, reset=True)
        print(f"\n[cs={cs}] 语料 {len(recs)} 条，入库 {n} 条 -> {coll}", flush=True)

        for tk in top_ks:
            r = evaluate(rt, cs, tk, hybrid=True)
            rows.append(r)
            print(f"  top_k={tk:<3} hit={r['hit_rate']:.3f} mrr={r['mrr']:.3f} "
                  f"score={r['mean_score']:.3f} lat={r['avg_latency_ms']:.0f}ms", flush=True)

    out = C.RESULTS / "exp1_chunk_topk.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[OK] {out}")
    # 附上参数说明，报告可直接引用
    meta = {"experiment": "chunk_size × top_k 消融", "embed_model": C.EMBED_MODEL,
            "gold_set_size": len(GOLD),
            "gold_set": [{"q": g["q"], "ch": sorted(g["ch"])} for g in GOLD]}
    (C.RESULTS / "exp1_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
