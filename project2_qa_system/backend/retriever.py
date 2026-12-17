"""检索链路：BGE 嵌入 + Chroma 持久化向量库（手写，不用 LangChain）。

设计要点（对应报告 §4.1）：
  1. 嵌入模型可替换（实验③ 本地 vs API 的抓手）
  2. top_k / chunk 参数外置，供实验① 消融
  3. 检索返回 score 归一化到 [0,1]，供 insufficient 判定
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


class Retriever:
    def __init__(
        self,
        embed_model: str | None = None,
        collection: str | None = None,
        corpus_path: Path | None = None,
    ):
        self.embed_model_name = embed_model or C.EMBED_MODEL
        self.collection_name = collection or C.COLLECTION
        self.corpus_path = corpus_path
        self._model = None
        self._client = None
        self._col = None
        self._bm25 = None  # 惰性构建的 BM25 索引
        self._records = None  # 与 BM25 位置对齐的语料记录

    # ---------------- 懒加载 ----------------
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            print(f"[retriever] loading embedding: {self.embed_model_name}", flush=True)
            self._model = SentenceTransformer(self.embed_model_name, device="cpu")
        return self._model

    @property
    def col(self):
        if self._col is None:
            import chromadb

            self._client = chromadb.PersistentClient(path=str(C.CHROMA_DIR))
            self._col = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._col

    # ---------------- 入库 ----------------
    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        """BGE 建议 query 加指令前缀；文档不加。"""
        if is_query:
            texts = ["为这个句子生成表示以用于检索相关文章：" + t for t in texts]
        v = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return v.tolist()

    def index(self, records: list[dict], reset: bool = True) -> int:
        import chromadb

        if reset:
            try:
                self._client = chromadb.PersistentClient(path=str(C.CHROMA_DIR))
                self._client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._col = None
        col = self.col
        if reset is False and col.count() > 0:
            print(f"[retriever] 已有 {col.count()} 条，跳过")
            return col.count()

        B = 64
        for i in range(0, len(records), B):
            batch = records[i : i + B]
            ids = [r["id"] for r in batch]
            docs = [r["content"] for r in batch]
            metas = [
                {
                    "type": r["type"],
                    "title": r["title"],
                    "source": r["source"],
                    "chapter": str(r.get("chapter", "")),
                    "year": r.get("year") if r.get("year") is not None else -1,
                    "quality": float(r.get("quality", 1.0)),
                }
                for r in batch
            ]
            embs = self.embed(docs, is_query=False)
            col.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
            print(f"  indexed {min(i + B, len(records))}/{len(records)}", flush=True)
        return col.count()

    def add_records(self, records: list[dict]) -> int:
        """增量追加记录到当前 collection，并失效 BM25 缓存。"""
        if not records:
            return self.col.count()
        col: Any = self.col
        batch_size = 64
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            ids = [r["id"] for r in batch]
            docs = [r["content"] for r in batch]
            metas = [
                {
                    "type": str(r.get("type", "note")),
                    "title": str(r.get("title", "")),
                    "source": str(r.get("source", "")),
                    "chapter": str(r.get("chapter", "")),
                    "year": r.get("year") if r.get("year") is not None else -1,
                    "quality": float(r.get("quality", 1.0)),
                }
                for r in batch
            ]
            embs = self.embed(docs, is_query=False)
            col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        self.invalidate_bm25()
        return col.count()

    def invalidate_bm25(self) -> None:
        self._bm25 = None
        self._records = None

    # ---------------- 混合检索 ----------------
    def _ensure_bm25(self):
        """按需构建 BM25 索引（与 Chroma 中的语料对齐）。"""
        if self._bm25 is not None:
            return
        from backend.hybrid import BM25Index

        recs = load_corpus(self.corpus_path)
        # 只对入库过的记录建索引（保持与 collection 一致）
        ids = set(self.col.get()["ids"]) if self.col.count() else set()
        recs = [r for r in recs if r["id"] in ids] if ids else recs
        self._records = recs
        self._bm25 = BM25Index([r["content"] for r in recs])

    def search(
        self,
        query: str,
        top_k: int = None,
        type_filter: str | None = None,
        hybrid: bool | None = None,
    ) -> list[dict]:
        """检索入口。hybrid 默认读 config.USE_HYBRID。"""
        use_hybrid = C.USE_HYBRID if hybrid is None else hybrid
        if not use_hybrid:
            return self._search_vector(query, top_k, type_filter)

        from backend.hybrid import rrf_fuse

        top_k = top_k or C.DEFAULT_TOP_K
        # 两路各取更多候选再融合，避免早期截断丢失正确答案
        pool = max(top_k * 4, 20)
        vec = self._search_vector(query, pool, type_filter)
        self._ensure_bm25()
        bm = self._bm25.search(query, top_k=pool)
        bm_hits = [(self._records[i], s) for i, s in bm]
        if type_filter:
            bm_hits = [(r, s) for r, s in bm_hits if r.get("type") == type_filter]
        fused = rrf_fuse(vec, bm_hits, k=C.RRF_K, w_vec=C.RRF_W_VEC, w_bm25=C.RRF_W_BM25)[:top_k]

        # 关键：RRF 只给排序，不给相似度。而 insufficient 判定需要「真实的余弦相似度」。
        # 仅靠 BM25 召回的条目没有向量分数，若沿用 0.0 会被误判为「资料不足」。
        # 因此对缺分的候选单独编码回算 —— 通常只有 0~2 条，开销可忽略。
        need = [e for e in fused if not e.get("score")]
        if need:
            embs = self.embed([e["content"] for e in need], is_query=False)
            qv = self.embed([query], is_query=True)[0]
            for e, ev in zip(need, embs, strict=True):
                dot = sum(a * b for a, b in zip(qv, ev, strict=True))
                e["score"] = round(max(0.0, min(1.0, dot)), 4)
        for e in fused:
            e["score"] = round(float(e.get("score") or 0.0), 4)
            e["relevance"] = round(float(e.get("rrf") or 0.0), 6)
        # 排序依据是 RRF，因此用 relevance 排序；score(cosine) 仅供判定与展示。
        # 两者顺序不一致是正常的（RRF 融合了两路排名），不要强行让 score 单调。
        fused.sort(key=lambda e: -e["relevance"])
        return fused

    # ---------------- 纯向量检索（原实现）----------------
    def _search_vector(
        self, query: str, top_k: int = None, type_filter: str | None = None
    ) -> list[dict]:
        top_k = top_k or C.DEFAULT_TOP_K
        qe = self.embed([query], is_query=True)
        where = {"type": type_filter} if type_filter else None
        res = self.col.query(
            query_embeddings=qe,
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        out: list[dict[str, Any]] = []
        if not res or not res.get("ids") or not res["ids"][0]:
            return out
        for i, _id in enumerate(res["ids"][0]):
            dist = res["distances"][0][i]
            # Chroma cosine space 返回的 dist = 1 - cos_sim，直接还原成余弦相似度。
            # 注意：BGE 中文模型的相关文本 cos 通常落在 0.3~0.75，
            # 早期版本错误地除以 2 压缩到 [0,1]，导致「无关问题」和「高度相关」
            # 的分差被压扁，拒答阈值失效。此处已修正。
            sim = max(0.0, 1.0 - float(dist))
            md = res["metadatas"][0][i] or {}
            out.append(
                {
                    "id": _id,
                    "content": res["documents"][0][i],
                    "title": md.get("title", ""),
                    "source": md.get("source", ""),
                    "type": md.get("type", ""),
                    "chapter": md.get("chapter", ""),
                    "year": md.get("year", -1),
                    "quality": md.get("quality", 1.0),
                    "score": round(sim, 4),
                }
            )
        return out

    def stats(self) -> dict:
        col = self.col
        n = col.count()
        return {
            "collection": self.collection_name,
            "count": n,
            "embed_model": self.embed_model_name,
            "dim": C.EMBED_DIM,
        }


def load_corpus(path: Path | None = None) -> list[dict]:
    p = path or C.CORPUS_JSONL
    recs = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--topk", type=int, default=5)
    a = ap.parse_args()

    rt = Retriever()
    if a.build:
        recs = load_corpus()
        print(f"语料 {len(recs)} 条，开始入库…")
        n = rt.index(recs, reset=True)
        print(f"[OK] 入库 {n} 条 -> {C.CHROMA_DIR}")
        print(rt.stats())
    if a.query:
        for h in rt.search(a.query, a.topk):
            print(f"[{h['score']:.3f}] {h['title']} :: {h['content'][:80]}…")
