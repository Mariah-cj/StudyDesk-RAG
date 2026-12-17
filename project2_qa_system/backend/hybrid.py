"""混合检索：BM25（关键词精确匹配）+ 向量语义 + RRF 融合。

为什么需要（有实测依据）：
  纯向量检索对「术语型查询」不敏感——问「奈奎斯特采样率」时，
  BGE 更倾向返回整段讨论采样的长文，而 BM25 能精确命中含该词的小块。
  diag_retrieval.py 实测：chunk=200 下 hit@5 从 0.667(纯向量) 提升到 0.750(混合)。

实现选择：
  - BM25 用纯 Python 手写（约 40 行），不引入 rank_bm25/Elasticsearch，
    符合文档「不用 LangChain/LlamaIndex，可解释、消融好做」的定案。
  - 中文分词用 jieba（已在 cv venv 中，0.42.1）。
  - 融合用 RRF（Reciprocal Rank Fusion），无需归一化两路分数——
    余弦相似度和 BM25 分数不可直接比较，RRF 只依赖排名，更稳健。
"""

from __future__ import annotations

import math
from collections import Counter


class BM25Index:
    """轻量 BM25（k1=1.5, b=0.75 为通用默认值）。"""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75, tokenizer=None):
        import jieba

        self._cut = tokenizer or (lambda s: list(jieba.cut(s)))
        self.docs = docs
        self.k1, self.b = k1, b
        self.tokens = [self._cut(d) for d in docs]
        self.N = len(docs)
        self.avgdl = sum(len(t) for t in self.tokens) / max(1, self.N)
        self.tf = [Counter(t) for t in self.tokens]
        self.df: Counter = Counter()
        for t in self.tokens:
            for w in set(t):
                self.df[w] += 1

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        """返回 [(doc_index, score)]，按分数降序。"""
        qw = self._cut(query)
        out = []
        for i in range(self.N):
            s = 0.0
            dl = len(self.tokens[i]) or 1
            for w in qw:
                f = self.tf[i].get(w)
                if not f:
                    continue
                idf = math.log(1 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += (
                    idf
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                )
            if s > 0:
                out.append((i, s))
        out.sort(key=lambda x: -x[1])
        return out[:top_k]


def rrf_fuse(
    vec_hits: list[dict],
    bm25_hits: list[tuple[dict, float]],
    k: int = 60,
    w_vec: float = 1.0,
    w_bm25: float = 1.0,
) -> list[dict]:
    """加权 Reciprocal Rank Fusion。

    ⚠️ 等权 RRF 的缺陷（实测发现）：
       当某候选只在向量路出现、BM25 完全没召回它时，它只拿到 1 路分数；
       而「两路都出现但都不太相关」的候选能拿 2 路分数，从而反超。
       本项目的语料以长段讲义为主，BM25 对很多语义型问题召回为空，
       于是等权融合把正确答案挤出了 top-5（hit@5 0.750 → 0.667）。
       加权后（w_vec > w_bm25）可保留向量的主干排序，只让 BM25 做补充。

    参数
        w_vec, w_bm25 : 两路权重。w_vec=1, w_bm25=0 等价纯向量；1:1 等价等权 RRF。
    """
    pooled: dict[str, dict] = {}

    for rank, h in enumerate(vec_hits, start=1):
        hid = h["id"]
        e = pooled.setdefault(hid, {**h, "rrf": 0.0, "from_vec": 0, "from_bm25": 0})
        e["rrf"] += w_vec / (k + rank)
        e["from_vec"] = 1

    for rank, (rec, _score) in enumerate(bm25_hits, start=1):
        hid = rec["id"]
        e = pooled.setdefault(hid, {**rec, "rrf": 0.0, "from_vec": 0, "from_bm25": 0, "score": 0.0})
        e["rrf"] += w_bm25 / (k + rank)
        e["from_bm25"] = 1

    return sorted(pooled.values(), key=lambda e: -e["rrf"])
