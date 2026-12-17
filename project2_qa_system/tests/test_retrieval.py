"""检索链路测试：BM25 / RRF 融合 / 混合检索 / 拒答阈值。

为什么这些要测：
  1. RRF 的加权是项目里唯一「凭实测调出来的魔数」（w_vec=1.0 vs w_bm25=0.35），
     改语料或改分词后行为会漂，必须有断言兜住。
  2. insufficient 判定直接决定「会不会编造」，是课程硬性要求，不能只靠人工点。
  3. 评测集的 hit@k 是报告 §4.4 的数字来源，落成用例后每次改动都能复算。
"""

from __future__ import annotations

import json
from pathlib import Path

import config as C
import pytest
from backend.hybrid import BM25Index, rrf_fuse

QUERIES = Path(__file__).resolve().parents[1] / "data" / "exp_queries.jsonl"


def _load_queries() -> list[dict]:
    with open(QUERIES, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- BM25
def test_bm25_ranks_exact_term_first():
    docs = [
        "单位阶跃信号 u(t) 在 t=0 处跳变，t<0 时为 0。",
        "傅里叶变换把时域信号映射到频域。",
        "卷积积分用于求线性时不变系统的零状态响应。",
    ]
    idx = BM25Index(docs)
    hits = idx.search("阶跃信号", top_k=3)
    assert hits, "BM25 未召回任何结果"
    assert hits[0][0] == 0, "精确词命中的文档应排第一"


def test_bm25_no_match_returns_empty():
    idx = BM25Index(["单位阶跃信号", "傅里叶变换"])
    assert idx.search("红烧肉") == []


def test_bm25_scores_descending():
    docs = ["卷积 卷积 卷积", "卷积", "傅里叶"]
    hits = BM25Index(docs).search("卷积", top_k=3)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------- RRF
def _hit(i: str, **kw) -> dict:
    return {"id": i, "content": f"doc {i}", "title": i, "source": "", "type": "chapter", **kw}


def test_rrf_weighted_suppresses_bm25_only_items():
    """加权 RRF 真正压的是「BM25 独有召回项」，不是「两路都出现」的项。

    config 里 w_vec=1.0 / w_bm25=0.35 的作用：
    向量路 top1（v1）必须稳胜 BM25 独有 top1（bm1）——
    等权时两者 RRF 完全相同（都是 1/(k+1)），BM25 的噪声词会顶掉语义正确项，
    这就是当年 hit@5 从 0.750 掉到 0.667 的机制。

    注意：两路都出现的项（both）拿两份分，加权后仍排第一 —— 这是 RRF 的固有性质，
    不是 bug，不要在断言里假装它会掉下去。
    """
    vec = [_hit("v1"), _hit("both")]
    bm25 = [(_hit("bm1"), 9.0), (_hit("both"), 1.0)]
    fused = rrf_fuse(vec, bm25, k=60, w_vec=1.0, w_bm25=0.35)
    by_id = {e["id"]: e["rrf"] for e in fused}
    assert by_id["v1"] > by_id["bm1"], "向量路 top1 必须压过 BM25 独有项"
    assert by_id["v1"] / by_id["bm1"] > 2.5, "w_bm25=0.35 的压制倍数不对"


def test_rrf_equal_weight_ties_vector_and_bm25_only():
    """等权时向量路 top1 与 BM25 独有 top1 分数完全相同 —— 加权就是为破这个平局。"""
    vec = [_hit("v1")]
    bm25 = [(_hit("bm1"), 9.0)]
    eq = {e["id"]: e["rrf"] for e in rrf_fuse(vec, bm25, k=60, w_vec=1.0, w_bm25=1.0)}
    assert eq["v1"] == pytest.approx(eq["bm1"])
    w = {e["id"]: e["rrf"] for e in rrf_fuse(vec, bm25, k=60, w_vec=1.0, w_bm25=0.35)}
    assert w["v1"] > w["bm1"]


def test_rrf_equal_weight_favors_two_path_items():
    """等权 RRF 会让「两路都出现」的项反超 —— 这就是当年 hit@5 掉点的机制。"""
    vec = [_hit("v1"), _hit("both")]
    bm25 = [(_hit("bm1"), 9.0), (_hit("both"), 1.0)]
    fused = rrf_fuse(vec, bm25, k=60, w_vec=1.0, w_bm25=1.0)
    assert fused[0]["id"] == "both"


def test_rrf_marks_provenance():
    fused = rrf_fuse([_hit("a")], [(_hit("b"), 1.0)])
    by_id = {e["id"]: e for e in fused}
    assert by_id["a"]["from_vec"] == 1 and by_id["a"]["from_bm25"] == 0
    assert by_id["b"]["from_vec"] == 0 and by_id["b"]["from_bm25"] == 1
    assert all(e["rrf"] > 0 for e in fused)


def test_rrf_bm25_only_hit_has_zero_score():
    """BM25 独有召回项没有余弦分 —— 上层必须回算，否则会被误判为资料不足。"""
    fused = rrf_fuse([], [(_hit("b"), 1.0)])
    assert fused[0]["score"] == 0.0


# ---------------------------------------------------------------- 混合检索
@pytest.fixture(scope="module")
def rt():
    from backend.retriever import Retriever

    return Retriever()


def test_hybrid_recall_fills_cosine_for_all_hits(rt):
    """混合检索返回的每条都必须带真实余弦分（>0），不能留 0.0。"""
    hits = rt.search("卷积积分的定义", top_k=5)
    assert hits
    assert len(hits) <= 5
    for h in hits:
        assert 0.0 <= h["score"] <= 1.0
        assert h["score"] > 0.0, f"缺余弦分: {h['title']}"


def test_hybrid_sorted_by_relevance(rt):
    hits = rt.search("傅里叶变换", top_k=5)
    rel = [h["relevance"] for h in hits]
    assert rel == sorted(rel, reverse=True), "应按 RRF relevance 降序"


def test_type_filter_works_in_hybrid(rt):
    for t in ("chapter", "exam"):
        hits = rt.search("卷积", top_k=5, type_filter=t)
        assert hits, f"{t} 过滤后为空"
        assert all(h["type"] == t for h in hits), f"{t} 过滤失效"


def test_pure_vector_mode_still_works(rt):
    hits = rt.search("单位阶跃信号", top_k=3, hybrid=False)
    assert hits and all(h["type"] for h in hits)


# ---------------------------------------------------------------- 评测集
def test_eval_set_hit_at_k(rt):
    """正式评测集（30 题，27 正 + 3 负）的检索命中率下限。

    数字来自 exp_queries_实测结果.md：hit@1=0.926 / hit@3=1.000 / hit@5=1.000。
    这里取下限（允许小幅波动），一旦跌破说明检索链路被改坏。
    """
    pos = [q for q in _load_queries() if q["gold_chapters"]]
    assert len(pos) >= 20

    hit1 = hit3 = 0
    for q in pos:
        gold = set(q["gold_chapters"])
        chapters = [h["chapter"] for h in rt.search(q["query"], top_k=5)]
        if chapters and chapters[0] in gold:
            hit1 += 1
        if any(c in gold for c in chapters[:3]):
            hit3 += 1

    assert hit3 / len(pos) >= 0.95, f"hit@3 跌到 {hit3 / len(pos):.3f}"
    assert hit1 / len(pos) >= 0.85, f"hit@1 跌到 {hit1 / len(pos):.3f}"


def test_eval_set_no_chapter_nine():
    """语料里没有第 9 章，金标不能标 9（否则评测永远 miss）。"""
    for q in _load_queries():
        assert "9" not in q["gold_chapters"], f"{q['id']} 标了不存在的 ch9"


def test_eval_set_schema():
    qs = _load_queries()
    assert len(qs) >= 25
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)), "id 重复"
    for q in qs:
        assert set(q) == {"id", "query", "gold_chapters"}
        assert isinstance(q["gold_chapters"], list)
        assert q["query"].strip()
    # 必须含负例（拒答能力是课程硬性得分点）
    assert any(not q["gold_chapters"] for q in qs), "评测集缺少负例"


# ---------------------------------------------------------------- 拒答阈值
def test_insufficient_threshold_on_out_of_scope(rt):
    """超纲问题（语料零覆盖）的最高分应低于阈值。

    实测：红烧肉 0.3573 / 今天天气 0.4179 / 英语口语 0.4006，阈值 0.46。
    注意这条只保证「典型超纲能拒」，不保证全部 —— 语料词面重叠型的
    误放行（如「量子计算机」0.5004）是已知原理性盲区，见 AGENTS.md §5。
    """
    for q in ("红烧肉怎么做", "今天天气怎么样", "怎么学习英语口语"):
        top = rt.search(q, top_k=1)[0]["score"]
        assert top < C.INSUFFICIENT_SCORE, f"{q} 分数 {top} 高于阈值 {C.INSUFFICIENT_SCORE}"


def test_in_scope_scores_above_threshold(rt):
    """在纲问题的最高分应高于阈值，否则会误拒答。

    ⚠️ 只用评测集里的正例来断言，不要用自造问题。
    实测反例：自造问题「什么是单位阶跃信号？」top1 只有 0.4387 < 0.46，
    会被判拒答；而评测集 27 个正例 top1 最低 0.5269，全部安全。
    根因是评测集的问题按教材正文自采样、用词与语料高度重合（见 data/exp_queries.md），
    自造口语化问题会掉出阈值 —— 这是评测集偏乐观的已知局限，不是阈值算错。
    """
    pos = [q for q in _load_queries() if q["gold_chapters"]]
    low = []
    for q in pos:
        top = rt.search(q["query"], top_k=1)[0]["score"]
        if top < C.INSUFFICIENT_SCORE:
            low.append((q["id"], q["query"], top))
    assert not low, f"以下正例会被误拒答: {low}"
