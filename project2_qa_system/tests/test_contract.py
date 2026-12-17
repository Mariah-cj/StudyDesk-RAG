"""API 契约测试（契约 v1.0，FROZEN）。

覆盖点：
  1. 四个端点的正常路径返回结构；
  2. 契约 §0 的反直觉约定：任何错误都返回 HTTP 200 + {"error":{"code","message"}}，
     而不是 RESTful 的 4xx/5xx —— 前端按此实现，实现必须跟随；
  3. 参数边界（top_k / min_score / 空串 / 超长）；
  4. 前端 dist 同源托管（答辩「一条命令起服务」的前提）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


def _err(resp) -> dict:
    """断言错误响应符合契约结构，返回 error 体。"""
    assert resp.status_code == 200, f"契约要求 HTTP 200，实际 {resp.status_code}"
    body = resp.json()
    assert "error" in body, f"缺少 error 字段: {body}"
    err = body["error"]
    assert set(err) >= {"code", "message"}, f"error 结构不符: {err}"
    assert isinstance(err["code"], str) and err["code"]
    assert isinstance(err["message"], str) and err["message"]
    return err


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model" in body and body["model"]
    # 向量库必须真的入库过，不能是 error 态
    assert body["vectorstore"].startswith("chroma:"), body["vectorstore"]
    assert "error(" not in body["vectorstore"], body["vectorstore"]


def test_corpus_stats(client, corpus):
    r = client.get("/api/corpus/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == len(corpus)
    assert body["chapter"] + body["exam"] == body["total"]
    assert body["chapter"] > 0 and body["exam"] > 0
    # 章号必须是字符串列表（前端按字符串渲染）
    assert all(isinstance(c, str) for c in body["chapters"])


def test_search_ok(client):
    r = client.post("/api/search", json={"query": "单位阶跃信号", "top_k": 5})
    assert r.status_code == 200
    items = r.json()["items"]
    assert items, "正常查询不应返回空结果"
    assert len(items) <= 5
    for it in items:
        assert set(it) >= {"title", "content", "source", "score", "type", "chapter"}
        assert 0.0 <= it["score"] <= 1.0, f"score 越界: {it['score']}"
        assert it["content"], "content 不应为空"
    # 契约 §2：items 按 score 降序
    scores = [it["score"] for it in items]
    assert scores == sorted(scores, reverse=True), f"未按 score 降序: {scores}"


def test_search_type_filter(client):
    r = client.post("/api/search", json={"query": "傅里叶变换", "top_k": 5, "type": "exam"})
    assert r.status_code == 200
    for it in r.json()["items"]:
        assert it["type"] == "exam", f"type 过滤失效: {it['type']}"


def test_search_min_score_filters(client):
    lo = client.post("/api/search", json={"query": "卷积积分", "top_k": 10}).json()["items"]
    hi = client.post(
        "/api/search", json={"query": "卷积积分", "top_k": 10, "min_score": 0.45}
    ).json()["items"]
    assert len(hi) <= len(lo)
    for it in hi:
        assert it["score"] >= 0.45, f"min_score 未生效: {it['score']}"


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 21},
        {"query": "x", "min_score": -0.1},
        {"query": "x", "min_score": 1.5},
        {"query": "x" * 2001},
        {},
    ],
)
def test_search_invalid_argument(client, payload):
    _err(client.post("/api/search", json=payload))


def test_qa_ok(client):
    r = client.post("/api/qa", json={"question": "什么是单位阶跃信号？"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"answer", "sources", "insufficient", "latency_ms"}
    assert isinstance(body["insufficient"], bool)
    assert isinstance(body["answer"], str) and body["answer"]
    assert isinstance(body["latency_ms"], int) and body["latency_ms"] >= 0
    for s in body["sources"]:
        assert set(s) >= {"title", "snippet", "score"}
        assert len(s["snippet"]) <= 120, "snippet 应按契约截断到 120 字"


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "x" * 2001}, {}])
def test_qa_invalid_argument(client, payload):
    _err(client.post("/api/qa", json=payload))


def test_mistake_ok(client):
    r = client.post(
        "/api/mistake",
        json={"wrong_answer": "求 x(t)=u(t)-u(t-2) 的傅里叶变换", "user_answer": "1-e^{-2jw}"},
    )
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"analysis", "similar", "latency_ms"}
    assert body["analysis"]
    for s in body["similar"]:
        assert set(s) >= {"title", "source", "score"}


@pytest.mark.parametrize(
    "payload",
    [
        {"wrong_answer": ""},
        {"wrong_answer": "x" * 4001},
        {},
    ],
)
def test_mistake_invalid_argument(client, payload):
    _err(client.post("/api/mistake", json=payload))


def test_unknown_route_returns_error_not_html(client):
    """未知 /api 路径不能落到前端 index.html（否则前端会把 HTML 当 JSON 解析）。"""
    r = client.get("/api/__not_exist__")
    assert r.status_code == 200
    err = r.json()["error"]
    assert err["code"] == "INTERNAL_ERROR" or err["code"] == "NOT_FOUND"


@pytest.mark.skipif(not DIST.is_dir(), reason="前端 dist 未构建")
def test_frontend_mounted(client):
    """dist 由后端同源托管：GET / 返回 index.html，assets 可取。"""
    r = client.get("/")
    assert r.status_code == 200
    assert '<div id="app">' in r.text or "<script" in r.text
    assert r.headers["content-type"].startswith("text/html")

    index = (DIST / "index.html").read_text(encoding="utf-8")
    import re

    m = re.search(r'src="(/assets/[^"]+\.js)"', index)
    assert m, "index.html 里找不到 js 入口"
    js = client.get(m.group(1))
    assert js.status_code == 200
    assert len(js.content) > 100_000, "前端 bundle 尺寸异常"


def test_api_routes_not_shadowed_by_static(client):
    """StaticFiles 挂在 / 之后，必须不能吃掉 /api/*。"""
    for path in ("/api/health", "/api/corpus/stats"):
        r = client.get(path)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/json")
