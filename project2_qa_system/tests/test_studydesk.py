"""StudyDesk RAG v1.0 通用化能力测试：
  1. 通用文档解析与切片（Markdown 标题感知 / TXT / JSONL / 质量打分）；
  2. 多知识库隔离生命周期（建库 → 上传文档 → 隔离检索与问答 → 删文档 → 删库）；
  3. SSE 流式问答与错题分析（meta / delta / done 三段事件 + 越界秒拒）；
  4. 动态 Prompt 泛化与 OpenAI 兼容后端工厂。

全部测试在零 GPU / 离线环境下通过 TestClient + ExtractiveGenerator 秒级跑通。
"""

from __future__ import annotations

import json
import uuid

import pytest
from backend.api_llm import OpenAICompatGenerator
from backend.ingest import parse_document, text_quality
from backend.llm import make_generator
from backend.prompt_utils import build_bare_prompt, build_rag_prompt


# ---------------------------------------------------------------- 1. 通用文档解析
def test_parse_markdown_heading_aware():
    md = (
        "# 操作系统\n\n"
        "## 进程与线程\n"
        "进程是资源分配的基本单位，线程是 CPU 调度的基本单位。同一进程内的线程共享地址空间。\n\n"
        "## 死锁条件\n"
        "死锁产生的四个必要条件是互斥、占有并等待、不可剥夺和循环等待。\n"
    )
    recs = parse_document("os_notes.md", md.encode("utf-8"), doc_id="doc_os", doc_type="note")
    assert len(recs) == 2
    assert recs[0]["title"] == "操作系统 / 进程与线程"
    assert recs[0]["chapter"] == "操作系统"
    assert recs[0]["type"] == "note"
    assert recs[1]["title"] == "操作系统 / 死锁条件"
    assert all(r["quality"] > 0.7 for r in recs)


def test_parse_txt_and_jsonl():
    txt = "第一段学习笔记内容足够长以通过最小长度过滤。" * 6
    recs_txt = parse_document(
        "quick.txt", txt.encode("utf-8"), doc_id="doc_t", chunk_size=100, chunk_overlap=20
    )
    assert len(recs_txt) >= 2

    jl = json.dumps({"title": "TCP 三次握手", "content": "SYN -> SYN-ACK -> ACK 建立可靠连接。"})
    recs_jl = parse_document("net.jsonl", jl.encode("utf-8"), doc_id="doc_j", doc_type="doc")
    assert len(recs_jl) == 1
    assert recs_jl[0]["title"] == "TCP 三次握手"


def test_parse_unsupported_extension_raises():
    with pytest.raises(ValueError, match="不支持的文件格式"):
        parse_document("archive.zip", b"PK...", doc_id="doc_x")


def test_text_quality_handles_chinese_and_english_code():
    assert text_quality("FastAPI + ChromaDB 本地私有化 RAG 系统") > 0.8
    assert text_quality("   ") == 0.0


# ---------------------------------------------------------------- 2. 动态 Prompt & OpenAI 工厂
def test_prompt_has_no_hardcoded_subject():
    hits = [
        {"title": "死锁", "source": "os.md", "content": "互斥、占有并等待、不可剥夺、循环等待。"}
    ]
    p = build_rag_prompt("死锁的条件是什么？", hits, task="qa", kb_name="操作系统")
    assert "信号与系统" not in p
    assert "操作系统" in p
    bare = build_bare_prompt("什么是虚拟内存？", kb_name="操作系统")
    assert "信号与系统" not in bare
    assert "操作系统" in bare


def test_make_generator_openai_and_ollama(monkeypatch):
    monkeypatch.setenv("QA_API_BASE", "http://127.0.0.1:11434/v1/chat/completions")
    monkeypatch.setenv("QA_API_MODEL", "qwen2.5:3b")
    g1 = make_generator("openai")
    g2 = make_generator("ollama")
    assert isinstance(g1, OpenAICompatGenerator)
    assert isinstance(g2, OpenAICompatGenerator)
    assert g1.model_id == "qwen2.5:3b"


# ---------------------------------------------------------------- 3. 多知识库 API 端到端生命周期
def test_kb_lifecycle_and_isolated_retrieval(client):
    # 1) 列表应自动确保内置示例库存在
    r_list = client.get("/api/kbs")
    assert r_list.status_code == 200
    assert len(r_list.json()["items"]) >= 1

    # 2) 创建临时测试知识库
    uniq = f"test_os_{uuid.uuid4().hex[:6]}"
    r_create = client.post(
        "/api/kbs",
        json={"name": "操作系统测试库", "description": "临时单测用", "kb_id": uniq},
    )
    assert r_create.status_code == 200
    kb_id = r_create.json()["id"]
    assert kb_id == uniq

    try:
        # 3) 上传 Markdown 文档
        md_content = (
            "# 内存管理\n\n"
            "## 虚拟内存与缺页中断\n"
            "虚拟内存允许进程使用比物理内存更大的地址空间，访问未在内存中的页面时会触发缺页中断（Page Fault）。\n"
        )
        r_up = client.post(
            f"/api/kbs/{kb_id}/upload",
            json={
                "filename": "vm.md",
                "content_text": md_content,
                "doc_type": "note",
                "chunk_size": 250,
            },
        )
        assert r_up.status_code == 200
        up_body = r_up.json()
        assert up_body["chunk_count"] >= 1
        doc_id = up_body["doc_id"]

        # 4) 在该知识库内检索
        r_search = client.post(
            "/api/search",
            json={"query": "缺页中断", "top_k": 3, "kb_id": kb_id},
        )
        assert r_search.status_code == 200
        items = r_search.json()["items"]
        assert items and "缺页中断" in items[0]["content"]

        # 5) 查看文档列表并删除该文档
        r_docs = client.get(f"/api/kbs/{kb_id}/docs")
        assert r_docs.status_code == 200
        assert any(d["doc_id"] == doc_id for d in r_docs.json()["items"])

        r_del_doc = client.delete(f"/api/kbs/{kb_id}/docs/{doc_id}")
        assert r_del_doc.status_code == 200
        assert r_del_doc.json()["deleted_doc_id"] == doc_id
    finally:
        # 6) 清理测试知识库
        r_del = client.delete(f"/api/kbs/{kb_id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] == kb_id


# ---------------------------------------------------------------- 4. SSE 流式接口
def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        ev = "message"
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            events.append((ev, json.loads(data)))
    return events


def test_qa_stream_and_mistake_stream(client):
    r_qa = client.post("/api/qa/stream", json={"question": "什么是单位阶跃信号？"})
    assert r_qa.status_code == 200
    assert "text/event-stream" in r_qa.headers.get("content-type", "")
    evs = _parse_sse(r_qa.text)
    names = [n for n, _ in evs]
    assert names[0] == "meta"
    assert "delta" in names
    assert names[-1] == "done"

    # 越界问题应走流式秒拒
    r_ood = client.post("/api/qa/stream", json={"question": "帮我订一张明天去北京的机票"})
    evs_ood = _parse_sse(r_ood.text)
    assert evs_ood[0][0] == "meta" and evs_ood[0][1]["insufficient"] is True
    assert evs_ood[-1][0] == "done" and evs_ood[-1][1]["insufficient"] is True

    # 错题流式分析
    r_mk = client.post(
        "/api/mistake/stream",
        json={"wrong_answer": "卷积积分不满足交换律", "user_answer": "我觉得不满足"},
    )
    assert r_mk.status_code == 200
    evs_mk = _parse_sse(r_mk.text)
    assert evs_mk[0][0] == "meta" and "similar" in evs_mk[0][1]
    assert evs_mk[-1][0] == "done" and "analysis" in evs_mk[-1][1]
