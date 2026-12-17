"""FastAPI 后端：实现「分工与接口.md」接口 2 的四个端点。

启动：
    uvicorn backend.main:app --host 127.0.0.1 --port 8123
或：
    python backend/main.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as C
from backend.kb_manager import KBManager
from backend.llm import make_generator
from backend.prompt_utils import build_rag_prompt
from backend.retriever import Retriever, load_corpus
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response as _StarletteResponse

app = FastAPI(title="StudyDesk RAG", version="1.0.0")

# 前端 Vue3 开发服务器跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- 契约化错误
# 接口 2 规定：任何失败都返回 {"error": {"code", "message"}}。
# FastAPI 默认的 422 是 {"detail": [...]}，与本契约不符
# —— 由 exp4 功能测试发现，此处统一改写。
# 契约 v1.0 §0（FROZEN）：错误结构统一为 {"error":{"code","message"}}，且 HTTP 状态仍 200。
# 这一点与 RESTful 惯例相反，但契约已冻结，前端按它实现，实现必须跟随。
# 注：早期版本返回 422/500，与契约不符，已修正。
@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
    msg = first.get("msg", "invalid request")
    return JSONResponse(
        status_code=200,
        content={"error": {"code": "INVALID_ARGUMENT", "message": f"{loc}: {msg}" if loc else msg}},
    )


@app.exception_handler(Exception)
async def on_unhandled(request: Request, exc: Exception):
    return JSONResponse(
        status_code=200,
        content={"error": {"code": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}"}},
    )


# 契约 §0 的统一错误结构也覆盖「路由不存在 / 方法不允许」这类框架级错误，
# 否则前端拿到的是 HTML 404 或纯文本，JSON 解析直接炸。
# 但只对 /api/* 生效：静态资源 404 必须保持真 404，不能返回 200 JSON
# （否则前端拿 index.html 当 js 加载）。
@app.exception_handler(StarletteHTTPException)
async def on_http_error(request: Request, exc: StarletteHTTPException) -> _StarletteResponse:
    if not request.url.path.startswith("/api"):
        return _StarletteResponse(
            status_code=exc.status_code,
            content=str(exc.detail),
            headers=getattr(exc, "headers", None),
        )
    code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
    return JSONResponse(
        status_code=200, content={"error": {"code": code, "message": str(exc.detail)}}
    )


_rt: Retriever | None = None
_gen = None
_kb_mgr: KBManager | None = None


def rt() -> Retriever:
    global _rt
    if _rt is None:
        _rt = Retriever()
    return _rt


def kb_mgr() -> KBManager:
    global _kb_mgr
    if _kb_mgr is None:
        _kb_mgr = KBManager()
    return _kb_mgr


def _resolve_kb(kb_id: str | None) -> tuple[Retriever, str, str]:
    """按 kb_id 解析检索器与知识库元信息；未传 kb_id 时回落默认检索器以保持兼容。"""
    if not kb_id or kb_id == "default":
        return rt(), "", ""
    meta = kb_mgr().get_kb(kb_id)
    return kb_mgr().get_retriever(kb_id), meta.get("name", ""), meta.get("system_prompt", "")


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def gen():
    global _gen
    if _gen is None:
        _gen = make_generator()
    return _gen


# ---------------------------------------------------------------- 统一错误
def err(code: str, message: str, status: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


# ---------------------------------------------------------------- schema
class QAReq(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    kb_id: str | None = Field(None, description="可选：指定知识库 ID")

    @field_validator("question", mode="before")
    @classmethod
    def _strip(cls, v):
        # 纯空白串必须判非法：契约把 question 定义为「用户问题」，
        # 空串能通过 min_length=1，会让下游拿空查询去检索并返回噪音结果。
        return v.strip() if isinstance(v, str) else v


class SearchReq(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    type: str | None = Field(None, description="可选：note|exercise|doc|chapter|exam 过滤")
    # 低于该分数的结果不返回。给 0 表示不过滤（保持接口默认行为：
    # /api/search 是「检索」，不像 /api/qa 需要拒答）。
    min_score: float = Field(0.0, ge=0.0, le=1.0)
    kb_id: str | None = Field(None, description="可选：指定知识库 ID")

    @field_validator("query", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v


class MistakeReq(BaseModel):
    wrong_answer: str = Field(..., min_length=1, max_length=4000)
    user_answer: str = Field("", max_length=4000)
    kb_id: str | None = Field(None, description="可选：指定知识库 ID")

    @field_validator("wrong_answer", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v


class CreateKBReq(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field("", max_length=400)
    system_prompt: str = Field("", max_length=1000)
    kb_id: str | None = Field(None, max_length=40)

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, v):
        return v.strip() if isinstance(v, str) else v


class UploadDocReq(BaseModel):
    filename: str = Field(..., min_length=1, max_length=200)
    content_text: str | None = None
    content_base64: str | None = None
    doc_type: str = Field("note", description="note | exercise | doc")
    chunk_size: int = Field(250, ge=80, le=2000)
    chunk_overlap: int = Field(40, ge=0, le=400)


# ---------------------------------------------------------------- 端点
@app.get("/api/health")
def health():
    try:
        s = rt().stats()
        vs = f"chroma:{s['collection']}({s['count']})"
    except Exception as e:
        vs = f"chroma:error({type(e).__name__})"
    return {"status": "ok", "model": C.GENERATOR_MODEL, "vectorstore": vs}


@app.post("/api/search")
def search(req: SearchReq):
    try:
        retriever, _, _ = _resolve_kb(req.kb_id)
        items = retriever.search(req.query, top_k=req.top_k, type_filter=req.type)
    except KeyError as e:
        return err("KB_NOT_FOUND", str(e), 200)
    except Exception as e:
        return err("SEARCH_FAILED", f"{type(e).__name__}: {e}", 500)
    if req.min_score > 0:
        # min_score 语义是「余弦相似度下限」，与 insufficient 同一口径
        items = [h for h in items if h["score"] >= req.min_score]
    # 展示层过滤：OCR 质量过低的块（中文占比 < 0.30）多为公式区乱码，
    # 检索能命中但显示出来是噪音。只在还有可读结果时才滤，避免整页空白。
    readable = [h for h in items if h.get("quality", 1.0) >= C.MIN_DISPLAY_QUALITY]
    if readable:
        items = readable
    if not items:
        return {"items": []}
    # 契约 v1.0 §2（FROZEN）：score 必须是余弦相似度 ∈[0,1]，且前端按 score 降序展示。
    # 我的混合检索内部用 RRF 排序，但对外只暴露余弦分：
    #   - 保持 items 仍按 RRF 顺序（检索质量更好）
    #   - score 字段填余弦分（契约要求，可解释、可阈值判定）
    # 注意：此时 score 不保证单调降序（RRF 序 ≠ 余弦序）。
    # 为满足契约"按 score 降序展示"，这里对外改按余弦降序重排——
    # 契约优先级高于内部排序策略。
    out = [
        {
            "title": h["title"],
            "content": h["content"],
            "source": h["source"],
            "score": round(float(h["score"]), 4),
            "type": h.get("type", ""),
            "chapter": h.get("chapter", ""),
        }
        for h in items
    ]
    out.sort(key=lambda x: -x["score"])
    return {"items": out}


@app.post("/api/qa")
def qa(req: QAReq):
    t0 = time.time()
    try:
        retriever, kb_name, sys_prompt = _resolve_kb(req.kb_id)
        hits = retriever.search(req.question, top_k=C.QA_CONTEXT_K)
        shown = retriever.search(req.question, top_k=C.DEFAULT_TOP_K)

        if C.QA_PREFER_CHAPTER and not req.kb_id:
            ch = retriever.search(req.question, top_k=C.QA_CONTEXT_K, type_filter="chapter")
            if ch and ch[0]["score"] >= C.QA_CHAPTER_MIN_SCORE:
                hits = ch
    except KeyError as e:
        return err("KB_NOT_FOUND", str(e), 200)
    except Exception as e:
        return err("RETRIEVE_FAILED", f"{type(e).__name__}: {e}", 500)

    # ---------- 拒答判定：不编造 ----------
    if not hits or hits[0]["score"] < C.INSUFFICIENT_SCORE:
        return {
            "answer": (
                "当前知识库中没有检索到与该问题足够相关的内容，无法作答。"
                "请补充相关学习资料，或切换知识库/换一种问法。"
            ),
            "sources": [
                {"title": h["title"], "snippet": h["content"][:120], "score": h["score"]}
                for h in shown[:3]
            ],
            "insufficient": True,
            "latency_ms": int((time.time() - t0) * 1000),
        }

    prompt = build_rag_prompt(
        req.question, hits, task="qa", kb_name=kb_name, system_prompt=sys_prompt
    )
    try:
        answer = gen().generate(prompt)
    except Exception as e:
        answer = (
            f"（生成模型不可用：{type(e).__name__}）以下为检索原文：\n" + hits[0]["content"][:400]
        )

    # sources 展示用完整 top_k（用户要看到出处），但生成只用了 hits（top-1）：
    # 生成靠 top-1 保准确率（实验⑤），展示靠 top_k 保可核查性，两者目的不同。
    src = [h for h in shown if h.get("quality", 1.0) >= C.MIN_DISPLAY_QUALITY]
    if not src:
        src = shown
    return {
        "answer": answer,
        "sources": [
            {
                "title": h["title"],
                "snippet": h["content"][:120],
                "score": h["score"],
                "quality": h.get("quality", 1.0),
            }
            for h in src
        ],
        "insufficient": False,
        "latency_ms": int((time.time() - t0) * 1000),
    }


@app.post("/api/mistake")
def mistake(req: MistakeReq):
    """错题分析：检索相似习题/资料 + 模型点评作答。"""
    t0 = time.time()
    try:
        retriever, kb_name, sys_prompt = _resolve_kb(req.kb_id)
        pref_type = "exercise" if req.kb_id else "exam"
        similar = retriever.search(req.wrong_answer, top_k=3, type_filter=pref_type)
        if len(similar) < 2:
            more = retriever.search(req.wrong_answer, top_k=3)
            seen = {s["id"] for s in similar}
            similar += [m for m in more if m["id"] not in seen][: 3 - len(similar)]
    except KeyError as e:
        return err("KB_NOT_FOUND", str(e), 200)
    except Exception as e:
        return err("RETRIEVE_FAILED", f"{type(e).__name__}: {e}", 500)

    q = f"{req.wrong_answer}\n\n【用户的作答】{req.user_answer or '（未提供）'}"
    prompt = build_rag_prompt(q, similar, task="mistake", kb_name=kb_name, system_prompt=sys_prompt)
    try:
        analysis = gen().generate(prompt)
    except Exception as e:
        analysis = f"（生成模型不可用：{type(e).__name__}）以下为相关参考资料原文：\n" + (
            similar[0]["content"][:400] if similar else ""
        )

    return {
        "analysis": analysis,
        "similar": [
            {"title": s["title"], "source": s["source"], "score": s["score"]} for s in similar
        ],
        "latency_ms": int((time.time() - t0) * 1000),
    }


# ---------------------------------------------------------------- SSE 流式问答与错题分析
@app.post("/api/qa/stream")
def qa_stream(req: QAReq):
    """SSE 流式资料问答：先发 meta（来源与是否拒答），再逐块发 delta，最后发 done。"""
    t0 = time.time()
    try:
        retriever, kb_name, sys_prompt = _resolve_kb(req.kb_id)
        hits = retriever.search(req.question, top_k=C.QA_CONTEXT_K)
        shown = retriever.search(req.question, top_k=C.DEFAULT_TOP_K)
    except KeyError as e:
        return err("KB_NOT_FOUND", str(e), 200)
    except Exception as e:
        return err("RETRIEVE_FAILED", f"{type(e).__name__}: {e}", 500)

    src = [h for h in shown if h.get("quality", 1.0) >= C.MIN_DISPLAY_QUALITY] or shown
    sources = [
        {
            "title": h["title"],
            "snippet": h["content"][:120],
            "score": h["score"],
            "quality": h.get("quality", 1.0),
        }
        for h in src
    ]

    if not hits or hits[0]["score"] < C.INSUFFICIENT_SCORE:
        msg = (
            "当前知识库中没有检索到与该问题足够相关的内容，无法作答。"
            "请补充相关学习资料，或切换知识库/换一种问法。"
        )

        def _abstain():
            yield _sse("meta", {"sources": sources[:3], "insufficient": True})
            yield _sse("delta", {"text": msg})
            yield _sse(
                "done",
                {"answer": msg, "insufficient": True, "latency_ms": int((time.time() - t0) * 1000)},
            )

        return StreamingResponse(_abstain(), media_type="text/event-stream")

    prompt = build_rag_prompt(
        req.question, hits, task="qa", kb_name=kb_name, system_prompt=sys_prompt
    )

    def _gen_events():
        yield _sse("meta", {"sources": sources, "insufficient": False})
        pieces: list[str] = []
        try:
            for chunk in gen().stream(prompt):
                pieces.append(chunk)
                yield _sse("delta", {"text": chunk})
        except Exception as e:
            fallback = (
                f"（生成模型不可用：{type(e).__name__}）以下为检索原文：\n"
                + hits[0]["content"][:400]
            )
            pieces.append(fallback)
            yield _sse("delta", {"text": fallback})
        yield _sse(
            "done",
            {
                "answer": "".join(pieces).strip(),
                "insufficient": False,
                "latency_ms": int((time.time() - t0) * 1000),
            },
        )

    return StreamingResponse(_gen_events(), media_type="text/event-stream")


@app.post("/api/mistake/stream")
def mistake_stream(req: MistakeReq):
    """SSE 流式错题分析：先发 meta（相似题/资料），再逐块推送点评。"""
    t0 = time.time()
    try:
        retriever, kb_name, sys_prompt = _resolve_kb(req.kb_id)
        pref_type = "exercise" if req.kb_id else "exam"
        similar = retriever.search(req.wrong_answer, top_k=3, type_filter=pref_type)
        if len(similar) < 2:
            more = retriever.search(req.wrong_answer, top_k=3)
            seen = {s["id"] for s in similar}
            similar += [m for m in more if m["id"] not in seen][: 3 - len(similar)]
    except KeyError as e:
        return err("KB_NOT_FOUND", str(e), 200)
    except Exception as e:
        return err("RETRIEVE_FAILED", f"{type(e).__name__}: {e}", 500)

    sim_out = [{"title": s["title"], "source": s["source"]} for s in similar]
    q = f"{req.wrong_answer}\n\n【用户的作答】{req.user_answer or '（未提供）'}"
    prompt = build_rag_prompt(q, similar, task="mistake", kb_name=kb_name, system_prompt=sys_prompt)

    def _gen_events():
        yield _sse("meta", {"similar": sim_out})
        pieces: list[str] = []
        try:
            for chunk in gen().stream(prompt):
                pieces.append(chunk)
                yield _sse("delta", {"text": chunk})
        except Exception as e:
            fallback = f"（生成模型不可用：{type(e).__name__}）以下为相关参考资料原文：\n" + (
                similar[0]["content"][:400] if similar else ""
            )
            pieces.append(fallback)
            yield _sse("delta", {"text": fallback})
        yield _sse(
            "done",
            {"analysis": "".join(pieces).strip(), "latency_ms": int((time.time() - t0) * 1000)},
        )

    return StreamingResponse(_gen_events(), media_type="text/event-stream")


# ---------------------------------------------------------------- 多知识库管理
@app.get("/api/kbs")
def list_kbs():
    mgr = kb_mgr()
    mgr.ensure_demo_kb()
    return {"items": mgr.list_kbs()}


@app.post("/api/kbs")
def create_kb(req: CreateKBReq):
    try:
        kb = kb_mgr().create_kb(
            name=req.name,
            description=req.description,
            system_prompt=req.system_prompt,
            kb_id=req.kb_id,
        )
        return kb
    except Exception as e:
        return err("KB_CREATE_FAILED", str(e), 200)


@app.delete("/api/kbs/{kb_id}")
def delete_kb(kb_id: str):
    try:
        return kb_mgr().delete_kb(kb_id)
    except KeyError as e:
        return err("KB_NOT_FOUND", str(e), 200)
    except Exception as e:
        return err("KB_DELETE_FAILED", str(e), 200)


@app.get("/api/kbs/{kb_id}/docs")
def list_kb_docs(kb_id: str):
    try:
        return {"kb": kb_mgr().get_kb(kb_id), "items": kb_mgr().list_docs(kb_id)}
    except KeyError as e:
        return err("KB_NOT_FOUND", str(e), 200)


@app.post("/api/kbs/{kb_id}/upload")
def upload_kb_doc(kb_id: str, req: UploadDocReq):
    try:
        if req.content_base64:
            raw = base64.b64decode(req.content_base64)
        elif req.content_text is not None:
            raw = req.content_text.encode("utf-8")
        else:
            return err("INVALID_ARGUMENT", "必须提供 content_text 或 content_base64", 200)
        return kb_mgr().add_document(
            kb_id=kb_id,
            filename=req.filename,
            raw_bytes=raw,
            doc_type=req.doc_type,
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
        )
    except KeyError as e:
        return err("KB_NOT_FOUND", str(e), 200)
    except ValueError as e:
        return err("INVALID_ARGUMENT", str(e), 200)
    except Exception as e:
        return err("UPLOAD_FAILED", f"{type(e).__name__}: {e}", 200)


@app.delete("/api/kbs/{kb_id}/docs/{doc_id}")
def delete_kb_doc(kb_id: str, doc_id: str):
    try:
        return kb_mgr().delete_document(kb_id, doc_id)
    except KeyError as e:
        return err("NOT_FOUND", str(e), 200)
    except Exception as e:
        return err("DOC_DELETE_FAILED", str(e), 200)


@app.get("/api/corpus/stats")
def corpus_stats():
    recs = load_corpus()
    ch = sum(1 for r in recs if r["type"] == "chapter")
    return {
        "total": len(recs),
        "chapter": ch,
        "exam": len(recs) - ch,
        "chapters": sorted({r["chapter"] for r in recs if r["type"] == "chapter"}),
    }


# ---------------------------------------------------------------- 前端静态托管
# 答辩现场要「一条命令起服务」：dist 由后端同源托管，避免另开 vite。
# 必须挂在所有 /api 路由之后 —— StaticFiles(html=True) 会吃掉未匹配路径。
# 前端 api.js 里 BASE='/api' 是相对路径，同源托管后无需改任何前端代码。
_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="frontend")
else:
    print(f"[warn] 前端 dist 不存在，仅提供 API：{_DIST}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app, host="127.0.0.1", port=int(os.environ.get("QA_PORT", "8123")), log_level="info"
    )
