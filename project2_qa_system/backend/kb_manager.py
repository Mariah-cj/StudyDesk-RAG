"""多知识库管理器（StudyDesk RAG 核心状态层）。

每个知识库独立存储于 data/kbs/<kb_id>/：
  - meta.json     : 知识库名称、简介、可选自定义 system_prompt、已导入文档清单
  - corpus.jsonl  : 该知识库全部切片（与 ChromaDB collection `kb_<kb_id>` 严格对齐）

隔离策略：
  - 每个知识库拥有独立 ChromaDB collection 与按需缓存的 Retriever/BM25；
  - 新增/删除文档时自动更新 ChromaDB 并失效对应 BM25 缓存。
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from backend.ingest import parse_document
from backend.retriever import Retriever, load_corpus

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
DEMO_KB_ID = "demo_rag_notes"

_DEMO_NOTES_MD = """# RAG 混合检索与工程实践速查

## 1. 为什么需要混合检索（Dense + BM25）
稠密向量检索（如 BGE、E5）擅长语义泛化，能够理解同义改写和上下文意图，但在精确专业术语、缩写、错误码和公式符号上容易漏召。
BM25 基于词频（TF）和逆文档频率（IDF）做精确词法匹配，对专有名词与精确关键词命中率极高。
将两路召回通过加权 RRF（Reciprocal Rank Fusion）融合，公式为 score = w_vec / (k + rank_vec) + w_bm25 / (k + rank_bm25)，既保留语义主干又补强术语召回。

## 2. 加权 RRF 与等权 RRF 的差异
在技术文档与长段笔记场景中，BM25 对纯语义型提问可能召回为空。若采用 1:1 等权 RRF，只在向量路命中的正确答案只拿单路分，容易被两路都勉强命中的噪音块反超。
实测表明采用 w_vec=1.0、w_bm25=0.35、k=60 的加权 RRF 可以稳定保留向量主干排序，同时让 BM25 对术语命中形成有效加权补强。

## 3. 拒答机制与单阈值局限
RAG 系统在资料未覆盖时必须显式拒答，避免幻觉和虚构引用。
单一余弦相似度阈值在词面重叠的对抗问题上存在正负例得分重叠问题（例如问题包含领域关键词但语义无关）。
生产级方案应在粗召后引入二阶段 Cross-Encoder Rerank 或轻量意图路由，结合生成后忠实度校验构建多层防线。

## 4. 本地私有化部署与显存优化
在 8 GB 消费级显存（如 RTX 4060）上部署 3B 级模型时，需严格控制峰值显存 <= 7.5 GB。
AWQ 4-bit 权重可通过纯 PyTorch 离线反量化为 fp16 走标准 cuBLAS，摆脱 triton/autoawq 在 Windows 下的编译依赖。
在 torch 2.5 + cuDNN 9 环境下，单 token 解码需显式关闭 cuDNN SDPA（enable_cudnn_sdp(False)）以避免注意力算子性能塌陷。

## 5. 流式输出（SSE）与首字延迟（TTFT）
本地模型生成完整回答通常需要 5–15 秒，同步等待会让用户感觉界面卡死。
采用 Server-Sent Events（SSE）流式返回，先发送检索来源元数据事件，再逐 token 推送生成增量，可将用户感知的首字延迟（TTFT）压缩至 300 ms 左右。
"""


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_kb_id(name: str, explicit_id: str | None = None) -> str:
    base = (explicit_id or name).strip().lower()
    slug = _SLUG_RE.sub("_", base).strip("_")
    if len(slug) < 2:
        slug = f"kb_{uuid.uuid4().hex[:8]}"
    return slug[:40]


class KBManager:
    def __init__(self, root_dir: Path | None = None):
        self.root_dir = root_dir or C.KBS_DIR
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._retrievers: dict[str, Retriever] = {}

    def _kb_dir(self, kb_id: str) -> Path:
        safe = _SLUG_RE.sub("", kb_id.lower())
        if not safe or safe != kb_id:
            raise ValueError(f"非法知识库 ID: {kb_id}")
        return self.root_dir / safe

    def _meta_path(self, kb_id: str) -> Path:
        return self._kb_dir(kb_id) / "meta.json"

    def _corpus_path(self, kb_id: str) -> Path:
        return self._kb_dir(kb_id) / "corpus.jsonl"

    def _collection_name(self, kb_id: str) -> str:
        return f"kb_{kb_id}"

    def _read_meta(self, kb_id: str) -> dict[str, Any]:
        p = self._meta_path(kb_id)
        if not p.exists():
            raise KeyError(f"知识库不存在: {kb_id}")
        return json.loads(p.read_text(encoding="utf-8"))

    def _write_meta(self, kb_id: str, meta: dict[str, Any]) -> None:
        meta["updated_at"] = _now_iso()
        self._meta_path(kb_id).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _write_corpus(self, kb_id: str, records: list[dict[str, Any]]) -> None:
        p = self._corpus_path(kb_id)
        with open(p, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------------- 生命周期 ----------------
    def ensure_demo_kb(self) -> dict[str, Any]:
        """若尚无任何自定义知识库，自动初始化内置的开源示例笔记库。"""
        if list(self.root_dir.glob("*/meta.json")):
            kbs = self.list_kbs()
            return kbs[0]
        meta = self.create_kb(
            name="RAG & LLM 工程速查笔记",
            description="内置开源示例知识库：涵盖混合检索、加权 RRF、本地量化与 SSE 流式实践。",
            kb_id=DEMO_KB_ID,
        )
        self.add_document(
            kb_id=meta["id"],
            filename="rag_engineering_notes.md",
            raw_bytes=_DEMO_NOTES_MD.encode("utf-8"),
            doc_type="note",
            chunk_size=260,
            chunk_overlap=40,
        )
        return self.get_kb(meta["id"])

    def list_kbs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for meta_file in sorted(self.root_dir.glob("*/meta.json")):
            try:
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                out.append(self._summary(m))
            except Exception:
                continue
        return out

    def _summary(self, meta: dict[str, Any]) -> dict[str, Any]:
        docs = meta.get("docs") or []
        return {
            "id": meta["id"],
            "name": meta["name"],
            "description": meta.get("description", ""),
            "system_prompt": meta.get("system_prompt", ""),
            "doc_count": len(docs),
            "chunk_count": sum(int(d.get("chunk_count", 0)) for d in docs),
            "created_at": meta.get("created_at", ""),
            "updated_at": meta.get("updated_at", ""),
        }

    def get_kb(self, kb_id: str) -> dict[str, Any]:
        meta = self._read_meta(kb_id)
        info = self._summary(meta)
        info["docs"] = meta.get("docs") or []
        return info

    def create_kb(
        self,
        name: str,
        description: str = "",
        system_prompt: str = "",
        kb_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("知识库名称不能为空")
        kid = _make_kb_id(clean_name, kb_id)
        kb_dir = self.root_dir / kid
        if kb_dir.exists():
            kid = f"{kid}_{uuid.uuid4().hex[:4]}"
            kb_dir = self.root_dir / kid
        kb_dir.mkdir(parents=True, exist_ok=True)
        now = _now_iso()
        meta: dict[str, Any] = {
            "id": kid,
            "name": clean_name,
            "description": description.strip(),
            "system_prompt": system_prompt.strip(),
            "created_at": now,
            "updated_at": now,
            "docs": [],
        }
        self._write_meta(kid, meta)
        self._write_corpus(kid, [])
        return self._summary(meta)

    def delete_kb(self, kb_id: str) -> dict[str, Any]:
        kb_dir = self._kb_dir(kb_id)
        if not kb_dir.exists():
            raise KeyError(f"知识库不存在: {kb_id}")
        # 删除 Chroma collection
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(C.CHROMA_DIR))
            client.delete_collection(self._collection_name(kb_id))
        except Exception:
            pass
        self._retrievers.pop(kb_id, None)
        shutil.rmtree(kb_dir, ignore_errors=True)
        return {"deleted": kb_id}

    # ---------------- 检索器获取 ----------------
    def get_retriever(self, kb_id: str) -> Retriever:
        self._read_meta(kb_id)  # 确保存在
        if kb_id not in self._retrievers:
            self._retrievers[kb_id] = Retriever(
                collection=self._collection_name(kb_id),
                corpus_path=self._corpus_path(kb_id),
            )
        return self._retrievers[kb_id]

    # ---------------- 文档管理 ----------------
    def list_docs(self, kb_id: str) -> list[dict[str, Any]]:
        meta = self._read_meta(kb_id)
        return list(meta.get("docs") or [])

    def add_document(
        self,
        kb_id: str,
        filename: str,
        raw_bytes: bytes,
        doc_type: str = "note",
        chunk_size: int = 250,
        chunk_overlap: int = 40,
    ) -> dict[str, Any]:
        meta = self._read_meta(kb_id)
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        new_recs = parse_document(
            filename=filename,
            raw_bytes=raw_bytes,
            doc_id=doc_id,
            doc_type=doc_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not new_recs:
            raise ValueError(f"文档 {filename} 未提取到有效文本内容")

        corpus_path = self._corpus_path(kb_id)
        existing = load_corpus(corpus_path) if corpus_path.exists() else []
        existing.extend(new_recs)
        self._write_corpus(kb_id, existing)

        rt = self.get_retriever(kb_id)
        rt.add_records(new_recs)

        doc_entry = {
            "doc_id": doc_id,
            "filename": filename,
            "doc_type": doc_type,
            "chunk_count": len(new_recs),
            "uploaded_at": _now_iso(),
        }
        meta.setdefault("docs", []).append(doc_entry)
        self._write_meta(kb_id, meta)
        return {**doc_entry, "kb_id": kb_id, "total_chunks": len(existing)}

    def delete_document(self, kb_id: str, doc_id: str) -> dict[str, Any]:
        meta = self._read_meta(kb_id)
        docs = meta.get("docs") or []
        kept_docs = [d for d in docs if d.get("doc_id") != doc_id]
        if len(kept_docs) == len(docs):
            raise KeyError(f"文档不存在: {doc_id}")

        corpus_path = self._corpus_path(kb_id)
        existing = load_corpus(corpus_path) if corpus_path.exists() else []
        kept_recs = [r for r in existing if r.get("doc_id") != doc_id]
        self._write_corpus(kb_id, kept_recs)

        rt = self.get_retriever(kb_id)
        if kept_recs:
            rt.index(kept_recs, reset=True)
        else:
            try:
                import chromadb

                client = chromadb.PersistentClient(path=str(C.CHROMA_DIR))
                client.delete_collection(self._collection_name(kb_id))
            except Exception:
                pass
            rt._col = None
        rt.invalidate_bm25()

        meta["docs"] = kept_docs
        self._write_meta(kb_id, meta)
        return {"deleted_doc_id": doc_id, "kb_id": kb_id, "remaining_chunks": len(kept_recs)}
