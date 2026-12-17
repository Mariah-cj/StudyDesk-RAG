"""通用文档解析与智能切片引擎（Markdown / TXT / PDF / JSONL）。

将用户任意学科的笔记、教材、习题集或参考资料切分为统一的语料记录，
供 ChromaDB 向量索引与 jieba/BM25 词法索引共同消费。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf", ".jsonl"}
VALID_DOC_TYPES = {"note", "exercise", "doc"}

_MD_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


def text_quality(text: str) -> float:
    """估算文本可读性（0~1），过滤纯符号/严重 OCR 乱码块，同时不误伤英文与代码笔记。"""
    stripped = re.sub(r"\s+", "", text)
    if not stripped:
        return 0.0
    readable = sum(
        1
        for ch in stripped
        if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum() or ch in ".,;:!?()+-=*/_%"
    )
    return round(readable / len(stripped), 4)


def _split_window(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """按段落优先 + 滑动窗口切分长文本，尽量在句末标点处断开。"""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # 在尾部 25% 范围内寻找自然断句符
            window = cleaned[start + int(chunk_size * 0.75) : end]
            for sep in ("\n\n", "\n", "。", "！", "？", ".", ";", "；"):
                pos = window.rfind(sep)
                if pos != -1:
                    end = start + int(chunk_size * 0.75) + pos + len(sep)
                    break
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - min(chunk_overlap, chunk_size // 2))
    return chunks


def _parse_markdown(
    text: str, filename: str, chunk_size: int, chunk_overlap: int
) -> list[dict[str, Any]]:
    """按 Markdown 标题层级（# ~ ####）切分，保留章节面包屑作为 title。"""
    stem = Path(filename).stem
    lines = re.sub(r"\r\n?", "\n", text).split("\n")
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    sections: list[tuple[str, str, str]] = []  # (title, chapter, body)

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        crumb = " / ".join(t for _, t in stack) if stack else stem
        top_chapter = stack[0][1] if stack else stem
        sections.append((crumb, top_chapter, body))

    for line in lines:
        m = _MD_HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            heading = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buf.append(line)
    flush()

    out: list[dict[str, Any]] = []
    for title, chapter, body in sections:
        parts = _split_window(body, chunk_size, chunk_overlap)
        for idx, part in enumerate(parts, 1):
            t = f"{title} ({idx}/{len(parts)})" if len(parts) > 1 else title
            out.append({"title": t, "chapter": chapter, "content": part})
    return out


def _parse_txt(
    text: str, filename: str, chunk_size: int, chunk_overlap: int
) -> list[dict[str, Any]]:
    stem = Path(filename).stem
    parts = _split_window(text, chunk_size, chunk_overlap)
    return [
        {
            "title": f"{stem} #{idx}" if len(parts) > 1 else stem,
            "chapter": stem,
            "content": part,
        }
        for idx, part in enumerate(parts, 1)
    ]


def _parse_pdf(
    data: bytes, filename: str, chunk_size: int, chunk_overlap: int
) -> list[dict[str, Any]]:
    import fitz

    stem = Path(filename).stem
    out: list[dict[str, Any]] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            text = str(page.get_text("text") or "").strip()
            if not text:
                continue
            parts = _split_window(text, chunk_size, chunk_overlap)
            for part_idx, part in enumerate(parts, 1):
                suffix = f" ({part_idx}/{len(parts)})" if len(parts) > 1 else ""
                out.append(
                    {
                        "title": f"{stem} · P{page_idx + 1}{suffix}",
                        "chapter": f"P{page_idx + 1}",
                        "content": part,
                    }
                )
    return out


def _parse_jsonl(text: str, filename: str) -> list[dict[str, Any]]:
    stem = Path(filename).stem
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        content = str(obj.get("content") or "").strip()
        if not content:
            continue
        out.append(
            {
                "title": str(obj.get("title") or f"{stem} #{idx}"),
                "chapter": str(obj.get("chapter") or stem),
                "content": content,
                "source": str(obj.get("source") or filename),
                "type": str(obj.get("type") or ""),
            }
        )
    return out


def parse_document(
    filename: str,
    raw_bytes: bytes,
    doc_id: str,
    doc_type: str = "note",
    chunk_size: int = 250,
    chunk_overlap: int = 40,
) -> list[dict[str, Any]]:
    """把上传文件解析为规范化的切片记录列表。"""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"不支持的文件格式 {ext or '(无后缀)'}；仅支持 {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    dtype = doc_type if doc_type in VALID_DOC_TYPES else "note"
    csize = max(80, min(2000, int(chunk_size)))
    coverlap = max(0, min(csize // 2, int(chunk_overlap)))

    if ext == ".pdf":
        raw_items = _parse_pdf(raw_bytes, filename, csize, coverlap)
    else:
        text = raw_bytes.decode("utf-8", errors="replace")
        if ext in (".md", ".markdown"):
            raw_items = _parse_markdown(text, filename, csize, coverlap)
        elif ext == ".jsonl":
            raw_items = _parse_jsonl(text, filename)
        else:
            raw_items = _parse_txt(text, filename, csize, coverlap)

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items, 1):
        content = item["content"].strip()
        if len(content) < 5:
            continue
        item_type = item.get("type") or dtype
        records.append(
            {
                "id": f"{doc_id}_{idx:04d}",
                "doc_id": doc_id,
                "title": item["title"],
                "content": content,
                "source": item.get("source") or filename,
                "type": item_type,
                "chapter": item.get("chapter") or "",
                "quality": text_quality(content),
            }
        )
    return records
