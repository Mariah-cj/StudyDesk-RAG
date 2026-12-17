"""实验③：本地模型 vs 云端 API —— 生成后端对照。

口径（2026-12-14 重做版）：
  · 控制变量：同一批 5 个问题、同一份检索结果（top_k=DEFAULT_TOP_K）、同一个 RAG prompt。
  · 唯一变量：生成后端。5 档 = 本地 3B(A) / 本地 1.5B(B) / GLM-4-Flash-250414 / GLM-4.7-Flash / GLM-Z1-Flash。
  · 三档 API 全部为 bigmodel 免费档（用户 2026-12-14 明确：只准用免费模型）。

为什么不像旧版那样只记 total_latency_ms：
  本地与云端的关键差异在 prefill（首 token 延迟）与 decode（每 token 时间）的配比，
  只看总时长会把「模型慢」和「prompt 长」混成一团。故本地用 TextIteratorStreamer、
  云端用 SSE 流式，两边都取 ttft_ms。

为什么本地要 reset_peak_memory_stats：显存峰值只在「本档」内比较，跨档必须各自清零，
  否则后跑的档会继承前一档的峰值（旧版就踩了这个坑）。

产物：results/exp3_local_vs_api_{tier}.csv + results/exp3_summary.json
      （tier 由 QA_TIER 决定；两档都要跑，API 部分共用一份 key）
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from backend.prompt_utils import build_rag_prompt
from backend.retriever import Retriever

# 题集与实验②共用同一份，保证「同一批问题」这个前提是真的，而不是两份清单悄悄漂移。
# 好处：exp3 的每个后端都产出一份 RAG 答案，可与 exp2 的 rag_answer 列逐题对齐，
# 人工标注也能一次性覆盖两者（用户 2026-12-14：人工标注单独成一次任务）。
from experiments.exp2_rag_vs_bare import QUESTIONS  # noqa: E402  (需先设置 sys.path)

N_QUESTIONS = len(QUESTIONS)

FIELDS = [
    "tier", "backend", "model", "short", "question", "retrieval_top1",
    "ttft_ms", "total_ms", "completion_tokens", "tokens_per_s", "peak_vram_mb",
    "prompt_tokens", "answer_len", "status", "answer",
]


def _row(**kw) -> dict:
    row = {k: "" for k in FIELDS}
    row.update(kw)
    return row


def _nums(rows: list[dict], key: str) -> list[float]:
    """取出一列可转 float 的值。旧 schema 的空串/缺列直接跳过，不让汇总阶段炸掉。"""
    out: list[float] = []
    for r in rows:
        raw = str(r.get(key, "") or "").strip()
        if not raw:
            continue
        try:
            out.append(float(raw))
        except ValueError:
            continue
    return out


def _decode_tps(ttft_ms: float, total_ms: float, ntok: int) -> float:
    """decode 阶段吞吐：只算首 token 之后的 token 数 / 时间，排除 prefill。"""
    dt = max((total_ms - ttft_ms) / 1000.0, 1e-6)
    return round(max(ntok - 1, 0) / dt, 2)


def run_local(tier: str, retriever: Retriever, rows: list[dict]) -> None:
    """跑本地一档：冷加载一次，逐题生成。"""
    import torch
    from backend.llm import LocalGenerator

    model_path = str(C.GENERATOR_MODEL)
    print(f"=== 本地档 {tier} : {model_path} ===", flush=True)
    try:
        gen = LocalGenerator(model_path)
    except Exception as e:
        traceback.print_exc()
        for q in QUESTIONS:
            rows.append(_row(tier=tier, backend="local", model=model_path, short=tier,
                             question=q, status=f"load_error:{type(e).__name__}"))
        return

    for q in QUESTIONS:
        hits = retriever.search(q, top_k=C.DEFAULT_TOP_K)
        prompt = build_rag_prompt(q, hits, task="qa")
        top1 = round(hits[0]["score"], 4) if hits else 0.0
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            m = gen.generate_with_metrics(prompt, C.MAX_NEW_TOKENS)
            vram = (torch.cuda.max_memory_allocated() / 1024 / 1024) if torch.cuda.is_available() else 0.0
            rows.append(_row(
                tier=tier, backend="local", model=model_path, short=tier, question=q,
                retrieval_top1=top1, ttft_ms=m["ttft_ms"], total_ms=m["total_ms"],
                completion_tokens=m["completion_tokens"],
                tokens_per_s=_decode_tps(m["ttft_ms"], m["total_ms"], m["completion_tokens"]),
                peak_vram_mb=round(vram, 1), prompt_tokens=m.get("prompt_tokens", 0),
                answer_len=len(m["text"]), status="ok",
                answer=m["text"].replace("\n", " ")[:600],
            ))
            print(f"  [local {tier}] ttft={m['ttft_ms']:.0f} total={m['total_ms']:.0f} "
                  f"tok={m['completion_tokens']} vram={vram:.0f}MB | {q}", flush=True)
        except Exception as e:
            traceback.print_exc()
            rows.append(_row(tier=tier, backend="local", model=model_path, short=tier,
                             question=q, retrieval_top1=top1,
                             status=f"error:{type(e).__name__}:{str(e)[:80]}"))
    # 释放显存，避免影响下一档的峰值统计
    del gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_api(short_name: str, retriever: Retriever, rows: list[dict]) -> None:
    """跑云端一档（免费档）。无 key 时如实记 no_api_key，不编造。"""
    from backend.api_llm import MAX_TOKENS_BY_KIND, MODEL_KIND, ApiError, make_api_generator

    key = os.environ.get("QA_API_KEY", "").strip()
    print(f"=== API 档 {short_name} ===", flush=True)
    if not key:
        for q in QUESTIONS:
            rows.append(_row(tier="api", backend="api", model="not_configured", short=short_name,
                             question=q, status="no_api_key"))
        print("  未配置 QA_API_KEY，标记 no_api_key（不编造数据）", flush=True)
        return

    try:
        gen = make_api_generator(short_name)
    except Exception as e:
        for q in QUESTIONS:
            rows.append(_row(tier="api", backend="api", model="?", short=short_name,
                             question=q, status=f"init_error:{type(e).__name__}"))
        return

    kind = MODEL_KIND.get(short_name, "chat")
    mt = MAX_TOKENS_BY_KIND.get(kind, 256)
    for q in QUESTIONS:
        hits = retriever.search(q, top_k=C.DEFAULT_TOP_K)
        prompt = build_rag_prompt(q, hits, task="qa")
        top1 = round(hits[0]["score"], 4) if hits else 0.0
        try:
            m = gen.generate_with_metrics(prompt, mt)
            rows.append(_row(
                tier="api", backend="api", model=gen.model_id, short=short_name, question=q,
                retrieval_top1=top1, ttft_ms=m["ttft_ms"], total_ms=m["total_ms"],
                completion_tokens=m["completion_tokens"],
                tokens_per_s=_decode_tps(m["ttft_ms"], m["total_ms"], m["completion_tokens"]),
                peak_vram_mb=0.0, prompt_tokens=0,
                answer_len=len(m["text"]), status="ok",
                answer=m["text"].replace("\n", " ")[:600],
            ))
            print(f"  [api {short_name}] ttft={m['ttft_ms']:.0f} total={m['total_ms']:.0f} "
                  f"tok={m['completion_tokens']} anslen={len(m['text'])} | {q}", flush=True)
            if not m["text"]:
                print(f"    ⚠ {short_name} 返回空答案（推理模型 token 被思维链吃光？）", flush=True)
        except ApiError as e:
            print(f"  [api {short_name}] ApiError {e}", flush=True)
            rows.append(_row(tier="api", backend="api", model=gen.model_id, short=short_name,
                             question=q, retrieval_top1=top1, status=f"api_error:{e.code}"))
        except Exception as e:
            traceback.print_exc()
            rows.append(_row(tier="api", backend="api", model=gen.model_id, short=short_name,
                             question=q, retrieval_top1=top1, status=f"error:{type(e).__name__}"))
        time.sleep(1.0)   # 免费档限流保守一点


def main() -> None:
    tier = os.environ.get("QA_TIER", "A").upper()
    retriever = Retriever()
    rows: list[dict] = []

    # QA_SKIP_LOCAL=1 只跑云端档：免费档限流严重，需要单独重试若干次；
    # 本地档跑一次要几分钟，不该被云端重跑拖累。
    if os.environ.get("QA_SKIP_LOCAL", "") != "1":
        run_local(tier, retriever, rows)

    api_tiers = os.environ.get("QA_API_TIERS", "GLM4F,GLMZ1F,GLM47F").split(",")
    for s in [x.strip().upper() for x in api_tiers if x.strip()]:
        run_api(s, retriever, rows)

    out = C.RESULTS / f"exp3_local_vs_api_{tier}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    # 增量合并而不是覆盖：免费档限流随时中断，重跑一档不该把已经跑好的其它档冲掉。
    # 同一 (tier, short) 组再次出现时以本次结果为准（重跑=刷新）。
    fresh_groups = {(r["tier"], r["short"]) for r in rows}
    kept: list[dict] = []
    if out.exists():
        try:
            with out.open("r", newline="", encoding="utf-8-sig") as fh:
                for old_row in csv.DictReader(fh):
                    if (old_row.get("tier", ""), old_row.get("short", "")) in fresh_groups:
                        continue
                    # 旧版 exp3 CSV 的表头是 total_latency_ms/peak_vram_mb/... 没有 ttft_ms，
                    # 直接混进新表会留下空串并在汇总阶段炸掉 float('')。只保留新schema的行。
                    if not str(old_row.get("ttft_ms") or "").strip():
                        continue
                    kept.append({k: old_row.get(k, "") for k in FIELDS})
        except Exception:
            kept = []
    merged = kept + rows
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(merged)

    # 汇总：按 short 分组取均值，只统计 status=ok 的样本
    groups: dict[str, list[dict]] = {}
    for r in merged:
        if r["status"] == "ok":
            groups.setdefault(r["short"], []).append(r)
    summary = {"tier": tier, "n_questions": N_QUESTIONS, "groups": {}}
    for short, rs in groups.items():
        ttfts, totals = _nums(rs, "ttft_ms"), _nums(rs, "total_ms")
        if not ttfts or not totals:
            continue
        tps, lens, vrams = _nums(rs, "tokens_per_s"), _nums(rs, "answer_len"), _nums(rs, "peak_vram_mb")
        summary["groups"][short] = {
            "n_ok": len(rs),
            "model": rs[0]["model"],
            "mean_ttft_ms": round(sum(ttfts) / len(ttfts), 1),
            "mean_total_ms": round(sum(totals) / len(totals), 1),
            "mean_tokens_per_s": round(sum(tps) / max(len(tps), 1), 2),
            "mean_answer_len": round(sum(lens) / max(len(lens), 1), 1),
            "peak_vram_mb": max(vrams or [0.0]),
        }
    sp = C.RESULTS / "exp3_summary.json"
    old = {}
    if sp.exists():
        try:
            old = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            old = {}
    doc = old if isinstance(old, dict) and "by_tier" in old else {"by_tier": {}}
    doc["by_tier"][tier] = summary
    sp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n[OK] {out}")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()