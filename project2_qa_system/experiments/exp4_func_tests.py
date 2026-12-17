"""实验④：三功能测试用例与成功率统计（丙线 W5 硬指标）。

对三个端点各设计一组用例，分「正常 / 边界 / 异常」三类，
自动判定通过与否，落盘 results/exp4_func_tests.csv 与成功率汇总。

判定口径（可复现，不靠主观）：
  /api/qa      正常题：insufficient=False 且 sources 非空
               越界题：insufficient=True（拒答）
               空输入：HTTP 4xx 且返回 {error:{code,message}}
  /api/search  正常：items 非空且按 score 降序
               空结果：items == []
               top_k 越界：4xx
  /api/mistake 正常：analysis 非空且 similar >= 1
               缺字段：4xx
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import urllib.request
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

BASE = "http://127.0.0.1:8123"


def call(path: str, payload: dict | None = None, timeout: int = 120):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json; charset=utf-8"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8"))
            return r.status, body, (time.time() - t0) * 1000, None
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="ignore")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw[:200]}
        return e.code, body, (time.time() - t0) * 1000, None
    except Exception as e:
        return -1, None, (time.time() - t0) * 1000, f"{type(e).__name__}: {e}"


# 用例：(功能, 类别, 描述, 端点, 载荷, 判定函数名)
def chk_qa_ok(st, body, _):
    return st == 200 and body.get("insufficient") is False and len(body.get("sources") or []) > 0


def chk_qa_refuse(st, body, _):
    return st == 200 and body.get("insufficient") is True


def chk_qa_either(st, body, _):
    """语料不足的知识点：答或拒都可接受，但必须在 200 且结构完整。

    用于「采样定理」——124 条语料中该词出现 0 次（见 docs/语料缺口记录.md），
    系统正确拒答属于合理行为。此处断言的是「不崩、结构完整、不编造来源」，
    而不再硬性要求 insufficient=False（那是错误地要求系统为缺失资料编答案）。
    """
    if st != 200:
        return False
    if body.get("insufficient") is True:
        # 拒答时必须给出明确的缺口说明，且 sources 可为空
        return len(body.get("answer") or "") > 5
    return len(body.get("sources") or []) > 0


def chk_err(st, body, _):
    """非法参数：契约 v1.0 §0 FROZEN —— HTTP 200 + {"error":{"code","message"}}。

    早期版本按 FastAPI 默认 422 判（400<=st<500），与契约不符：
    main.py 已注册 RequestValidationError 处理器把 422 改写成 200+error。
    这里必须按契约判，否则合规实现反而被判 FAIL。
    """
    if st != 200 or not isinstance(body, dict):
        return False
    err = body.get("error") or {}
    return err.get("code") == "INVALID_ARGUMENT" and bool(err.get("message"))


def chk_search_ok(st, body, _):
    it = body.get("items")
    if st != 200 or not it:
        return False
    return all(it[i]["score"] >= it[i + 1]["score"] for i in range(len(it) - 1))


def chk_search_empty(st, body, _):
    return st == 200 and body.get("items") == []


def chk_mistake_ok(st, body, _):
    return (st == 200 and len(body.get("analysis") or "") > 10
            and len(body.get("similar") or []) >= 1)


CASES = [
    ("qa", "正常", "傅里叶变换时移性质", "/api/qa", {"question": "傅里叶变换的时移性质是什么"}, chk_qa_ok),
    ("qa", "正常", "卷积定理", "/api/qa", {"question": "卷积定理怎么描述"}, chk_qa_ok),
    # 采样定理：语料缺口，断言「答或拒都可，但不能崩、不能编来源」
    ("qa", "边界-语料缺口", "采样定理（语料中无此知识点）", "/api/qa",
     {"question": "采样定理的适用条件是什么"}, chk_qa_either),
    ("qa", "正常", "线性时不变", "/api/qa", {"question": "什么是线性时不变系统"}, chk_qa_ok),
    ("qa", "正常", "滤波器类型", "/api/qa", {"question": "滤波器有哪些类型"}, chk_qa_ok),
    ("qa", "边界-越界", "与课程无关（订机票）", "/api/qa", {"question": "帮我订一张去上海的机票"}, chk_qa_refuse),
    ("qa", "边界-越界", "与课程无关（写诗）", "/api/qa", {"question": "请帮我写一首关于春天的诗"}, chk_qa_refuse),
    ("qa", "边界-越界", "与课程无关（股票）", "/api/qa", {"question": "股票明天会涨吗"}, chk_qa_refuse),
    ("qa", "异常-空输入", "空字符串", "/api/qa", {"question": ""}, chk_err),

    ("search", "正常", "检索傅里叶", "/api/search", {"query": "傅里叶变换", "top_k": 5}, chk_search_ok),
    ("search", "正常", "检索卷积", "/api/search", {"query": "卷积", "top_k": 3}, chk_search_ok),
    ("search", "正常", "检索滤波器", "/api/search", {"query": "滤波器设计", "top_k": 5}, chk_search_ok),
    ("search", "边界-空结果", "无关查询+min_score过滤", "/api/search",
     {"query": "量子色动力学胶子禁闭", "top_k": 5, "min_score": 0.42}, chk_search_empty),
    ("search", "异常-top_k越界", "top_k=999", "/api/search", {"query": "傅里叶", "top_k": 999}, chk_err),
    ("search", "异常-空query", "空字符串", "/api/search", {"query": ""}, chk_err),

    ("mistake", "正常", "傅里叶变换答错", "/api/mistake",
     {"wrong_answer": "求x(t)=u(t)-u(t-2)的傅里叶变换，我写成1-e^{-2jw}", "user_answer": "1-e^{-2jw}"}, chk_mistake_ok),
    ("mistake", "正常", "时不变判断错", "/api/mistake",
     {"wrong_answer": "判断y(t)=x(2t)是否为时不变系统", "user_answer": "是时不变"}, chk_mistake_ok),
    ("mistake", "正常", "采样率算错", "/api/mistake",
     {"wrong_answer": "奈奎斯特率算成了1000Hz", "user_answer": "1000Hz"}, chk_mistake_ok),
    ("mistake", "边界-空user_answer", "只给错题不给答案", "/api/mistake",
     {"wrong_answer": "傅里叶变换时移性质用错了", "user_answer": ""}, chk_mistake_ok),
    ("mistake", "异常-空wrong_answer", "空输入", "/api/mistake",
     {"wrong_answer": "", "user_answer": "x"}, chk_err),
]


def main():
    # 先确认后端在线
    st, body, _, e = call("/api/health", None, timeout=10)
    if st != 200:
        print(f"[FATAL] 后端不可用：{st} {e}")
        sys.exit(1)
    print(f"[OK] 后端在线: {body}")

    rows = []
    for func, cat, desc, path, payload, fn in CASES:
        st, body, ms, err = call(path, payload)
        ok = False if err else fn(st, body, ms)
        rows.append({
            "function": func,
            "category": cat,
            "case": desc,
            "endpoint": path,
            "http_status": st,
            "passed": bool(ok),
            "latency_ms": round(ms, 1),
            "detail": "" if ok else json.dumps(body, ensure_ascii=False)[:200],
        })
        print(f"  [{'PASS' if ok else 'FAIL'}] {func:8} {cat:16} {desc:20} {ms:7.0f}ms")

    out = C.RESULTS / "exp4_func_tests.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 汇总（按功能 / 按类别）
    summary = {"total": len(rows), "passed": sum(r["passed"] for r in rows)}
    summary["success_rate"] = round(summary["passed"] / summary["total"], 4)
    by_func, by_cat = {}, {}
    for r in rows:
        for key, d in (("function", by_func), ("category", by_cat)):
            k = r[key]
            d.setdefault(k, [0, 0])
            d[k][1] += 1
            d[k][0] += int(r["passed"])
    summary["by_function"] = {k: {"passed": v[0], "total": v[1],
                                  "rate": round(v[0] / v[1], 4)} for k, v in by_func.items()}
    summary["by_category"] = {k: {"passed": v[0], "total": v[1],
                                  "rate": round(v[0] / v[1], 4)} for k, v in by_cat.items()}

    (C.RESULTS / "exp4_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[OK] {out}")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
