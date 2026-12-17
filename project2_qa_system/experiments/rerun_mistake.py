"""rerun_mistake.py: 补跑 mistake case2/3 并合并进 exp4 CSV"""
import json, time, urllib.request, pathlib
BASE = "http://127.0.0.1:8123"
OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "exp4_function_stats.csv"

def post(path, payload, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
        return resp.status, body, round(time.time() - t0, 1)

CASES = [
    ("mistake", "case2", {"wrong_answer": "冲激函数积分为 0", "user_answer": "积分结果为 0"}),
    ("mistake", "case3", {"wrong_answer": "周期信号一定是功率信号", "user_answer": "一定是功率信号"}),
]
lines = []
for func, case, payload in CASES:
    try:
        status, body, lat = post("/api/" + func, payload)
        srcs = body.get("similar") or []
        top1 = srcs[0].get("score", "") if srcs else ""
        lines.append(f"{func},{case},{status},{lat},,{len(srcs)},{top1}")
        print(f"{func} {case}: {status} {lat}s")
    except Exception as e:
        lines.append(f"{func},{case},ERROR,,{type(e).__name__},,")
        print(f"{func} {case}: ERROR {e}")

csv = OUT.read_text(encoding="utf-8").rstrip("\r\n").split("\r\n")
csv = [l for l in csv if not (l.startswith("mistake,case2") or l.startswith("mistake,case3"))]
csv.extend(lines)
OUT.write_text("\r\n".join(csv) + "\r\n", encoding="utf-8")
print("MERGED ->", OUT)
