"""拒答阈值扫描：给出完整 TPR/FPR 曲线，用数据选阈值（而不是拍脑袋）。

已有 results/threshold_calibration.json 的 12 正例 + 9 负例分数，
这里做细粒度扫描并输出曲线，供报告 §4.2 画图。
"""
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

d = json.loads((C.RESULTS / "threshold_calibration.json").read_text(encoding="utf-8"))
pos, neg = d["pos_scores"], d["neg_scores"]

print(f"正例 n={len(pos)}  负例 n={len(neg)}")
print(f"正例: min={min(pos):.4f} p25={sorted(pos)[len(pos)//4]:.4f} med={sorted(pos)[len(pos)//2]:.4f} max={max(pos):.4f}")
print(f"负例: min={min(neg):.4f} med={sorted(neg)[len(neg)//2]:.4f} max={max(neg):.4f}")
print()
print(f"{'阈值':>6} {'TPR':>7} {'FPR':>7} {'J':>7} {'Acc':>7}  备注")
rows=[]
best=None
for i in range(25, 70):
    t = i/100
    tp = sum(1 for s in pos if s>=t); fp = sum(1 for s in neg if s>=t)
    tpr = tp/len(pos); fpr = fp/len(neg)
    j = tpr-fpr
    acc = (tp + (len(neg)-fp)) / (len(pos)+len(neg))
    rows.append({"threshold": t, "tpr": round(tpr,4), "fpr": round(fpr,4),
                 "youden_j": round(j,4), "accuracy": round(acc,4)})
    if best is None or j > best["youden_j"]:
        best = {"threshold": t, "tpr": round(tpr,4), "fpr": round(fpr,4),
                "youden_j": round(j,4), "accuracy": round(acc,4)}
    if i % 2 == 0 or (tpr==1.0 and fpr<=0.15):
        mark = ""
        if abs(j-best["youden_j"])<1e-9: mark=" <<< 最优 J"
        if tpr==1.0 and fpr<=0.15: mark += " [TPR=100%]"
        print(f"{t:>6.2f} {tpr:>7.3f} {fpr:>7.3f} {j:>7.3f} {acc:>7.3f}  {mark}")

# 选 TPR=100% 前提下的最高阈值（最保守的不漏答）
first_perfect = None
for r in rows:
    if r["tpr"] >= 1.0:
        if first_perfect is None: first_perfect = r
print()
print(f"最优 Youden J: t={best['threshold']:.2f}  TPR={best['tpr']:.3f} FPR={best['fpr']:.3f} J={best['youden_j']:.3f}")
if first_perfect:
    print(f"TPR=100% 的首个阈值: t={first_perfect['threshold']:.2f}  FPR={first_perfect['fpr']:.3f} Acc={first_perfect['accuracy']:.3f}")

out = C.RESULTS / "threshold_sweep.json"
out.write_text(json.dumps({"curve": rows, "best_youden": best,
                           "first_perfect_tpr": first_perfect}, ensure_ascii=False, indent=1),
               encoding="utf-8")
print("saved", out)
