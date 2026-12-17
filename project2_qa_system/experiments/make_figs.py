"""实验图表生成：读 results/*.csv，出 PNG 到 figs/。

设计约定（对齐 word-format-cookbook）：
  - 单栏图宽 15 cm 以内，dpi=200
  - 中文字体用 SimHei/Microsoft YaHei
  - 每张图独立文件，报告按图题引用
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

# 中文字体
for name in ["Microsoft YaHei", "SimHei", "DengXian", "SimSun"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [name]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

FIGS = C.FIGDIR


def read_csv(name: str) -> list[dict]:
    p = C.RESULTS / name
    if not p.exists():
        print(f"  [SKIP] {name} 不存在")
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fig_exp1():
    rows = read_csv("exp1_chunk_topk.csv")
    if not rows:
        return
    sizes = sorted({int(r["chunk_size"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for metric, ax, title in [(("hit_rate",), axes[0], "命中率 hit@k"),
                              (("mrr",), axes[1], "MRR")]:
        for cs in sizes:
            sub = [r for r in rows if int(r["chunk_size"]) == cs]
            sub.sort(key=lambda r: int(r["top_k"]))
            xs = [int(r["top_k"]) for r in sub]
            ys = [float(r[metric[0]]) for r in sub]
            ax.plot(xs, ys, marker="o", label=f"chunk={cs}")
        ax.set_xlabel("top_k")
        ax.set_ylabel(metric[0])
        ax.set_title(title)
        ax.grid(alpha=.3)
        ax.legend()
    fig.suptitle("实验① chunk_size × top_k 对检索效果的影响", y=1.02)
    out = FIGS / "fig_exp1_chunk_topk.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


TIER_LABEL = {"A": "档A Qwen2.5-3B", "B": "档B Qwen2.5-1.5B"}


def fig_exp2():
    """实验②：RAG vs 裸 LLM，两档各出一张逐题图 + 一张汇总对比图。"""
    summary = {}
    for tier in ("A", "B"):
        rows = read_csv(f"exp2_rag_vs_bare_{tier}.csv")
        if not rows:
            continue
        rag = [float(r["rag_grounding"]) for r in rows]
        bare = [float(r["bare_grounding"]) for r in rows]
        summary[tier] = (sum(rag) / len(rag), sum(bare) / len(bare),
                         sum(int(r["rag_answer_len"]) for r in rows) / len(rows),
                         sum(int(r["bare_answer_len"]) for r in rows) / len(rows))

        fig, ax = plt.subplots(figsize=(11, 4))
        xs = list(range(len(rows)))
        w = 0.38
        ax.bar([x - w/2 for x in xs], rag, w, label="RAG（有检索上下文）", color="#3056d3")
        ax.bar([x + w/2 for x in xs], bare, w, label="裸 LLM（无上下文）", color="#f59e0b")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Q{i+1}" for i in xs])
        ax.set_ylabel("grounding（可归因比例）")
        ax.set_title(f"实验② RAG vs 裸 LLM 逐题可归因性（{TIER_LABEL[tier]}）")
        ax.legend()
        ax.grid(axis="y", alpha=.3)
        out = FIGS / f"fig_exp2_rag_vs_bare_{tier}.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"  [OK] {out.name}")

    if len(summary) < 2:
        return
    # 汇总对比：左=grounding 均值，右=答案长度均值
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    tiers = ["A", "B"]
    w = 0.34
    x = range(len(tiers))
    for ax, idx, ylab, title in [
        (axes[0], (0, 1), "grounding 均值", "可归因性：RAG 增益随模型规模放大"),
        (axes[1], (2, 3), "平均答案长度（字）", "答案长度：RAG 约束使回答更简洁"),
    ]:
        rag_v = [summary[t][idx[0]] for t in tiers]
        bare_v = [summary[t][idx[1]] for t in tiers]
        ax.bar([i - w/2 for i in x], rag_v, w, label="RAG", color="#3056d3")
        ax.bar([i + w/2 for i in x], bare_v, w, label="裸 LLM", color="#f59e0b")
        ax.set_xticks(list(x))
        ax.set_xticklabels([TIER_LABEL[t] for t in tiers], fontsize=9)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=8)
        for i, (r_, b_) in enumerate(zip(rag_v, bare_v)):
            ax.text(i - w/2, r_, f"{r_:.3f}" if idx == (0, 1) else f"{r_:.0f}",
                    ha="center", va="bottom", fontsize=8)
            ax.text(i + w/2, b_, f"{b_:.3f}" if idx == (0, 1) else f"{b_:.0f}",
                    ha="center", va="bottom", fontsize=8)
        if idx == (0, 1):
            ax.set_ylim(0, max(max(rag_v), max(bare_v)) * 1.28)
            for i, t in enumerate(tiers):
                gain = (rag_v[i] / bare_v[i] - 1) * 100
                ax.text(i, max(rag_v[i], bare_v[i]) * 1.14, f"RAG {gain:+.1f}%",
                        ha="center", fontsize=10, color="#059669", fontweight="bold")
    fig.suptitle("实验② RAG vs 裸 LLM：模型规模决定 RAG 收益", y=1.03)
    fig.tight_layout()
    out = FIGS / "fig_exp2_summary.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


EXP3_LABEL = {
    "A": "3B(本地)",
    "B": "1.5B(本地)",
    "GLM4F": "GLM-4-Flash",
    "GLMZ1F": "GLM-Z1-Flash",
}
EXP3_COLOR = {
    "A": "#3056d3",
    "B": "#059669",
    "GLM4F": "#d97706",
    "GLMZ1F": "#dc2626",
}


def fig_exp3():
    """实验③：五档（2 本地 + 2 云端可用 + 1 不可得）的延迟、显存、拒答对比。

    数据源 exp3_local_vs_api_A.csv（tier 列区分 local/api）与 _B.csv。
    GLM-4.7-Flash 无可用数据，不出柱不补零，只在标题注明。
    """
    rows = [r for r in read_csv("exp3_local_vs_api_A.csv") if r["status"] == "ok"]
    rows += [r for r in read_csv("exp3_local_vs_api_B.csv") if r["status"] == "ok"]
    if not rows:
        return
    data: dict[str, dict] = {}
    for r in rows:
        d = data.setdefault(r["short"], {"lat": [], "ttft": [], "vram": 0.0, "refuse": 0, "n": 0})
        d["lat"].append(float(r["total_ms"]))
        d["ttft"].append(float(r["ttft_ms"]))
        d["vram"] = max(d["vram"], float(r["peak_vram_mb"] or 0))
        d["n"] += 1
        if float(r["answer_len"] or 0) <= 8:
            d["refuse"] += 1
    tiers = [t for t in ("A", "B", "GLM4F", "GLMZ1F") if t in data]
    labels = [EXP3_LABEL.get(t, t) for t in tiers]
    colors = [EXP3_COLOR.get(t, "#6b7280") for t in tiers]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    # 左：端到端延迟（逐题散点 + 均值横线，能看出方差）
    ax = axes[0]
    for i, t in enumerate(tiers):
        xs = [i + (j - (data[t]["n"] - 1) / 2) * 0.055 for j in range(data[t]["n"])]
        ax.scatter(xs, data[t]["lat"], s=18, color=colors[i], alpha=.55, linewidths=0)
        mean = sum(data[t]["lat"]) / len(data[t]["lat"])
        ax.hlines(mean, i - 0.3, i + 0.3, color=colors[i], linewidth=2.2)
        ax.text(i + 0.34, mean, f"{mean:.0f}", va="center", fontsize=8, color=colors[i])
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("端到端延迟 (ms)")
    ax.set_title("逐题延迟（散点）+ 均值（横线）")
    ax.grid(axis="y", alpha=.3)
    # 中：首字延迟 vs 吞吐（双轴，云端不能只看总时间）
    ax = axes[1]
    ttfts = [sum(data[t]["ttft"]) / len(data[t]["ttft"]) for t in tiers]
    bar = ax.bar(range(len(tiers)), ttfts, color=colors, alpha=.85)
    ax.set_ylabel("首字延迟 TTFT (ms)", color="#374151")
    ax.set_title("首字延迟与峰值显存")
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels(labels, fontsize=8.5, rotation=12)
    ax.grid(axis="y", alpha=.3)
    for b, t in zip(bar, tiers, strict=False):
        cx = b.get_x() + b.get_width() / 2
        label = f"显存 {data[t]['vram']:.0f} MB" if data[t]["vram"] > 0 else "云端 0 MB"
        ax.text(cx, b.get_height() + 18, label,
                ha="center", fontsize=8.5, color=colors[tiers.index(t)], fontweight="bold",
                va="bottom")
    ax.set_ylim(0, max(ttfts) * 1.22)
    # 右：拒答题数——本项目最重要的行为差异
    ax = axes[2]
    vals = [data[t]["refuse"] for t in tiers]
    bar = ax.bar(range(len(tiers)), vals, color=colors, alpha=.85)
    ax.set_ylabel("拒答题数 / 10")
    ax.set_title("主动拒答（答案 ≤8 字）")
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels(labels, fontsize=8.5, rotation=12)
    ax.set_ylim(0, 10.5)
    ax.axhline(10, color="#9ca3af", linestyle=":", linewidth=1)
    ax.grid(axis="y", alpha=.3)
    for b, v in zip(bar, vals, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, str(v), ha="center", fontsize=10, fontweight="bold")
    fig.suptitle("实验③ 四档实测：本地 3B/1.5B vs 云端 GLM-4-Flash/Z1-Flash（GLM-4.7-Flash 测试窗口内不可得）", y=1.05, fontsize=11)
    fig.tight_layout()
    out = FIGS / "fig_exp3_local_vs_api.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def fig_exp4():
    p = C.RESULTS / "exp4_summary.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    by_func = d.get("by_function", {})

    # 用「用例类别」的原始明细按 正常/边界/异常 三档重聚合，
    # 而不是直接画 8 个各含 1 条用例的子类（标签重叠且信息量低）。
    rows = read_csv("exp4_func_tests.csv")
    cat_map = {"正常": "正常", "边界": "边界", "异常": "异常"}
    agg: dict[str, list[int]] = {"正常": [0, 0], "边界": [0, 0], "异常": [0, 0]}
    for r in rows:
        raw = r["category"]
        key = next((v for k, v in cat_map.items() if raw.startswith(k)), "其他")
        agg.setdefault(key, [0, 0])
        agg[key][1] += 1
        agg[key][0] += (str(r["passed"]).lower() == "true")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1]})

    # 左：按功能
    names = list(by_func.keys())
    rates = [by_func[k]["rate"] * 100 for k in names]
    labels = [f"{k}\n({by_func[k]['passed']}/{by_func[k]['total']})" for k in names]
    bars = axes[0].bar(labels, rates, color="#3056d3")
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("通过率 (%)")
    axes[0].set_title("按功能")
    axes[0].grid(axis="y", alpha=.3)
    for b, r in zip(bars, rates):
        axes[0].text(b.get_x() + b.get_width()/2, r + 2, f"{r:.1f}%", ha="center", fontsize=9)

    # 右：按类别三档
    order = [k for k in ["正常", "边界", "异常"] if k in agg and agg[k][1] > 0]
    rates2 = [agg[k][0] / agg[k][1] * 100 for k in order]
    labels2 = [f"{k}\n({agg[k][0]}/{agg[k][1]})" for k in order]
    bars2 = axes[1].bar(labels2, rates2, color="#059669")
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("通过率 (%)")
    axes[1].set_title("按用例类别（正常 / 边界 / 异常）")
    axes[1].grid(axis="y", alpha=.3)
    for b, r in zip(bars2, rates2):
        axes[1].text(b.get_x() + b.get_width()/2, r + 2, f"{r:.1f}%", ha="center", fontsize=9)

    fig.suptitle(f"实验④ 三功能测试通过率（总体 {d['passed']}/{d['total']} = {d['success_rate']:.1%}）", y=1.03)
    out = FIGS / "fig_exp4_func_tests.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def fig_threshold():
    p = C.RESULTS / "threshold_sweep.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    curve = d["curve"]
    xs = [r["threshold"] for r in curve]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(xs, [r["tpr"] for r in curve], marker="o", ms=3, label="TPR（应答题通过率）", color="#059669")
    ax.plot(xs, [r["fpr"] for r in curve], marker="s", ms=3, label="FPR（不应答题误召率）", color="#dc2626")
    best = d.get("best_youden")
    if best:
        ax.axvline(best["threshold"], ls="--", color="#6b7280",
                   label=f"Youden 最优 t={best['threshold']:.2f}")
    cur = C.INSUFFICIENT_SCORE
    ax.axvline(cur, ls=":", color="#3056d3", label=f"当前采用 t={cur:.2f}")
    ax.set_xlabel("拒答阈值")
    ax.set_ylabel("比率")
    ax.set_title("拒答阈值标定曲线（12 正例 / 9 负例）")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    out = FIGS / "fig_threshold.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def fig_corpus():
    """语料分布：各章 chunk 数。"""
    p = C.CORPUS_JSONL
    if not p.exists():
        return
    recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    chap = {}
    exam = 0
    for r in recs:
        if r["type"] == "chapter":
            chap[r["chapter"]] = chap.get(r["chapter"], 0) + 1
        else:
            exam += 1
    fig, ax = plt.subplots(figsize=(9, 4))
    ks = sorted(chap.keys(), key=lambda x: int(x))
    ax.bar([f"ch{k}" for k in ks], [chap[k] for k in ks], color="#3056d3", label="讲义 chunk")
    ax.bar(["真题"], [exam], color="#f59e0b", label="真题 chunk")
    ax.set_ylabel("chunk 数")
    ax.set_title(f"语料分布（讲义 {sum(chap.values())} + 真题 {exam} = {len(recs)} 条）")
    ax.legend()
    ax.grid(axis="y", alpha=.3)
    out = FIGS / "fig_corpus_dist.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def fig_exp5():
    """实验⑤：上下文条数 vs 答案长度（两档）。准确率列待人工标注，此处只画客观量。"""
    data = {}
    for tier in ("A", "B"):
        rows = read_csv(f"exp5_ctx_ablation_{tier}.csv")
        if not rows:
            continue
        agg: dict[int, list[int]] = {}
        for r in rows:
            agg.setdefault(int(r["top_k"]), []).append(int(r["answer_len"]))
        data[tier] = {k: sum(v) / len(v) for k, v in sorted(agg.items())}
    if not data:
        return

    ks = sorted(next(iter(data.values())).keys())
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.36
    xs = list(range(len(ks)))
    for i, (tier, color) in enumerate([("A", "#3056d3"), ("B", "#059669")]):
        if tier not in data:
            continue
        vals = [data[tier][k] for k in ks]
        bars = ax.bar([x + (i - 0.5) * w for x in xs], vals, w,
                      label=TIER_LABEL[tier], color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 6, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"k={k}" + ("（裸 LLM）" if k == 0 else "") for k in ks], fontsize=9)
    ax.set_xlabel("喂给模型的上下文条数 k")
    ax.set_ylabel("平均答案长度（字）")
    ax.set_title("实验⑤ 上下文条数消融：3B 在 k=1 最聚焦，1.5B 随 k 单调变啰嗦")
    ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=9)
    out = FIGS / "fig_exp5_ctx_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def fig_exp6():
    """实验⑥：上下文粒度 vs 准确率。"""
    p = C.RESULTS / "exp6_summary.json"
    if not p.exists():
        print("  [SKIP] exp6_summary.json 不存在")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    acc = d["acc"]
    labels = {"A": "top1单块\n(~220字)", "B": "top3块\n(~600字)",
              "C": "整章合并\n(~2000字)", "D": "裸LLM\n(无资料)"}
    keys = ["A", "B", "C", "D"]
    vals = [acc[k] * 100 for k in keys]
    colors = ["#3056d3", "#3056d3", "#3056d3", "#9ca3af"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bars = ax.bar([labels[k] for k in keys], vals, color=colors)
    ax.set_ylabel("答案准确率 (%)")
    ax.set_ylim(0, 100)
    ax.set_title("实验⑥ 上下文粒度消融：资料越多越好，但仍追不上不用资料")
    ax.grid(axis="y", alpha=.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 2, f"{v:.1f}%", ha="center", fontsize=10)
    ax.axhline(vals[3], ls="--", color="#6b7280", alpha=.7, label="裸 LLM 基线")
    ax.axhline(vals[0], ls=":", color="#dc2626", alpha=.7, label="当前生产配置")
    ax.legend(fontsize=8, loc="lower right")
    out = FIGS / "fig_exp6_ctx_granularity.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def fig_exp7():
    """实验⑦：微调对照 —— 拒答率对比。"""
    p = C.RESULTS / "exp7_finetune_compare.json"
    if not p.exists():
        print("  [SKIP] exp7 不存在")
        return
    rows = json.loads(p.read_text(encoding="utf-8"))
    cfgs = ["A_base", "B_lora", "C_lora_rag", "D_base_rag"]
    labels = {"A_base": "A 基座\n无资料", "B_lora": "B 微调\n无资料",
              "C_lora_rag": "C 微调\n+RAG", "D_base_rag": "D 基座\n+RAG"}
    ref_refuse, ref_misrefuse = [], []
    for c in cfgs:
        sub = [r for r in rows if r["config"] == c]
        aq = [r for r in sub if r["expect"] == "answer"]
        rq = [r for r in sub if r["expect"] == "refuse"]
        ref_refuse.append(sum(1 for r in rq if r["refused"]) / max(1, len(rq)) * 100)
        ref_misrefuse.append(sum(1 for r in aq if r["refused"]) / max(1, len(aq)) * 100)

    import numpy as np
    x = np.arange(len(cfgs)); w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.4))
    b1 = ax.bar(x - w/2, ref_refuse, w, label="无关题拒答率（越高越好）", color="#059669")
    b2 = ax.bar(x + w/2, ref_misrefuse, w, label="课程题误拒率（越低越好）", color="#dc2626")
    ax.set_xticks(x); ax.set_xticklabels([labels[c] for c in cfgs], fontsize=9)
    ax.set_ylabel("比率 (%)"); ax.set_ylim(0, 115)
    ax.set_title("实验⑦ 小模型微调对照：拒答能力 vs 误拒代价")
    ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x()+b.get_width()/2, h+2, f"{h:.0f}%", ha="center", fontsize=8)
    out = FIGS / "fig_exp7_finetune.png"
    fig.savefig(out); plt.close(fig)
    print(f"  [OK] {out.name}")


def fig_exp8():
    """实验⑧：检索相关性分类器 —— 训练 vs 基线。"""
    p = C.RESULTS / "exp8_baseline.json"
    if not p.exists():
        print("  [SKIP] exp8_baseline.json 不存在")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    res = d["results"]
    keys = ["A_random", "B_cosine", "C_trained"]
    labels = {"A_random": "A 随机基线", "B_cosine": "B 纯余弦\n(不训练)", "C_trained": "C 训练分类头"}
    names = ["accuracy", "precision", "recall", "f1"]
    titles = ["准确率 Acc", "精确率 P", "召回率 R", "F1"]
    colors = ["#9ca3af", "#f59e0b", "#2D5BFF"]

    import numpy as np
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, m, title in zip(axes, names, titles):
        vals = [res[k][m] * 100 for k in keys]
        bars = ax.bar([labels[k] for k in keys], vals, color=colors, width=.62)
        ax.set_ylim(0, 110)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+2, f"{v:.0f}", ha="center", fontsize=9)
        plt.setp(ax.get_xticklabels(), fontsize=8)
    fig.suptitle("实验⑧ 检索相关性二分类：训练 vs 基线（测试集 36 条）", y=1.05)
    out = FIGS / "fig_exp8_classifier.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")

    # 余弦分布重叠图：解释「为什么阈值法不够」
    cd = d.get("cosine_dist")
    if cd:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.barh(["正例 (相关)", "负例 (不相关)"],
                [cd["pos_mean"], cd["neg_mean"]], color=["#2D5BFF", "#9ca3af"], height=.45)
        ax.set_xlim(0, 1)
        ax.set_xlabel("bge 余弦相似度（均值）")
        ax.set_title("实验⑧ 补充：正负样本的余弦分布严重重叠，阈值法难以区分", fontsize=11)
        for i, (k, rng) in enumerate([("pos", f"[{cd['pos_min']:.2f}, {cd['pos_max']:.2f}]"),
                                     ("neg", f"[{cd['neg_min']:.2f}, {cd['neg_max']:.2f}]")]):
            base = cd["pos_mean"] if k == "pos" else cd["neg_mean"]
            ax.text(base + .01, i, f"  {base:.3f}  范围 {rng}", va="center", fontsize=9)
        ax.grid(axis="x", alpha=.3)
        out2 = FIGS / "fig_exp8_cosine_overlap.png"
        fig.savefig(out2)
        plt.close(fig)
        print(f"  [OK] {out2.name}")


if __name__ == "__main__":
    print("生成图表 ->", FIGS)
    fig_corpus()
    fig_exp1()
    fig_exp2()
    fig_exp3()
    fig_exp4()
    fig_exp5()
    fig_exp6()
    fig_exp7()
    fig_exp8()
    fig_threshold()
    print("完成")
