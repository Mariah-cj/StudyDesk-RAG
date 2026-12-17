"""全局配置：路径、模型、检索参数（所有实验的可调参数集中在此，便于消融）。"""

from __future__ import annotations

import os
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parent  # project2_qa_system/
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CORPUS_JSONL = PROCESSED / "corpus.jsonl"
CHROMA_DIR = DATA / "chroma_db"
KBS_DIR = DATA / "kbs"
RESULTS = ROOT.parent / "results"
FIGDIR = ROOT.parent / "figs"

os.makedirs(PROCESSED, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(KBS_DIR, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGDIR, exist_ok=True)

# ---------- 向量化 ----------
# BGE-small-zh：中文优化，512 维，纯 CPU 可跑，零服务依赖
# 优先用本地已下载的权重（modelscope 通道，避免 HF 直连被卡）；
# 本地不存在时回落到 hub 名称，由 sentence-transformers 自行拉取。
# 模型目录可整体外置：默认取仓库根的 models/，用 QA_MODELS_DIR 覆盖
MODELS_DIR = Path(os.environ.get("QA_MODELS_DIR", str(ROOT.parent / "models")))
_LOCAL_EMBED = MODELS_DIR / "bge-small-zh-v1.5"
EMBED_MODEL = os.environ.get(
    "QA_EMBED_MODEL",
    str(_LOCAL_EMBED) if _LOCAL_EMBED.exists() else "BAAI/bge-small-zh-v1.5",
)
EMBED_DIM = 512
COLLECTION = "nndl_signals"

# ---------- 检索默认参数（可被实验覆盖）----------
# chunk 大小取自实验① 的实测最优档（chunk=200 的 hit@5=0.667 vs chunk=400 的 0.500）。
# 早期默认 400 是未按实验结论回填的历史值，已纠正。
DEFAULT_CHUNK_SIZE = 200
DEFAULT_CHUNK_OVERLAP = 40
DEFAULT_TOP_K = 5

# ⚠️ 问答用的「喂给生成模型的上下文条数」与检索页的 top_k 是**两件事**，必须分开：
#   DEFAULT_TOP_K         : /api/search 返回给用户看的条数（5，用户希望多看到几道题）
#   QA_CONTEXT_K          : /api/qa 拼进 prompt 的上下文条数
#
# 实验⑤（exp5_ctx_ablation.py，人工标注 10 题）实测：
#   k=0(裸LLM) 75% | k=1 75% | k=2 70% | k=3 60% | k=5 65%
# 上下文越多越差 —— 噪声块把 1.5B 模型带偏（如 k=5 时把「收敛域含虚轴则稳定」
# 说成「则不稳定」）。故问答只喂 top-1，与裸 LLM 持平且答案可核查。
QA_CONTEXT_K = int(os.environ.get("QA_CONTEXT_K", "1"))

# 问答时的「首选资料类型」。
# 实测依据：对同一问题，真题的余弦分总是高于讲义（如「因果稳定」真题 0.618 vs 讲义 0.450），
# 但真题是 OCR 过的题干/解答片段，噪声重、且往往只是题目而非知识陈述；
# 讲义才是成体系的知识讲解。若直接取 top-1，模型经常被真题片段带偏
# （实测把「连续系统判据」答成「离散系统单位圆判据」）。
# 策略：问答优先在讲义里取 top-1；讲义没有可信结果时才回落到全库。
# ⚠️ 默认关闭：曾试过开启（值 "1"），实测**更差**——
#   讲义对「因果稳定」的最高余弦只有 0.4497，低于回落阈值 0.40+，导致该题被误判为资料不足；
#   同时「线性时不变」的答案反而从"混淆输入输出"退化为错误的 h(at+b)=ah(t)+bh(0)。
#   根因：讲义按 200 字切块后，单块只讲一个片段，不足以覆盖完整判定条件。
#   结论：这条路留着做对照实验，不用于生产。要开需先重标阈值并重跑实验⑤。
QA_PREFER_CHAPTER = os.environ.get("QA_PREFER_CHAPTER", "0") != "0"
# 讲义首个结果的余弦分若低于该值，就认为讲义里没有，回落到全库
QA_CHAPTER_MIN_SCORE = float(os.environ.get("QA_CHAPTER_MIN", "0.40"))

# 展示层质量门：中文占比低于该值的块不展示给用户。
# 依据：46 条真题里有 19 条中文占比 < 0.30（OCR 把公式识别成乱码，
# 如「了畏孔 敕已」「和域为 了>3」）。这类块检索能命中但显示是噪音。
# 注意：只在还有可读结果时才过滤，否则会整页空白。
MIN_DISPLAY_QUALITY = float(os.environ.get("QA_MIN_QUALITY", "0.30"))

# 混合检索：BM25 + 向量 RRF 融合。
# diag_retrieval.py 实测（chunk=200）：纯向量 hit@5=0.667 → 混合 0.750，延迟 10→11 ms。
# 设为 False 可退回纯向量（实验消融用）。
USE_HYBRID = os.environ.get("QA_HYBRID", "1") != "0"

# 加权 RRF 参数。等权(1:1)会把正确答案挤出 top5（实测 hit@5 0.750→0.667），
# 因为 BM25 对语义型问题常召回为空，一路缺失会被重罚。
# 权重由 experiments/tune_hybrid.py 在新语料上网格扫描确定。
RRF_K = 60
RRF_W_VEC = float(os.environ.get("QA_RRF_WVEC", "1.0"))
RRF_W_BM25 = float(os.environ.get("QA_RRF_WBM25", "0.35"))

# ---------- 生成模型 ----------
# 生成模型档位：
#   档 A（主案）：Qwen2.5-3B-Instruct-AWQ-fp16（经 backend/dequant_awq.py 离线反量化，显存 ~6.1-6.5GB）
#   档 B（对照）：Qwen2.5-1.5B-Instruct（fp16，显存 ~3.1GB）
#
# 主案用「离线反量化后的 fp16 权重」而不是原始 AWQ 目录，原因：
#   Windows + CPython 3.12 装不上 autoawq（依赖 triton，无 win_amd64 轮子；官方也只发到 cp311），
#   即便装上也无 awq_ext CUDA 内核，只能走 naive 实现，每次 forward 现算反量化，
#   实测 0.34s/token（61 字 21.5s）。
#   用 backend/dequant_awq.py 一次性反量化落盘后，推理走标准 cuBLAS fp16，
#   实测 0.0348s/token（快 10 倍），显存 6.48GB / 8GB。
_MODELS = {
    # 主案：3B AWQ 反量化后的 fp16（由 backend/dequant_awq.py 生成）
    "A": MODELS_DIR / "Qwen2.5-3B-Instruct-AWQ-fp16",
    # 对照档：1.5B fp16
    "B": MODELS_DIR / "Qwen2.5-1.5B-Instruct",
}
_ACTIVE_TIER = os.environ.get("QA_TIER", "A").upper()
_LOCAL_GEN = _MODELS.get(_ACTIVE_TIER, _MODELS["A"])
if not _LOCAL_GEN.exists():
    _LOCAL_GEN = _MODELS["A"] if _MODELS["A"].exists() else _MODELS["B"]
GENERATOR_MODEL = os.environ.get(
    "QA_GENERATOR",
    str(_LOCAL_GEN) if _LOCAL_GEN.exists() else "Qwen/Qwen2.5-1.5B-Instruct",
)
MAX_NEW_TOKENS = 256

# ---------- 拒答阈值 ----------
# 检索最高分低于该值 -> insufficient=True（不编造）
# 阈值标定（12 正例 + 9 负例），脚本：experiments/calibrate_threshold.py + threshold_sweep.py
#
# 演进记录（每次语料/检索变动都必须重标 —— 这是规律，不是一次性的）：
#   ① chunk=400 纯向量 : t=0.44, J=0.806, TPR=91.7%, FPR=11.1%, Acc=90.5%
#   ② chunk=400 + 0.42 : TPR=100% 但 FPR=22.2%, Acc=90.5%（用误召换零漏答）
#   ③ chunk=200 混合 + 清洗前语料(135): t=0.46, J=0.889, TPR=100%, FPR=11.1%, Acc=95.2%
#   ④ chunk=200 混合 + 清洗后语料(124): t=0.46, J=0.806, TPR=91.7%, FPR=11.1%, Acc=90.5%  ← 当前
#
# ④ 相比 ③ 的 TPR 掉回 91.7%，根因不在阈值，而在语料：
#   「采样定理」这个词在 124 条语料中出现 0 次（课件讲的是「抽样」，且无系统章节），
#   属于源资料的知识点缺口，调阈值无法解决。详见 docs/实验汇总.md 的「语料缺口」。
INSUFFICIENT_SCORE = float(os.environ.get("QA_INSUFF_SCORE", "0.46"))
