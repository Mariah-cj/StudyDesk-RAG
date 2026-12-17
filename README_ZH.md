# StudyDesk RAG — 本地私有化个人学习知识库与复习工作台

> **通用、离线优先的个人学习 RAG 工作台：支持自由创建多学科知识库、Web 端拖拽导入 Markdown / TXT / PDF / JSONL 笔记、SSE 实时流式问答与错题诊断，兼容 8 GB 消费级显卡本地离线推理（纯 Torch AWQ）及 Ollama / DeepSeek / GLM 等任意 OpenAI 兼容后端。**

[English README](./README.md) · [60 秒演示分镜脚本](./docs/DEMO_SCRIPT.md) · [技术深挖 Q&A 手册](./docs/INTERVIEW_QA.md) · [开源隐私体检报告](./docs/OSS_PRIVACY_AUDIT.md)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![Vue 3](https://img.shields.io/badge/Vue-3.5-4FC08D?logo=vuedotjs&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-60%20passed%20%28%E9%9B%B6GPU%E5%8F%AF%E8%B7%91%29-2ea44f)
![VRAM](https://img.shields.io/badge/%E6%9C%AC%E5%9C%B0%E6%98%BE%E5%AD%98-%E2%89%A4%206.5%20GB%20%28RTX%204060%29-76B900?logo=nvidia&logoColor=white)

---

## 系统架构

```mermaid
flowchart LR
    UI["Vue 3 StudyDesk 工作台\n(多知识库切换 + 拖拽导入 + SSE 流式)"] <--> API["FastAPI 后端 (:8123)\n多知识库 CRUD + /qa/stream + /mistake/stream\n+ /search /health /corpus/stats"]

    API --> ING["通用解析切片 (ingest.py)\nMD 标题切分 / TXT / PDF / JSONL"]
    ING --> RT["按库隔离混合检索\n(kb_manager.py + retriever.py + hybrid.py)"]
    RT --> VEC["BGE-small-zh-v1.5\n512 维 CPU + ChromaDB"]
    RT --> BM25["零依赖 jieba/BM25\n专业术语精确匹配"]
    VEC --> RRF["加权 RRF 融合\nw_vec=1.0, w_bm25=0.35, k=60\n+ 余弦相似度回算"]
    BM25 --> RRF

    RRF --> GATE{"拒答门控\ntop1 < 0.46 ?"}
    GATE -- "是 (40-70 ms 秒拒)" --> ABSTAIN["显式声明资料不足\ninsufficient=true + 3 条来源"]
    GATE -- "否" --> LLM["流式推理层 (llm.py / api_llm.py)\n本地 Qwen2.5-3B-AWQ-fp16 (关 cuDNN SDPA)\n或 Ollama / DeepSeek / GLM / Extractive"]

    LLM --> API
    ABSTAIN --> API
    EXP["5 组消融实验 + 工程门禁\nverify.ps1 (60 单测 / ruff / pyright)"] -.-> API
```

---

## 五大工程与 RAG 核心亮点

### 1. 混合检索与加权 RRF 融合（含余弦分数回算）
- **核心模块**：[`project2_qa_system/backend/retriever.py`](./project2_qa_system/backend/retriever.py)、[`project2_qa_system/backend/hybrid.py`](./project2_qa_system/backend/hybrid.py)
- **双路协同**：`bge-small-zh-v1.5` 稠密向量检索（512 维、CPU 运行、显式 query 指令前缀）+ 40 行纯 Python 手写 `jieba/BM25` 词法检索（不引入 LangChain / Elasticsearch 重依赖），兼顾语义概念与专业术语/公式关键词精确命中。
- **加权 RRF 调优（`w_vec=1.0, w_bm25=0.35, k=60`）**：`chunk=200` 下混合检索将 `hit@5` 从纯向量的 `0.667` 提升至 `0.750`（平均延迟 `14.7 ms`）。实测等权 `1:1` RRF 会因 BM25 对语义题召回为空而把正确答案挤出 top-5（跌回 `0.667`），改为加权融合后保留向量主干并由 BM25 做术语补强。
- **余弦分回算**：RRF 只产生排序不产生相似度；对仅由 BM25 召回的 `0–2` 条候选按需回算真实余弦分，防止下游拒答阈值误伤。

### 2. 纯 PyTorch AWQ 本地离线反量化（数据不出域、消费级 8GB 显存稳跑）
- **核心模块**：[`project2_qa_system/backend/dequant_awq.py`](./project2_qa_system/backend/dequant_awq.py)、[`project2_qa_system/backend/llm.py`](./project2_qa_system/backend/llm.py)
- **彻底摆脱 `autoawq` 编译依赖**：Windows + CPython 3.12 环境下 `autoawq` 依赖 `triton`（无 `win_amd64` 轮子）无法安装，且无 CUDA 内核时退化为逐次 naive 反量化（`~0.34 s/token`）。本项目将 AWQ 4bit 位解包、列重排与 group-128 零点反量化内联为纯 Torch 实现 `_dequantize_gemm`，离线一次性落盘 fp16 走标准 cuBLAS，并通过 [`test_dequant.py`](./project2_qa_system/tests/test_dequant.py) 与官方 AWQ golden 向量**逐元素相等验证**。
- **绕开 cuDNN SDPA 性能塌陷（提速 11.5 倍）**：在 `torch 2.5.0+cu121` / `cuDNN 9.1` / RTX 4060 Laptop 8 GB 组合下，单 token decode 触发 `aten::_scaled_dot_product_cudnn_attention` 病态退化（`0.4010 s/token`），导致 `/api/mistake` 累积到 `231.6 s` 甚至静默退出。在 `llm.py` 显式调用 `torch.backends.cuda.enable_cudnn_sdp(False)` 后恢复为 **`0.0348 s/token`**（`/api/mistake` 降至 `10.1 s`），峰值显存稳定控制在 **`6080–6480 MB <= 7.5 GB`**。

### 3. 冻结 API 契约与前后端单命令同源交付
- **核心模块**：[`project2_qa_system/backend/main.py`](./project2_qa_system/backend/main.py)、[`project2_qa_system/tests/test_contract.py`](./project2_qa_system/tests/test_contract.py)
- **5 个标准化端点**：`GET /api/health`、`POST /api/search`、`POST /api/qa`、`POST /api/mistake`、`GET /api/corpus/stats`。
- **契约化错误兜底**：重写 `RequestValidationError`、`StarletteHTTPException` 与全局异常处理器，对 `/api/*` 路由统一返回 HTTP 200 + `{"error": {"code", "message"}}`（杜绝前端 JSON 解析崩溃），同时保留静态资源的真实 404。
- **同源托管**：所有 `/api` 路由之后挂载 `frontend/dist`（`StaticFiles(html=True)`），一条命令在 `8123` 端口同时交付前端页面与后端 API，并由 **24 例契约回归测试**守卫。

### 4. 可复现的 5 组消融实验与诚实踩坑洞察
- **实验数据与图表**：[`results/`](./results/)、[`figs/`](./figs/)、[`project2_qa_system/experiments/`](./project2_qa_system/experiments/)

| 实验组 | 实测核心数据 | 工程洞察与结论 |
| :--- | :--- | :--- |
| **实验① `chunk_size × top_k`** | `chunk=200, top_k=5`：`hit@5=0.6667`、`MRR=0.3639`、`14.7 ms`（全面优于 `400/800`） | 细粒度切片更利于公式与概念题召回，验证 `DEFAULT_CHUNK_SIZE=200` |
| **实验② RAG vs 裸 LLM** | 词面 grounding 显示 3B RAG 增益 `+65.4%`（`0.2766` vs `0.1672`），**但人工判分完全反转**：3B RAG **`0.550`** vs 裸 LLM **`0.800`**（`Δ = -0.250`） | **发现 1：grounding 与正确性脱钩。** 语料仅 124 条且 ch9 缺失、「切比雪夫/全通/椭圆/采样定理」出现 **0 次**，窄语料缺口诱发错误迁移与**虚构引用**，导致 RAG 负收益 |
| **实验③ 本地 vs 云端四档** | 本地 3B 首字 TTFT **`327.5 ms`**（快于云端 `744–785 ms`）、显存 `6080 MB`；云端 GLM-4-Flash 端到端中位数 `1101 ms`；拒答感知得分：GLM-Z1-Flash **`0.900`** > GLM-4-Flash `0.750` > 本地 3B `0.500` > 本地 1.5B `0.200` | 本地赢在首字延迟与数据不出域，云端赢在端到端峰值与「敢拒答/拒得准」的证据自觉 |
| **实验④ 三功能端到端测试** | **20/20 = 100%**（`qa 9/9`、`search 6/6`、`mistake 5/5`）；越界与语料缺口题 `40–70 ms` 秒拒 | 验证契约错误体、拒答门控与正常链路端到端可用 |
| **实验⑤ 上下文条数 + 阈值标定** | Youden `J=0.81` 最优点 `INSUFFICIENT_SCORE=0.46`（`TPR 91.67% / FPR 11.11% / Acc 90.5%`），但**正例最低 `0.4492` < 负例最高 `0.5203`** | **发现 2：单阈值原理性不可分。** 调阈值无法根治误放行，生产级 RAG 必须引入二阶段置信校验或 Cross-Encoder Rerank |

### 5. 零 GPU 秒跑的自动化工程门禁
- **核心模块**：[`scripts/verify.ps1`](./scripts/verify.ps1)、[`scripts/pyright-baseline.txt`](./scripts/pyright-baseline.txt)、[`pyproject.toml`](./pyproject.toml)
- 无需 GPU，约 35 秒一键跑通四道确定性检查（`PASS / SKIP / WARN / FAIL` 四态汇总）：
  1. `ruff check .` — 代码静态规范检查
  2. `ruff format --check .` — 风格一致性校验（`24 files already formatted`）
  3. `pyright` — 基线锁定 32 条既有三方库类型债（**只许减不许增**，新增即判 FAIL）
  4. `pytest` — **52 passed, 1 deselected**（24 契约 + 17 检索 + 3 AWQ 反量化 golden + 8 流水线用例，通过 `QA_BACKEND=extractive` 与 ASGI `TestClient` 零显存全离线执行）

---

## 分层最低硬件配置

| 档位 | 运行模式 | 最低配置 | 可验证能力 |
| :--- | :--- | :--- | :--- |
| **0 档（零 GPU）** | CI 门禁 / 检索与契约验证 / 抽取式兜底 | 纯 CPU + 4 GB 内存 | 一键跑通 `verify.ps1` 全部 52 项单测、BGE+BM25 混合检索、AWQ 反量化数学单测与 FastAPI 契约 |
| **1 档（入门显存）** | 本地 1.5B（`QA_TIER=B`） | 4–6 GB 显存（峰值 `3097 MB`） | 全本地离线 RAG 问答与错题分析（`39.25 tok/s`，TTFT `177.3 ms`） |
| **2 档（推荐主案）** | 本地 3B-AWQ-fp16（`QA_TIER=A`） | 8 GB 显存（峰值 `6080–6480 MB`） | 完整主案离线推理（`24.61 tok/s`，TTFT `327.5 ms`，RTX 4060 Laptop 实测） |
| **3 档（云端对照）** | 兼容 OpenAI 协议的 GLM 免费档 | 纯 CPU + `QA_API_KEY` | 云端多档位时延与拒答对照实验（`GLM-4-Flash-250414` / `GLM-Z1-Flash`） |

---

## 快速开始（Quickstart）

### 方式 A：零 GPU 快速验证（推荐第一步，无需下载大模型权重）

```powershell
# 1. 创建 Python 3.12 虚拟环境并安装依赖
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 2. 运行四步工程门禁（ruff + pyright 基线 + 52 项 pytest 单测）
pwsh -NoProfile -File .\scripts\verify.ps1
```

无 GPU 机器也可使用内置 `extractive` 抽取兜底模式秒启后端，直接体验 API 与前端交互：

```powershell
cd project2_qa_system
$env:QA_BACKEND = "extractive"
..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8123
```

### 方式 B：完整本地 GPU 离线部署（Qwen2.5-3B AWQ）

1. 将 `bge-small-zh-v1.5` 与 `Qwen2.5-3B-Instruct-AWQ` 放入 `models/` 目录（或通过 `QA_MODELS_DIR` 指定外部目录）。
2. 执行一次性纯 Torch AWQ 离线反量化（输出 `Qwen2.5-3B-Instruct-AWQ-fp16`）：
   ```powershell
   cd project2_qa_system
   ..\.venv\Scripts\python.exe -m backend.dequant_awq
   ```
3. 构建持久化 ChromaDB 向量索引（124 条语料）：
   ```powershell
   ..\.venv\Scripts\python.exe -m backend.retriever --build
   ```
4. 启动服务（须在 `project2_qa_system/` 目录下执行，访问 `http://127.0.0.1:8123`）：
   ```powershell
   ..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8123
   ```
5. （可选）运行真实 3B 模型冒烟测试（需约 6.5 GB 显存）：
   ```powershell
   pwsh -NoProfile -File .\scripts\verify.ps1 -Slow
   ```

---

## 延伸文档

- **60–90 秒求职演示分镜脚本**：[`docs/DEMO_SCRIPT.md`](./docs/DEMO_SCRIPT.md)
- **面试官高频深挖 Q&A 手册（12 题）**：[`docs/INTERVIEW_QA.md`](./docs/INTERVIEW_QA.md)
- **开源前隐私与杂文件体检报告**：[`docs/OSS_PRIVACY_AUDIT.md`](./docs/OSS_PRIVACY_AUDIT.md)
