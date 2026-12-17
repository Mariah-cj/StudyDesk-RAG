# StudyDesk RAG — Local Privacy-First Personal Study & Knowledge-Base Workbench

> **A general-purpose, local-first hybrid RAG study workbench: create multi-subject knowledge bases, drag-and-drop Markdown / TXT / PDF / JSONL notes, stream cited answers via SSE, diagnose mistakes, and run offline on consumer 8 GB GPUs or any OpenAI-compatible endpoint (Ollama / DeepSeek / GLM).**

[中文文档 (README_ZH.md)](./README_ZH.md) · [60s Demo Script](./docs/DEMO_SCRIPT.md) · [Technical Deep-Dive Q&A](./docs/INTERVIEW_QA.md) · [OSS Privacy Audit](./docs/OSS_PRIVACY_AUDIT.md)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![Vue 3](https://img.shields.io/badge/Vue-3.5-4FC08D?logo=vuedotjs&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-60%20passed%20%28zero--GPU%29-2ea44f)
![VRAM](https://img.shields.io/badge/Local%20VRAM-%E2%89%A4%206.5%20GB%20%28RTX%204060%29-76B900?logo=nvidia&logoColor=white)

---

## System Architecture

```mermaid
flowchart LR
    UI["Vue 3 StudyDesk UI\n(KB Switcher + Drag-Drop Upload + SSE)"] <--> API["FastAPI Service (:8123)\nMulti-KB CRUD + /qa/stream + /mistake/stream\n+ /search /health /corpus/stats"]

    API --> ING["Universal Ingest (ingest.py)\nMD Heading / TXT / PDF / JSONL"]
    ING --> RT["Per-KB Hybrid Retriever\n(kb_manager.py + retriever.py + hybrid.py)"]
    RT --> VEC["BGE-small-zh-v1.5\n512-dim CPU + ChromaDB"]
    RT --> BM25["Zero-Dep jieba/BM25\nExact Term Matching"]
    VEC --> RRF["Weighted RRF Fusion\nw_vec=1.0, w_bm25=0.35, k=60\n+ Cosine Backfill"]
    BM25 --> RRF

    RRF --> GATE{"Threshold Gate\ntop1 < 0.46 ?"}
    GATE -- "Yes (40-70 ms)" --> ABSTAIN["Fast Abstention\ninsufficient=true + sources"]
    GATE -- "No" --> LLM["Streaming LLM Layer (llm.py / api_llm.py)\nLocal Qwen2.5-3B-AWQ-fp16 (cuDNN SDPA Off)\nor Ollama / DeepSeek / GLM / Extractive"]

    LLM --> API
    ABSTAIN --> API
    EXP["5 Ablation Suites + Gate\nverify.ps1 (60 tests, ruff, pyright)"] -.-> API
```

---

## 5 Engineering & RAG Highlights

### 1. Hybrid Retrieval + Weighted RRF with Cosine Backfill
- **Modules**: [`project2_qa_system/backend/retriever.py`](./project2_qa_system/backend/retriever.py), [`project2_qa_system/backend/hybrid.py`](./project2_qa_system/backend/hybrid.py)
- **Design**: Combines `bge-small-zh-v1.5` dense retrieval (512-dim, CPU, query instruction prefix) with a 40-line zero-dependency `jieba` + BM25 lexical index (no LangChain / Elasticsearch overhead).
- **Weighted RRF (`w_vec=1.0, w_bm25=0.35, k=60`)**: On `chunk=200`, hybrid retrieval improved `hit@5` from `0.667` (vector-only) to `0.750` at ~14.7 ms latency. Equal-weight `1:1` RRF regressed to `0.667` because BM25 returns empty on conceptual queries, penalizing vector-only hits.
- **Cosine Score Backfill**: Because RRF produces ranks rather than cosine similarity, BM25-only candidates are re-encoded on the fly (`0–2` items) so downstream abstention thresholds operate on true cosine scores.

### 2. Pure-Torch Offline AWQ Dequantization & Consumer-GPU Stability (Data Stays Local)
- **Modules**: [`project2_qa_system/backend/dequant_awq.py`](./project2_qa_system/backend/dequant_awq.py), [`project2_qa_system/backend/llm.py`](./project2_qa_system/backend/llm.py)
- **Zero `autoawq` / `triton` Dependency**: `autoawq` cannot install on Windows + CPython 3.12 (missing `triton` win_amd64 wheels). AWQ 4-bit bit-unpacking, column reordering, and group-128 zero-point dequantization (`_dequantize_gemm`) are inlined in pure PyTorch and verified **bit-exact** against official AWQ golden tensors in [`test_dequant.py`](./project2_qa_system/tests/test_dequant.py).
- **11.5x Decode Speedup Fix**: On `torch 2.5.0+cu121` / `cuDNN 9.1` / RTX 4060 Laptop 8 GB, `aten::_scaled_dot_product_cudnn_attention` suffered a pathological single-token decode regression (`0.4010 s/token`), pushing `/api/mistake` to `231.6 s` and triggering silent worker termination. Explicitly disabling cuDNN SDPA (`torch.backends.cuda.enable_cudnn_sdp(False)`) restored **0.0348 s/token** (11.5x faster, `/api/mistake` down to `10.1 s`) within **6080–6480 MB VRAM** (`<= 7.5 GB` budget).

### 3. Frozen API Contract & Single-Command Same-Origin Delivery
- **Modules**: [`project2_qa_system/backend/main.py`](./project2_qa_system/backend/main.py), [`project2_qa_system/tests/test_contract.py`](./project2_qa_system/tests/test_contract.py)
- **5 Endpoints**: `GET /api/health`, `POST /api/search`, `POST /api/qa`, `POST /api/mistake`, `GET /api/corpus/stats`.
- **Unified Error Envelope**: All `/api/*` errors (including Pydantic validation, 404, and 405) return `{"error": {"code", "message"}}` with HTTP 200 per the frozen contract, while static asset misses preserve real HTTP 404.
- **Same-Origin Static Hosting**: Mounting `frontend/dist` via `StaticFiles(html=True)` after `/api/*` routes enables single-command startup on port `8123` with zero CORS friction, guarded by **24 contract regression tests**.

### 4. Reproducible 5-Group Ablation Studies & Honest Failure Analysis
- **Artifacts**: [`results/`](./results/), [`figs/`](./figs/), [`project2_qa_system/experiments/`](./project2_qa_system/experiments/)
- Rather than cherry-picking metrics, all 5 ablation experiments and manual evaluations are preserved as-is:

| Experiment | Key Measured Finding | Takeaway |
| :--- | :--- | :--- |
| **Exp 1: `chunk_size × top_k`** | `chunk=200, top_k=5` achieves `hit@5=0.6667`, `MRR=0.3639`, `14.7 ms` (beating `400` and `800`) | Fine chunks improve recall on formula/concept queries |
| **Exp 2: RAG vs Bare LLM** | Word-overlap grounding showed `+65.4%` (`0.2766` vs `0.1672`), **but human eval reversed it**: 3B RAG `0.550` vs Bare LLM `0.800` (`Δ = -0.250`) | **Grounding ≠ correctness.** Corpus gaps (ch9 missing; `切比雪夫/全通/椭圆/采样定理` = 0 hits) caused RAG negative gain & fabricated citations |
| **Exp 3: Local vs Cloud API** | Local 3B TTFT `327.5 ms` (2.3x faster than cloud `744–785 ms`), VRAM `6080 MB`; Cloud GLM-Z1-Flash abstention-aware score `0.900` vs Local 3B `0.500` / 1.5B `0.200` | Local wins TTFT & privacy; larger models win abstention discipline |
| **Exp 4: Functional E2E Suite** | **20/20 = 100%** pass (`qa 9/9`, `search 6/6`, `mistake 5/5`); out-of-domain queries fast-abstain in `40–70 ms` | End-to-end contract, error handling, and fast abstention verified |
| **Exp 5 + Threshold Sweep** | Youden `J=0.81` at `t=0.46` (`TPR 91.67%`, `FPR 11.11%`, `Acc 90.5%`), **but positive min `0.4492` < negative max `0.5203`** | **Single-threshold inseparability** — production RAG requires two-stage verification / cross-encoder reranking |

### 5. Zero-GPU Engineering Quality Gate
- **Modules**: [`scripts/verify.ps1`](./scripts/verify.ps1), [`scripts/pyright-baseline.txt`](./scripts/pyright-baseline.txt), [`pyproject.toml`](./pyproject.toml)
- One command runs 4 deterministic gates in ~35 seconds **without a GPU**:
  1. `ruff check .` — lint rules (`E, F, I, B, UP, SIM`)
  2. `ruff format --check .` — strict formatting parity (`24 files already formatted`)
  3. `pyright` — ratchet baseline locking 32 pre-existing third-party typing issues (shrink-only; any regression fails CI)
  4. `pytest` — **52 passed, 1 slow deselected** (24 contract + 17 retrieval + 3 AWQ golden dequant + 8 pipeline tests, running via `QA_BACKEND=extractive` + ASGI `TestClient`)

---

## Tiered Hardware Requirements

| Tier | Mode | Hardware | Capabilities |
| :--- | :--- | :--- | :--- |
| **Tier 0 (Zero-GPU)** | CI Gate / Retrieval / Extractive Demo | CPU + 4 GB RAM | Run all 52 tests (`verify.ps1`), BGE+BM25 hybrid search, AWQ golden math tests, FastAPI contract |
| **Tier 1 (Lightweight GPU)** | Local 1.5B (`QA_TIER=B`) | 4–6 GB VRAM (~3.1 GB peak) | Full local offline RAG + mistake analysis (`~39.3 tok/s`, TTFT `177 ms`) |
| **Tier 2 (Recommended GPU)** | Local 3B-AWQ-fp16 (`QA_TIER=A`) | 8 GB VRAM (~6.1–6.5 GB peak) | Primary local offline RAG + mistake analysis (`~24.6 tok/s`, TTFT `328 ms`, RTX 4060 verified) |
| **Tier 3 (Cloud Comparison)** | OpenAI-compatible GLM Free Tier | CPU + API Key (`QA_API_KEY`) | Cloud benchmark comparison (`GLM-4-Flash-250414`, `GLM-Z1-Flash`) |

---

## Quickstart

### A. Zero-GPU Verification (Recommended First Step — No Model Download Needed)

```powershell
# 1. Create Python 3.12 venv and install dependencies
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 2. Run the full quality gate (ruff + pyright baseline + 52 pytest tests)
pwsh -NoProfile -File .\scripts\verify.ps1
```

You can also start the FastAPI server in **extractive fallback mode** (zero GPU, instant response) to inspect the API and UI:

```powershell
cd project2_qa_system
$env:QA_BACKEND = "extractive"
..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8123
```

### B. Full Local Offline GPU Mode (Qwen2.5-3B AWQ)

1. Place `bge-small-zh-v1.5` and `Qwen2.5-3B-Instruct-AWQ` under `models/` (or set `QA_MODELS_DIR`).
2. Run one-time pure-Torch AWQ offline dequantization to fp16:
   ```powershell
   cd project2_qa_system
   ..\.venv\Scripts\python.exe -m backend.dequant_awq
   ```
3. Build the persistent ChromaDB vector index (124 corpus chunks):
   ```powershell
   ..\.venv\Scripts\python.exe -m backend.retriever --build
   ```
4. Launch the backend (serves both `/api/*` and `frontend/dist` on `http://127.0.0.1:8123`):
   ```powershell
   ..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8123
   ```
5. Optional real-GPU 3B smoke test (~6.5 GB VRAM):
   ```powershell
   pwsh -NoProfile -File .\scripts\verify.ps1 -Slow
   ```

---

## Repository Layout

```text
.
├── README.md / README_ZH.md          # Bilingual project storefront
├── pyproject.toml / requirements.txt # Tooling, lint/pyright/pytest config & locked deps
├── docs/
│   ├── DEMO_SCRIPT.md                # 60-90s screen-recording script & voiceover
│   ├── INTERVIEW_QA.md               # 12 deep-dive RAG & local-deployment Q&As
│   └── OSS_PRIVACY_AUDIT.md          # Pre-release privacy & hygiene audit report
├── scripts/
│   ├── verify.ps1                    # 4-stage quality gate (PASS/SKIP/WARN/FAIL)
│   ├── pyright-baseline.txt          # Ratcheted 32-error typing baseline
│   └── export_oss.ps1                # Allowlist-based clean OSS repository exporter
├── project2_qa_system/
│   ├── config.py                     # Centralized tunable parameters & QA_* env vars
│   ├── backend/
│   │   ├── main.py                   # FastAPI 5 endpoints + StaticFiles hosting
│   │   ├── retriever.py              # BGE-small-zh + ChromaDB + hybrid entry
│   │   ├── hybrid.py                 # Zero-dep jieba/BM25 + weighted RRF
│   │   ├── dequant_awq.py            # Pure-Torch AWQ 4-bit offline dequantization
│   │   ├── llm.py                    # Local Qwen2.5 runner + extractive fallback
│   │   ├── api_llm.py                # Cloud GLM streaming benchmark client
│   │   └── prompt_utils.py           # Unified QA / mistake / bare prompt builders
│   ├── frontend/                     # Vue 3 + Vite + KaTeX UI
│   ├── data/                         # Processed corpus JSONL (124 chunks) & 30 eval queries
│   ├── experiments/                  # Reproducible ablation & threshold calibration scripts
│   └── tests/                        # 52 automated tests (contract, retrieval, dequant, pipeline)
├── results/                          # Raw CSV/JSON experiment metrics & human labels
└── figs/                             # Experiment plots & threshold sweep charts
```

---

## Further Reading

- **Live Demo Walkthrough**: [`docs/DEMO_SCRIPT.md`](./docs/DEMO_SCRIPT.md)
- **Technical Deep-Dive & Architecture Q&A**: [`docs/INTERVIEW_QA.md`](./docs/INTERVIEW_QA.md)
- **Clean Open-Source Export & Privacy Audit**: [`docs/OSS_PRIVACY_AUDIT.md`](./docs/OSS_PRIVACY_AUDIT.md)
