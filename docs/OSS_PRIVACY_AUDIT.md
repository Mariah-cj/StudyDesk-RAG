# Open-Source Pre-Release Privacy & Hygiene Audit

This document records the pre-release repository audit performed before publishing **StudyDesk RAG** (`project2_qa_system`) as a standalone personal open-source project on GitHub.

## 1. Audit Summary

| Category | Findings in Workspace | Public OSS Disposition |
| :--- | :--- | :--- |
| **API Keys / Secrets** | 0 leaked keys across `project2_qa_system/` and `results/` (verified via regex scan for OpenAI `sk-*`, GitHub `ghp_*`, Google `AIza*`, Bearer tokens, and BigModel key patterns) | Clean — no secret rotation required |
| **Course / Collaborator Archives** | `report/`, `_pack/`, `孙的交付/`, `archive/`, `分工与计划_v2.1.md`, `分别开工方案.md`, `神经网络与深度学习课程设计.pptx`, `PLAN.md`, `API契约_v1.0.md` | **Excluded** from OSS export (kept intact on `main`, never modified) |
| **Root Temporary Scratch Files** | Untracked `_chk.py`, `_chk2.py`, `_dens.py`, `_md.py`, `_pg.py`, `_pv.py`, `_pv2.py`, `_tw.py`, `_verify.py`, `_verify2.py`, `_*.png` | **Excluded** from OSS export and excluded from root lint/typecheck scope in `pyproject.toml` |
| **Runtime Logs & Regenerable Stores** | `project2_qa_system/_uvicorn_out.log`, `_uvicorn_err.log`, `project2_qa_system/data/chroma_db/`, `frontend/dist/`, `frontend/node_modules/` | **Excluded** via allowlist & `.gitignore` |
| **Local Model Weights** | `models/` (~10+ GB local weights: `Qwen2.5-3B-Instruct-AWQ-fp16`, `Qwen2.5-1.5B-Instruct`, `bge-small-zh-v1.5`) | **Excluded** via `.gitignore` and allowlist |
| **Hardcoded Local Machine Paths** | `project2_qa_system/data_collection/ocr_exams.py:16` (`C:\Users\30682\.dsh\tessdata`); `project2_qa_system/training/{eval_baseline.py,train_classifier.py,lora_out/adapter_config.json,lora_out/train_meta.json}` (`D:\小章鱼pro\...`); historical comment in `project2_qa_system/config.py:93` | `data_collection/` and `training/` are **excluded** from OSS export; `config.py` comment is noted as non-executable metadata (reviewable in post-export audit) |

## 2. Safe OSS Export Boundary

Rather than destructively deleting historical archives from the shared workspace, public releases are generated via an **allowlist-based export script**:

```powershell
pwsh -NoProfile -File .\scripts\export_oss.ps1 -Force -InitGit
```

What the allowlist exports:
- Portfolio documentation: `README.md`, `README_ZH.md`, `docs/`
- Core backend & config: `project2_qa_system/config.py`, `project2_qa_system/backend/`
- Frontend source: `project2_qa_system/frontend/` (source only, no `node_modules/` or `dist/`)
- Test suite & quality gate: `project2_qa_system/tests/` (52 automated tests), `scripts/verify.ps1`, `scripts/pyright-baseline.txt`, `pyproject.toml`, `requirements.txt`
- Clean corpus & evaluation data: `project2_qa_system/data/processed/corpus*.jsonl`, `project2_qa_system/data/exp_queries.jsonl`
- Reproducible experiment scripts, CSV/JSON metrics, and PNG charts: `project2_qa_system/experiments/`, `results/*.{csv,json}`, `figs/*.png`

After copying, `export_oss.ps1` automatically runs a post-export scan verifying:
1. Zero files larger than 20 MB (prevents accidental model weight / zip leaks).
2. Zero leaked API keys or bearer tokens.
3. Explicit reporting of any residual local machine path strings before `git push`.
