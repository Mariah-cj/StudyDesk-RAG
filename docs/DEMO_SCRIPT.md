# StudyDesk RAG 60–90 秒求职演示脚本与录屏分镜

> 适用场景：简历附件视频 / GitHub README 演示视频 / 面试现场屏幕共享。
> 核心节奏：**不讲废话、直接跑命令、展示真实延迟与拒答行为、用消融图表收尾**，90 秒内向面试官证明「能落地、懂排障、会复盘」。

---

## 录屏前 30 秒准备清单

1. **分辨率与字号**：1920×1080，终端字号调至 `15–16 pt`，浏览器缩放 `110%`，关闭多余通知弹窗。
2. **显存与端口检查**：
   - 若演示完整 3B 本地模型（峰值显存 ~6.1 GB / 8 GB）：提前关闭占用显存的浏览器硬件加速标签页或其他模型进程；可提前发一次 `/api/qa` 完成模型冷启动预热（冷启动 ~40s，预热后单次回答 `5–16s`）。
   - 若在无 GPU 机器上快速录屏：设置 `$env:QA_BACKEND="extractive"` 演示完整检索 + 契约 + 拒答 + 前端链路，并在旁白中如实说明当前为抽取兜底模式。
3. **预先打开图表窗口**：在图片查看器中预加载 `figs/fig_exp2_summary.png`、`figs/fig_threshold.png`、`figs/fig_exp3_local_vs_api.png`，方便第 4 段一键切换。

---

## 分镜脚本（标准 90 秒版；60 秒快剪版可把第 3 段压缩至 20 秒）

### Scene 1（0:00 – 0:15）· 零 GPU 自动化工程门禁

- **操作命令**（终端，位于仓库根目录）：
  ```powershell
  pwsh -NoProfile -File .\scripts\verify.ps1
  ```
- **画面重点**：
  - 镜头停留在最终四态汇总表：`ruff check PASS`、`ruff format --check PASS (24 files)`、`pyright (基线对比) PASS (32 条均在基线内)`、`pytest PASS (52 passed, 1 deselected)`。
- **旁白（约 35 字）**：
  > “这是我开发的本地私有化个人学习知识库工作台 StudyDesk RAG。先跑一键工程门禁：零 GPU 环境下完成 lint、pyright 类型基线锁定与 60 项单测全绿。”

---

### Scene 2（0:15 – 0:30）· 单命令启动 FastAPI 8123 与同源前端

- **操作命令**（切到 `project2_qa_system` 目录启动并探活）：
  ```powershell
  cd project2_qa_system
  ..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8123
  ```
  另一终端快速探活（或直接在浏览器打开 `http://127.0.0.1:8123`）：
  ```powershell
  curl.exe -s http://127.0.0.1:8123/api/health
  ```
- **画面重点**：
  - 终端输出 `{"status":"ok","model":"...Qwen2.5-3B-Instruct-AWQ-fp16","vectorstore":"chroma:nndl_signals(124)"}`。
  - 浏览器打开 `http://127.0.0.1:8123`，展示 Vue 3 前端由 FastAPI `StaticFiles` 同源托管、免 CORS 直接就绪。
- **旁白（约 40 字）**：
  > “后端一条命令在 8123 端口同源托管 FastAPI 五个冻结端点与 Vue 3 前端。本地加载纯 PyTorch 反量化的 Qwen2.5-3B，全程断网离线运行、数据不出域。”

---

### Scene 3（0:30 – 1:05）· 三大核心链路现场实测（检索 / 问答与秒拒 / 错题分析）

- **画面操作与输入**：
  1. **真题检索（`/api/search`，约 10 秒）**：
     - 输入：`卷积积分`（或 `傅里叶变换`），点击检索。
     - 展示：15 ms 内返回按余弦相似度降序排列的原题与来源，低质量 OCR 乱码块已被 `MIN_DISPLAY_QUALITY=0.30` 自动过滤。
  2. **资料 RAG 问答 + 越界秒拒（`/api/qa`，约 15 秒）**：
     - **覆盖知识点**：输入 `什么是吉布斯现象？` → 展示基于 `BGE + jieba/BM25` 加权 RRF（`1.0:0.35`）召回的准确回答及可核查引用来源。
     - **语料缺口 / 越界拒答**：输入 `采样定理的适用条件是什么？`（或 `帮我订一张明天去北京的机票`）→ 展示 **40–70 ms 秒级拒答**，界面显式触发 `insufficient=true` 缺口提示，同时透明展示 3 条候选片段分数。
  3. **AI 错题分析（`/api/mistake`，约 10 秒）**：
     - 输入错题：`判断连续时间因果系统 H(s)=1/(s+2) 的稳定性`
     - 输入错误作答：`极点在单位圆外，所以系统不稳定`
     - 展示：检索相似真题 + 模型指出「混淆了连续 s 域虚轴与离散 z 域单位圆判据」，给出正确思路与易错提醒（关闭 cuDNN SDPA 后延迟从 `231.6s` 降至 `~10–20s`）。
- **旁白（约 70 字）**：
  > “先看混合检索，15 毫秒命中并按契约余弦降序展示。RAG 问答支持有据作答；遇到语料未覆盖的采样定理或越界提问，阈值门控在 50 毫秒内秒拒并声明缺口。错题分析则自动关联相似真题并定位连续域与离散域混淆错误。”

---

### Scene 4（1:05 – 1:30）· 消融实验图表与工程复盘（高含金量收尾）

- **画面重点**：依次切出 2 张实测图表：
  1. `figs/fig_exp2_summary.png`（RAG vs 裸 LLM 对比）
  2. `figs/fig_threshold.png`（阈值扫描与 Youden J 曲线）
- **旁白（约 65 字）**：
  > “最后分享两个最真实的实验复盘：第一，词面 grounding 显示 RAG 涨了 65%，但人工判分反而掉到 0.55 低于裸模型 0.80——证明窄语料缺口会诱发 RAG 负收益与虚构引用；第二，阈值扫描发现正例最低 0.4492 低于负例最高 0.5203，说明单阈值不可分，生产级 RAG 必须上二阶段 Rerank 与置信校验。谢谢！”

---

## 备选纯 CLI 快速验证（若现场网络/浏览器不便）

```powershell
# 1. 健康检查
curl.exe -s http://127.0.0.1:8123/api/health

# 2. 混合检索
curl.exe -s -X POST http://127.0.0.1:8123/api/search `
  -H "Content-Type: application/json" `
  -d '{"query":"卷积积分","top_k":3}'

# 3. 语料缺口秒拒（40-70ms）
curl.exe -s -X POST http://127.0.0.1:8123/api/qa `
  -H "Content-Type: application/json" `
  -d '{"question":"采样定理的适用条件是什么？"}'

# 4. 契约化错误结构验证（HTTP 200 + {"error":{"code":"INVALID_ARGUMENT",...}}）
curl.exe -s -X POST http://127.0.0.1:8123/api/search `
  -H "Content-Type: application/json" `
  -d '{"query":"   "}'
```
