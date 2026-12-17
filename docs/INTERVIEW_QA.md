# StudyDesk RAG 面试官高频深挖 Q&A 手册

> 适用岗位：**FDE（AI Agent 现场交付工程师）/ AI 应用开发 / RAG & Agent 开发实习生**。
> 所有数字、函数名与实验结论均 100% 源自仓库真实源码与 `results/README_实验汇总.md` 实测数据。

---

## Q1：为什么用 `BGE + jieba/BM25 + 加权 RRF` 而不是纯向量检索？在《信号与系统》这类术语/公式密集场景有什么真实差异？

**核心结论**：纯向量检索擅长语义泛化，但对「专有名词/精确公式术语」不敏感；加入轻量 BM25 做**加权 RRF** 后，在 `chunk=200` 上将 `hit@5` 从 `0.667` 提升到 `0.750`，平均检索延迟仅 `14.7 ms`。

**源码与实测细节**（[`backend/hybrid.py`](../project2_qa_system/backend/hybrid.py)、[`config.py`](../project2_qa_system/config.py)）：
- **场景痛点**：例如查询「奈奎斯特采样率」「巴特沃斯滤波器」「拉普拉斯收敛域」时，BGE-small-zh 倾向于把大段讨论一般概念的文本排在前面，而 BM25 能通过精确词频/逆文档频率把包含精确术语的短块拉上来。
- **为什么用加权 RRF（`w_vec=1.0, w_bm25=0.35, k=60`）而不是等权 `1:1`**：
  - 我们在 `hybrid.py` 注释与实验中实测发现：**等权 `1:1` RRF 反而导致 `hit@5` 从 `0.750` 掉回 `0.667`**。
  - 根因：语料以讲义长段为主，对语义型问题（如“系统怎么判断稳不稳定”）BM25 往往召回为空；只在向量路出现的正确答案只拿 1 路分数，而被“两路都勉强命中但不核心”的候选拿 2 路分数反超。
  - 解法：将权重调整为 `w_vec=1.0, w_bm25=0.35`，保留稠密向量的主干排序，同时让 BM25 对术语命中形成有效加权补强。
- **为什么手写 40 行 `BM25Index` 而不用 Elasticsearch / LangChain**：124 条语料规模下纯 Python + `jieba` 内存检索耗时毫秒级，零外部服务运维成本，且所有参数（`RRF_K`、`RRF_W_VEC`、`RRF_W_BM25`）外置在 `config.py`，消融实验可控、无黑盒封装。

---

## Q2：RRF 融合输出的是排名分而不是余弦相似度，下游拒答阈值和前端排序怎么处理？

**核心结论**：在 [`backend/retriever.py`](../project2_qa_system/backend/retriever.py) 中实现**按需余弦分回算（Cosine Backfill）**，并在 [`backend/main.py`](../project2_qa_system/backend/main.py) 按契约要求解耦内部排序与对外展示。

**实现链路**：
1. 两路召回各取扩大候选池 `pool = max(top_k * 4, 20)`，避免早期截断丢失正确答案。
2. `rrf_fuse()` 融合后截取 `top_k`。仅靠 BM25 召回的条目初始没有向量 `score`（默认 `0.0`），如果直接进下游会导致误判为「资料不足」。
3. 对缺分候选（实测每次仅 `0–2` 条）实时调用 `self.embed()` 计算与 query 的归一化点积（余弦相似度），开销可忽略。
4. 在 `/api/qa` 内部按 `relevance`（RRF 分）选最相关上下文，同时用真实 `score`（余弦分）过 `INSUFFICIENT_SCORE=0.46` 拒答门；在 `/api/search` 端点按冻结契约要求对外按余弦分降序重排，保证「契约语义优先级高于内部排序策略」。

---

## Q3：为什么不用 `autoawq` 而手写纯 PyTorch AWQ 反量化（`dequant_awq.py`）？怎么保证位运算反量化不会静默写错？

**核心结论**：受限于 Windows + CPython 3.12 环境约束，`autoawq` 不可用且无 CUDA 内核时退化 10 倍；内联纯 Torch 离线反量化 + **官方 golden 向量逐元素单测**彻底解决了兼容性、吞吐与正确性三大问题。

**技术拆解**（[`backend/dequant_awq.py`](../project2_qa_system/backend/dequant_awq.py)、[`tests/test_dequant.py`](../project2_qa_system/tests/test_dequant.py)）：
1. **为什么装不上 `autoawq`**：`autoawq` 官方轮子只发到 cp311 且强依赖 `triton`（无 `win_amd64` 轮子），强装还会把 `torch 2.5.0+cu121` 降级到 `2.3.1`。即便装上，缺少 `awq_ext` CUDA 内核时每次 forward 都会走 naive PyTorch 实时反量化，实测 3B 退化到 `~0.34 s/token`（61 字耗 21.5s），无法支撑交互演示。
2. **离线反量化方案**：将 AWQ 4bit（group_size=128, zero_point）的位解包 `_unpack_awq`、列重排 `_reverse_awq_order`（`_AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]`）和 `(iw - iz) * scales` 完整内联为纯 Torch `_dequantize_gemm()`，离线一次性转存为标准 fp16 `safetensors`，推理时走原生 cuBLAS fp16，速度恢复到 **`0.0348 s/token`**（快 10 倍），且 `requirements.txt` 彻底移除 `autoawq`。
3. **如何防止位运算静默出错**：位解包一旦错一位，模型依然能前向推理不会报错，但输出全是乱码。我们在 `test_dequant.py` 中硬编码了官方 `awq.utils.packing_utils.dequantize_gemm` 生成的固定种子 `GOLDEN` 矩阵，通过 `torch.equal(got, want)` 做**逐元素 bit-exact 校验**，并单独覆盖了 `qzeros=0` 边界用例，确保零 `autoawq` 依赖的干净环境每次 CI 都能验证正确性。

---

## Q4：在 RTX 4060 8GB 显存下本地部署踩过哪些深坑？（`mistake` 端点静默退出与 `enable_cudnn_sdp(False)`）

**核心结论**：最隐蔽的坑不是 OOM，而是 `torch 2.5.0+cu121` + `cuDNN 9.1` + RTX 4060 Laptop 下的 **cuDNN SDPA 单 token 解码性能塌陷**。

**排障过程与实测数据**（[`backend/llm.py`](../project2_qa_system/backend/llm.py#L70-L84)）：
- **现象**：`/api/mistake` 端点延迟高达 `231.6 s`，连续跑批时累积到 400s 量级触发进程静默消失（无 Python traceback，极易被误判为显存 OOM）。
- **定位**：通过 PyTorch profiler 排查发现，默认 SDPA 调度到了 `aten::_scaled_dot_product_cudnn_attention`，在单 token decode 形状下性能极度病态——180 次调用耗时 **`3122 ms`**，而同期全部 linear 层总计仅 **`377 ms`**。
- **修复**：在 `LocalGenerator._load()` 中显式关闭 cuDNN SDPA：
  ```python
  if torch.cuda.is_available():
      torch.backends.cuda.enable_cudnn_sdp(False)
  ```
  自动回落至 flash / mem_efficient / math 后端，数值完全等价，单步解码从 **`0.4010 s/token` 降至 `0.0348 s/token`（提速 11.5 倍）**，`/api/mistake` 从 `231.6 s` 降至 **`10.1 s`**，20 条连续压测零崩溃；峰值显存稳定控制在 **`6080–6480 MB <= 7.5 GB`**。

---

## Q5：【高分送分题】实测发现「语料缺口导致 RAG 负收益（0.550 vs 0.800）」与「单阈值正负例得分重叠（0.4492 vs 0.5203）」，在企业级 RAG / FDE 交付中你会如何设计二阶段置信校验、Rerank 与拒答机制？

**背景事实**（[`results/README_实验汇总.md`](../results/README_实验汇总.md) §2.1 & §6）：
- **负收益根因**：124 条语料缺失 ch9，「切比雪夫/全通/椭圆/采样定理」出现 **0 次**。窄语料强行拼进 prompt 后，3B 模型出现错误迁移（拿 Z 域单位圆答拉氏收敛域）与**虚构引用**（声称“资料提到了切比雪夫滤波器”），导致人工判分 3B RAG `0.550` 显著低于裸 LLM `0.800`；而语料完整覆盖的「吉布斯现象」「调制解调」上 RAG 明显胜出。
- **单阈值不可分**：12 正例最低余弦 `0.4492`（采样定理）< 9 负例最高余弦 `0.5203`（“如何用信号与系统炖红烧肉”——因包含“信号与系统”词面撞高了双塔 BGE 分数）。Youden J 最优点 `t=0.46` 只能做到 `TPR 91.67% / FPR 11.11%`，任何单阈值都无法 100% 切分。

**企业级 FDE 落地方案（四层漏斗架构）**：
1. **前置意图路由（Intent / Domain Gate）**：轻量分类器或小模型路由，先过滤明显跨领域/闲聊/对抗注入（如“用信号与系统炖红烧肉”），避免单靠词面重叠骗过双塔嵌入。
2. **一阶段粗召 + 二阶段 Cross-Encoder Rerank**：保留 `BGE + BM25` RRF 宽召回（`top_k=20`），引入 Cross-Encoder（如 `bge-reranker-v2-m3`）对 `(query, passage)` 做全注意力交互打分，彻底拉开「词面撞车但语义无关」与「真正回答问题」的分差，取代双塔余弦单阈值。
3. **三档路由与生成后 NLI 忠实度校验**：
   - 高置信区间 → 严格基于证据生成并附行级引用；
   - 灰区（如 rerank score 介于 `t_low ~ t_high`）→ 触发 **Self-RAG / 证据充分性二次判断**，明确区分「资料部分覆盖（给出已覆盖部分 + 声明缺口）」与「直接拒答」；
   - 生成后对关键声明做轻量 NLI / 引用核验，拦截「虚构引用」（声明来自资料但原块无对应实体）。
4. **数据闭环（语料覆盖率监控）**：把高频拒答与低分 query 自动沉淀为「知识库缺口工单」回流给业务方补录文档——因为实测证明，**RAG 的价值上限首先取决于语料覆盖率与切分质量，修语料往往比换更大模型收益更高**。

---

## Q6：为什么自动指标 `grounding` 显示 RAG 增益 `+65.4%`，人工判分却反转成 `-0.250`？如何设计可信的 RAG 评测？

**核心结论**：`grounding_score()` 只计算答案与检索语料的汉字 2-gram 重合率——这是典型的**指标构造性偏差**：它天然奖励「照抄语料措辞」（哪怕答非所问），同时惩罚「正确拒答」（只回“资料不足”重合率为 0）。

**实测证据**：
- 实验② 3B 档：grounding `0.2766` vs `0.1672`（`+65.4%`），但人工判分 RAG `0.550` vs 裸 LLM `0.800`（`-0.250`）。
- 实验③ 四档：建立**拒答感知口径（口径③）**——将拒答拆分为「恰当拒答（语料确实无据，计满分）」与「过度保守拒答（语料可答却拒答，计 0）」，同时单独统计「越界正确（绕过检索靠预训练答对，对严格溯源型 RAG 属违规）」。结果清晰区分了 GLM-Z1-Flash（`0.900`，拒答准确率 2/2=100%）、GLM-4-Flash（`0.750`，6 次拒答中 2 次过度保守）、本地 3B（`0.500`）与 1.5B（`0.200`）。

**评测最佳实践**：检索层看 `hit@k / MRR`；生成层必须结合 **Faithfulness（忠实度/反虚构引用）+ Answer Correctness + 拒答精确率/召回率**，并用人工标注金标集校准 LLM-as-a-Judge，绝不单靠词面重合下结论。

---

## Q7：本地小模型（3B / 1.5B）与云端大模型（GLM-4-Flash / GLM-Z1-Flash）在 FDE 现场交付中如何权衡？

**实测四档对比（实验③，同 10 题同 RAG prompt，`temperature=0`）**：

| 档位 | TTFT 均值 | 端到端中位数 | 解码吞吐 | 峰值显存 | 拒答感知得分 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 本地 Qwen2.5-3B-AWQ-fp16 | **327.5 ms** | 5817.5 ms | 24.61 tok/s | 6080 MB | 0.500 |
| 本地 Qwen2.5-1.5B | **177.3 ms** | 6410.4 ms | 39.25 tok/s | 3097 MB | 0.200 |
| 云端 GLM-4-Flash-250414 | 784.7 ms | **1101.1 ms** | 43.44 tok/s | 0 MB | 0.750 |
| 云端 GLM-Z1-Flash | 743.8 ms | 9304.4 ms | **77.79 tok/s** | 0 MB | **0.900** |

**FDE 选型策略**：
- **数据严格不出域 / 断网内网场景**：选本地部署，且至少 3B 以上（1.5B 缺乏“忽略无关上下文”与“主动拒答”能力，实验③中 0 拒答、7/10 判错）。同时在预算内优先 8GB+ 独显或 INT4 原生推理引擎（如 vLLM / llama.cpp）。
- **公网可用 / 对复杂推理与拒答纪律要求高**：优先云端或混合路由（简单检索与高频问答走本地低 TTFT，复杂诊断与灰区校验路由云端），并实现如 [`api_llm.py`](../project2_qa_system/backend/api_llm.py) 中的**阶梯退避重试 + 推理模型自适应 `max_tokens` 翻倍**（避免思维链吃光 256 token 预算导致 `content` 为空）与思维链剥离（`strip_reasoning`）。

---

## Q8：为什么 `/api/qa` 喂给生成模型只用 `QA_CONTEXT_K=1`，但返回给前端 `sources` 却展示 `top_k=5`？

**核心结论**：**生成上下文条数**与**前端可核查展示条数**是两个不同目标，必须解耦（[`config.py`](../project2_qa_system/config.py#L44-L52)、[`main.py`](../project2_qa_system/backend/main.py#L199-L255)）。

- **实验⑤ 证据**：对 3B 模型，`k=1` 答案最聚焦（均值 `184 字`，比裸 LLM 短 56%、比 `k=5` 短 13%）、延迟最低；而对 1.5B 小模型，答案随 `k` 单调变长（`278 → 339 字`），多余块不仅不补充知识，反而放大语料噪声诱发错误迁移与虚构引用。
- **工程权衡**：我们在文档中如实指出——若以纯准确率为准，窄语料上 `k=0` 最高；在必须保留 RAG 溯源的前提下，`k=2` 准确率略高于 `k=1`（`0.600` vs `0.550`），保留 `k=1` 是聚焦度与延迟的权衡，且通过 `QA_CONTEXT_K` 环境变量一键可调。同时前端 `sources` 返回过滤过 OCR 乱码的 `top_k` 条，保证用户可自行核对原文出处。

---

## Q9：曾尝试过 `QA_PREFER_CHAPTER`（问答优先用讲义而非真题），为什么最后默认关闭了？

**核心结论**：这是典型的**「直觉合理但被实测证伪」**的案例（[`config.py`](../project2_qa_system/config.py#L54-L67)）。
- **初衷**：真题多为 OCR 题干片段，噪声大但词面重合高（如「因果稳定」真题 `0.618` > 讲义 `0.450`），直觉上优先取讲义应更稳。
- **实测反效果**：开启后，讲义按 200 字切块导致单块只含局部片段，「因果稳定」讲义最高分仅 `0.4497`，触发误拒答；「线性时不变」答案也出现公式退化。
- **工程纪律**：不删代码、保留为 `QA_PREFER_CHAPTER=0` 的可切换消融开关，并把失败数据直接写进配置注释，避免后续迭代重复踩坑。

---

## Q10：为什么 API 契约规定所有 `/api/*` 错误（含 422 / 404 / 405）统一返回 HTTP 200 + `{"error":{"code","message"}}`？怎么避免破坏静态资源托管？

**核心结论**：遵循已冻结的前后端接口契约，保障前端统一错误处理不炸 JSON 解析，同时严格隔离 `/api/*` 与静态文件路由（[`backend/main.py`](../project2_qa_system/backend/main.py#L43-L85)）。
- FastAPI 默认对 Pydantic 参数校验失败返回 `HTTP 422 {"detail": [...]}`，对不存在路径返回纯文本/HTML 404。
- 我们注册了 `RequestValidationError`、`StarletteHTTPException` 与全局 `Exception` 三个处理器统一封装为 `{"error": {"code", "message"}}`（HTTP 200）。
- **关键边界**：在 `on_http_error` 中显式判断 `if not request.url.path.startswith("/api")`，对前端静态资源缺失保持**真实 HTTP 404**，防止浏览器把 200 JSON 当成 `.js` / `.css` 加载。该边界已由 `test_contract.py` 24 例测试长期锁定。

---

## Q11：在无 GPU 的 CI 或客户演示环境，如何保证测试秒跑与服务不黑屏？

**核心结论**：通过 **`QA_BACKEND=extractive` 抽取兜底生成器 + ASGI `TestClient`** 实现零显存、零端口占用、全离线的快速回归（[`backend/llm.py`](../project2_qa_system/backend/llm.py#L194-L234)、[`tests/conftest.py`](../project2_qa_system/tests/conftest.py)）。
- `ExtractiveGenerator` 用显式边界标记 `<<<CONTEXT_BEGIN>>>` / `<<<CONTEXT_END>>>`（定义在 `prompt_utils.py`）截取检索正文，避免把 prompt 指令句误当答案输出；线上生成模型异常时也可作为降级兜底。
- 52 项默认单测（含 24 契约 + 17 检索 + 3 AWQ golden + 8 流水线）在纯 CPU 上 ~14 秒跑完；真实 3B 端到端冒烟标为 `@pytest.mark.slow`，默认跳过，需要时执行 `verify.ps1 -Slow` 单独验证。

---

## Q12：为什么选择用 `scripts/pyright-baseline.txt` 锁定 32 条既有类型错误，而不是直接关闭类型检查或一次性全改？

**核心结论**：采用工程界成熟的 **棘轮基线（Ratchet Baseline）** 策略——在不触碰稳定业务代码、不引入回归风险的前提下，立刻阻止新增任何类型债（[`scripts/verify.ps1`](../scripts/verify.ps1#L99-L180)、[`scripts/pyright-baseline.txt`](../scripts/pyright-baseline.txt)）。
- **原因拆解**：
  1. 既有 32 条错误集中在 `llm.py` / `retriever.py` 对 `chromadb` 与 `transformers` 第三方库动态返回值的 `Optional` 访问与私有导入提示；强行一次性大改稳定推理模块，风险高且无业务收益。
  2. 直接关闭 pyright 则会让后续所有新代码失去类型保护（如 `reportMissingImports` 失效）。
  3. `verify.ps1` 按 `相对路径|规则|数量` 与基线比对：**新增条目或计数上涨立即判 `FAIL`（exit 1）**；修掉旧债则报 `WARN` 提示运行 `-UpdateTypeBaseline` 收紧基线——**只许减不许增**。这在 FDE 接手客户存量系统时是非常实用的低风险治理模式。
