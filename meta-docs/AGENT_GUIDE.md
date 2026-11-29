# Agent 教程生成指南（TinyLM 铁律与避坑手册）

> 本文档总结自 Step 01 反复打磨收敛与 Step 02 启动的真实共创经验。后续生成或修改任何章节时，请严格遵守以下规范。

---

## 1. 第一原则：始终坚持「PyTorch + GPU 张量视角」

- **禁止提供 NumPy 实现**：不再编写纯 NumPy 版教学代码，也不在 `pyproject.toml` 中引入 `numpy` 依赖。
- **统一用 PyTorch（`torch.Tensor`）表达运算**：
  - 所有张量均按真实 GPU 批量形状书写，例如 `(B, L, D)`、`(B, H, L, d_h)`；
  - 代码默认自动适配 `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`；
  - 讲解概念时优先从 **GPU 执行与显存视角** 切入（例如：为什么把多头拼成大矩阵做单次 GEMM、为什么零拷贝 `view/reshape` 不额外花算力、为什么 Tokenizer 留在 CPU 用 Rust 预处理再 `pin_memory` 异步拷入 GPU、为什么 KV Cache 和大词表 `LM Head` 会撞上显存/带宽墙）。

---

## 2. 教学写作哲学：具体 → 抽象，直觉先行

1. **先给具体画面，再给抽象公式**：
   - 先用极小规模的具体例子（如 12 词 4 句、2 维 NAND/XOR、6 个字的小猫语料）走通直觉，再推导出一般公式与工业界千亿参数对照。
2. **每个核心公式都要回答「直觉从哪来」与「为什么不能省」**：
   - 例：讲 `Q/K/V` 要讲清两次解耦（`Q≠K` 解决非对称检索，`K≠V` 分离索引标签与搬运内容）；
   - 例：讲 `SiLU(u W_1 + b_1) W_2 + b_2` 要讲清 `SiLU` 是**单元素操作**、为什么不能只套 `SiLU`，以及 `W, b + SiLU` 如何构成最小**计算原语**；
   - 例：讲交叉熵必须从**条件概率链式法则 → 连乘变 `-\log` 连加（惊讶度）→ One-Hot 交叉熵与 `H(P_data) + D_KL`** 推导，并交代清楚「推理时不用交叉熵」。
3. **不提前剧透未定义概念**：
   - 例如在讲位置编码（RoPE）之前，不要提前抛出还没介绍的 `Q/K`；应先讲清楚旋转操作本身，等到注意力章节再桥接“实际旋转的是 `q_t, k_s`”。
4. **诚实标注「工程妥协」，深度分支外置为延伸页**：
   - 当某个架构选择并非理论最优而是工程权衡（如纯线性 `LM Head` 与 Softmax Bottleneck、简单残差加法与 DeepSeek mHC），必须在主文点破并用 1～2 行轻引导链接到独立延伸页 `docs/<step>/<topic>.html`（配 `01-tiny-lm/notes/<topic>.md`），保持主线阅读流畅不臃肿。
5. **概念解释善用三层渐进**：
   - 遇到容易在“直觉 vs 实现”之间断层的模块（如多头注意力 MHA），采用 **函数视角（单头逻辑）→ 张量视角（形状堆叠）→ 矩阵视角（GPU 一次大 GEMM + 零拷贝切分）** 三层展开，并配 **SVG 端到端维度流转图**。

---

## 3. 数学符号与文本一致性规范

- **统一 0-based 索引**：序列位置 `t ∈ {0, 1, ..., L-1}`、词表编号 `0..V-1`，全站文章、SVG 图表与代码保持 100% 一致。
- **首现缩写必须中英全称展开**：如大语言模型（Large Language Model, LLM）、前馈网络（Feed-Forward Network, FFN）、多头注意力（Multi-Head Attention, MHA）、旋转位置编码（Rotary Position Embedding, RoPE）、键值缓存（Key-Value Cache, KV Cache）、未登录词（Out-Of-Vocabulary, OOV）等。
- **核心张量与中英文术语统一对照（仅存元文档，勿在入门正文开头堆表）**：
  - **教学展示原则**：结构化术语对照表只放在本元文档里供作者与 Agent 对齐，**不要在 Step 01 等入门章节开头提前放出**（会徒增阅读压力）；只在正文中某个中文叫法**首次出现**时，自然括注对应的标准英文术语即可。

  | 符号 | 中文习惯叫法 | 论文 / 工程标准英文 | 常见代码命名 |
  |---|---|---|---|
  | `x_t` | 词嵌入 / 词向量（静态） | **Token Embedding**（层间加工后称 **Hidden State**） | `x`, `embed_tokens`, `hidden_states` |
  | `q_t` / `Q` | 查询向量 / 查询矩阵 | **Query Vector** / **Queries** | `q` |
  | `k_s` / `K` | 键向量 / 键矩阵 | **Key Vector** / **Keys** | `k` |
  | `v_s` / `V` | 值向量 / 值矩阵 | **Value Vector** / **Values** | `v` |
  | `W_Q, W_K, W_V` | `Q/K/V` 投影矩阵 | **Query / Key / Value Projection** | `q_proj`, `k_proj`, `v_proj` |
  | `q_t · k_s / √d` | 注意力打分 | **Attention Score** / **Attention Logit** | `scores`, `attn_logits` |
  | `a_{t,s}` / `A` | 注意力权重 / 注意力矩阵 | **Attention Weight** / **Attention Map** | `attn_weights`, `attn_probs` |
  | `c_t` | 上下文向量（过 `W_O` 前） | **Context Vector** | `attn_output` (pre-proj) |
  | `W_O` | 输出投影矩阵 | **Output Projection** | `o_proj` |
  | `o_t = c_t W_O` | 注意力输出 | **Attention Output** | `attn_out` |
  | `h_t` | 隐藏状态（层输出） | **Hidden State** / **Contextual Representation** | `hidden_states`, `h` |
- **每页必备「符号速查卡（Symbol Legend）」**：每个 Step 与 Extra 教程页开头（§01 之前）都应配一张紧凑的**本页字母符号速查卡**，用 1 句话 + 本页具体数值简短交代 `B / L / V / D / H / d_h / d_ff / N / C` 等高频字母含义，帮助读者跨章反复强化记忆；若同一页同时涉及架构张量与 Scaling Law 等双语境（例如 `D` 既可指 `d_model` 也可指训练 Token 数，`L` 既可指序列长度也可指 Loss / 层数），必须显式注明防混。
- **符号零歧义、零撞车**：
  - 位置下标：`t` 表示当前查询位置（target），`s` 表示被关注的历史位置（source，`s ≤ t`）；
  - 残差阶段：用上标区分阶段（`x_t` → `x_t^(1)` → `h_t = x_t^(2)`），绝不与位置下标混用；
  - 区分中间量与最终量：如多头注意力中明确区分过 `W_O` 之前的单头上下文 `c_t^(h) / C_h` 与过 `W_O` 之后的最终输出 `o_t / O`。
- **代码杜绝 Magic Number**：使用 `WORD2ID`、`encode()`、`decode()`、`EOS_ID` 等可读映射，不在演示语料里裸写硬编码整数列表。

---

## 4. 网页交互、视觉与工程规范

- **源码 / 产物分离与零外网 CDN 依赖（离线秒开）**：
  - **所有网页修改一律编辑 `docs-src/`**（原生 `$...$` / `$$...$$` LaTeX、分节 `<include>`、短组件 `<paper>`/`<note>`/`<callout>`），**禁止手改编译后的 `docs/**/*.html`**；详细用法见 [`DOCS_BUILD_GUIDE.md`](DOCS_BUILD_GUIDE.md)。
  - 每次编辑后运行 `node scripts/build-docs.mjs`（约 130 ms），脚本自动用仓库本地 `docs/vendor/katex/katex.min.js` 将公式静态预渲染至 `docs/`，页面只引用 `../vendor/katex/katex.min.css`，并自动完成 KaTeX 零错误、内嵌 JS 语法（`new Function`）与站内链接体检。
- **交互实验必须「真跑真实算法」**：
  - 禁止录屏式假动画；浏览器 JS 实现应与对应 `*.py` 算法逻辑一致（可单步慢放、可改输入、可实时观察张量/概率/热力图变化）。
- **SVG 维度流转图配色约定**：
  - 紫色卡片：形状改变（投影 / 升维 / 降维 / 拼接）；
  - 绿色卡片：形状不变（归一化 / 激活 / Softmax）；
  - 蓝色卡片/虚线：残差直连主干（Residual Stream）；
  - 橙/琥珀色卡片：预分词 / 控制边界提示。
- **严谨验证清单（每次提交前必做）**：
  1. 校验修改过的 HTML 内嵌 `<script>` 的 JS 语法（`new Function(...)`）；
  2. 运行对应章节所有 Python 脚本（`uv run python ...`）确保零报错、断言全通过；
  3. 引用外部论文必须核验真实 arXiv ID 或 DOI，**禁止凭记忆编造链接**；
  4. 同步静态站 `docs/`，更新 `docs/index.html`、`README.md` 与 `papers/reading-list.md` 保持全站导航一致；
  5. 注意 Windows 环境下保持原文件换行风格一致，避免无谓的整文件 diff。
