# TinyLM — 最直观的大语言模型（LLM）入门路径

> **本仓库不是一本“大而全”的 LLM 百科全书。**
> 我们的目标只有一个：**找到一条从具体到抽象、最容易感知的最小路径**，让你亲手摸清每一个核心概念（词表、Embedding、Q/K/V、多头注意力、FFN、反向传播、KV Cache、缩放与后训练）到底在算什么，然后再顺畅地去读前沿论文。
>
> 这是一个**学习者共创库**——每推进一个阶段，我们会根据真实的卡点与反馈持续打磨、修正和补充下一步内容。

---

## 🎯 三位一体的学习方式

每一个学习步骤都围绕同一套最小例子，配套提供三样东西：

1. **交互式 HTML 教程（`docs/`）**：浏览器直接打开，在页面里点按钮真跑模型、看热力图与概率变化（零外网 CDN 依赖，内置本地 KaTeX 公式渲染）。
2. **极简 PyTorch / GPU 代码（`01-tiny-lm/` 等）**：使用 [`uv`](https://docs.astral.sh/uv/) 管理环境，统一站在 **PyTorch 张量与 GPU 并行视角**编写（无 NumPy CPU 实现），每行代码都标注张量形状 `(B, L, D)`，与网页实验 100% 对应。
3. **高杠杆论文索引（`papers/reading-list.md`）**：不堆书单，只放“学完当前这一步就能立刻看懂”的经典与前沿论文直链（Transformer、RoPE、FlashAttention、DeepSeek-V2 / V3 / R1 / V4 等）。

---

## 🗺️ 学习路线（逐步迭代中）

| 步骤 | 主题 | 解决的核心困惑 | 交互式网页 | 代码目录 | 状态 |
|---|---|---|---|---|---|
| **Step 01** | **手造微型语言模型（TinyLM）** | 什么是词表、分词、Embedding、位置编码、Q/K/V、多头注意力分工、Causal Mask、FFN、交叉熵香农熵下界、Prefill/Decode 与 KV Cache？ | [在线交互教程](https://mugdxy.github.io/TinyLM/01-tiny-lm/)（[`docs/01-tiny-lm/index.html`](docs/01-tiny-lm/index.html)） | [`01-tiny-lm/`](01-tiny-lm/) | ✅ 已上线 |
| **EXTRA · 接续 01** | **模型蒸馏（Model Distillation）** | 为什么 Google 在推模型蒸馏服务？直接复用 Step 01 的 **740 参数 TinyLM** 把任意大模型蒸进来！暗知识、温度 $T$、黑盒/白盒/OPD 与 GPU 显存账本 | [在线交互教程](https://mugdxy.github.io/TinyLM/extra-distillation/)（[`docs/extra-distillation/index.html`](docs/extra-distillation/index.html)） | [`extra-distillation/`](extra-distillation/) | ✅ 已上线 |
| **Step 02** | **手造 Byte-Level BPE 分词器** | 为什么不能按词或按字节切？UTF-8 256 字节如何零 OOV 迭代合并成子词？预分词正则、Merge Rank 编码与流式乱码 `` 怎么来的？ | [在线交互教程](https://mugdxy.github.io/TinyLM/02-bpe-tokenizer/)（[`docs/02-bpe-tokenizer/index.html`](docs/02-bpe-tokenizer/index.html)） | [`02-bpe-tokenizer/`](02-bpe-tokenizer/) | ✅ 已上线 |
| **Step 03** | **端到端完整闭环（HF BPE + TinyLM 代码×公式精讲）** | 如何把 Rust BPE 与 Step 01 `TinyLM` 真正接成解耦的 `train`（三件套落盘）+ `infer`（Prefill/KV Cache 流式解码）？逐行对照源码、公式与张量形状总复习 Step 01/02！ | [在线代码精讲](https://mugdxy.github.io/TinyLM/03-end-to-end-lm/)（[`docs/03-end-to-end-lm/index.html`](docs/03-end-to-end-lm/index.html)） | [`03-end-to-end-lm/`](03-end-to-end-lm/) | ✅ 已上线 |
| **EXTRA · 接续 03** | **Scaling Law 实战（RTX 5090 中文故事涌现）** | 不改 Step 01–03 核心架构，只做 4 处扩展并在 35 万篇中文童话上验证 Chinchilla 3× 数据定律，看 0.56M → 29.1M 模型如何涌现讲故事能力！ | [在线交互教程](https://mugdxy.github.io/TinyLM/extra-scaling-law/)（[`docs/extra-scaling-law/index.html`](docs/extra-scaling-law/index.html)） | [`extra-scaling-law/`](extra-scaling-law/) | ✅ 已上线 |
| **Step 04** | **专题学习路线图（轻量总览）** | 明确“一切专题必须从 Step 01–03 的代码/张量出发”的延展原则，划出 5 条前沿主线（注意力/架构/训练/推理/后训练） | [在线路线总览](https://mugdxy.github.io/TinyLM/04-roadmap/)（[`docs/04-roadmap/index.html`](docs/04-roadmap/index.html)） | [`04-roadmap/`](04-roadmap/) | ✅ 已上线 |
| **Step 05** | **MHA → GQA → MLA 与注意力显存墙** | 从 Step 01/03 的 `kv_cache` 出发，改写注意力层对比 MHA / GQA / DeepSeek MLA（低秩压缩与矩阵吸收） | — | — | 🔥 下一站 |

> 欢迎直接提 Issue / 修改笔记，把“哪里突然变抽象了”“哪个概念还需要更具体的例子”记录下来，持续打磨这条路径。

---

## 🚀 快速开始

### 1. 打开交互式网页（推荐第一步先看网页建立直觉！）

直接在线访问 **GitHub Pages**：
- 🌐 学习总入口：[https://mugdxy.github.io/TinyLM/](https://mugdxy.github.io/TinyLM/)
- 🧪 Step 01 手造 TinyLM 交互教程：[https://mugdxy.github.io/TinyLM/01-tiny-lm/](https://mugdxy.github.io/TinyLM/01-tiny-lm/)
- ✨ EXTRA · 接续 01 · 模型蒸馏：[https://mugdxy.github.io/TinyLM/extra-distillation/](https://mugdxy.github.io/TinyLM/extra-distillation/)
- 🧩 Step 02 手造 Byte-Level BPE 分词器：[https://mugdxy.github.io/TinyLM/02-bpe-tokenizer/](https://mugdxy.github.io/TinyLM/02-bpe-tokenizer/)
- 📘 Step 03 代码×公式精讲（HF BPE + TinyLM 端到端闭环）：[https://mugdxy.github.io/TinyLM/03-end-to-end-lm/](https://mugdxy.github.io/TinyLM/03-end-to-end-lm/)
- 📈 EXTRA · 接续 03 · Scaling Law 中文故事实战：[https://mugdxy.github.io/TinyLM/extra-scaling-law/](https://mugdxy.github.io/TinyLM/extra-scaling-law/)
- 🗺️ Step 04 专题学习路线图（轻量总览）：[https://mugdxy.github.io/TinyLM/04-roadmap/](https://mugdxy.github.io/TinyLM/04-roadmap/)

也可以用 Python 启动本地静态服务离线阅读：

```bash
uv run python -m http.server 8000 --directory docs
```

然后在浏览器访问：
- 学习总入口：`http://127.0.0.1:8000/`
- Step 01 手造 TinyLM 交互教程：`http://127.0.0.1:8000/01-tiny-lm/`

### 2. 运行 PyTorch / GPU 代码（使用 `uv`）

```bash
# 同步依赖（首次运行自动创建 .venv 并安装 PyTorch）
uv sync

# Step 01：极简 PyTorch / GPU 版 TinyLM（完整张量形状注释 + 显式 KV Cache 的 Prefill/Decode 演示）
uv run python 01-tiny-lm/tinylm_torch.py

# Step 02：Byte-Level BPE 分词器（手写原理版 + HuggingFace tokenizers Rust 工业实战版）
uv run python 02-bpe-tokenizer/bpe_tokenizer.py
uv run python 02-bpe-tokenizer/hf_tokenizer_demo.py

# Step 03：端到端完整闭环（HF Rust BPE + Step 01 TinyLM，支持 train / infer / demo）
uv run python 03-end-to-end-lm/e2e_tinylm.py demo
uv run python 03-end-to-end-lm/e2e_tinylm.py infer --prompt "小猫喜欢吃" --verify-kv-cache

# EXTRA #1：复用 Step 01 的 740 参数 TinyLM 做模型蒸馏（配置 TEACHER_API_KEY 可实时连任意真实大模型）
uv run python extra-distillation/distill_torch.py

# EXTRA #2：Scaling Law 中文故事实战（RTX 5090 BF16 + SDPA，一键对比 XS/S/M/L/L+）
uv run python extra-scaling-law/scaling_tinylm.py run-all
uv run python extra-scaling-law/scaling_tinylm.py infer --size L_3X --prompt "从前，有一只小猫，它特别喜欢吃鱼。"
```

---

## 📚 配套论文地图

见 [`papers/reading-list.md`](papers/reading-list.md) —— 按“学完哪一步就能看懂哪一篇”组织，每篇附 arXiv 原文直链与一句核心问题导读。

## 📁 仓库结构

```text
TinyLM/
├── README.md                 # 仓库总览与快速开始
├── pyproject.toml            # uv 项目与依赖配置
├── docs/                     # 交互式 HTML 教程（已发布至 GitHub Pages）
│   ├── .nojekyll             # 跳过 Jekyll，直接静态托管
│   ├── index.html            # 学习路线首页
│   ├── vendor/katex/         # 本地 KaTeX 0.16.11（离线秒渲染公式）
│   └── 01-tiny-lm/
│       ├── index.html        # Step 01：740 参数 TinyLM 交互实战教程（含 RoPE）
│       ├── hidden-dim.html   # 延伸笔记：隐层维度 d 的选择
│       ├── pos-encoding.html # 延伸笔记：绝对位置表 P[t] 为何被 RoPE 取代
│       ├── causal-mask.html  # 延伸笔记：因果掩码 vs 双向注意力与 KV Cache
│       ├── residual-mhc.html # 延伸笔记：为什么残差是简单加法 & DeepSeek mHC
│       ├── ffn-primitive.html # 互动实验：用 W + b + SiLU 拟合 NAND 与 XOR
│       └── lm-head-linear.html # 延伸笔记：线性 LM Head 的理论瓶颈与工程妥协
│   └── 02-bpe-tokenizer/
│       └── index.html        # Step 02：从零手造 Byte-Level BPE 分词器交互教程
│   └── 03-end-to-end-lm/
│       └── index.html        # Step 03：代码×公式精讲（HF BPE + TinyLM 端到端闭环 + 5 步走查器）
│   └── extra-distillation/
│       └── index.html        # EXTRA #1：模型蒸馏 + 740 参数 TinyLM 蒸馏实验室
│   └── extra-scaling-law/
│       └── index.html        # EXTRA #2：Scaling Law 实战（RTX 5090 中文故事曲线 + 五档故事对比器）
├── 01-tiny-lm/               # Step 01 PyTorch / GPU 极简代码实现
│   ├── README.md             # 本步导读与运行说明
│   └── tinylm_torch.py       # 极简 PyTorch 实现 + 显式 KV Cache 推理
├── 02-bpe-tokenizer/         # Step 02 分词器与 PyTorch 衔接实现
│   ├── README.md             # 本步导读与运行说明
│   ├── bpe_tokenizer.py      # 手写原理版 Byte-Level BPE + PyTorch Embedding 衔接
│   └── hf_tokenizer_demo.py  # 工业库版：HuggingFace tokenizers (Rust) 实战脚本
├── 03-end-to-end-lm/         # Step 03 端到端闭环：HF Rust BPE + Step 01 TinyLM
│   ├── README.md             # 本步导读与 train/infer 运行说明
│   └── e2e_tinylm.py         # 解耦 train（落盘三件套）+ infer（Prefill/KV Cache 流式推理）
├── extra-distillation/       # EXTRA #1：复用 Step 01 的 740 参数 TinyLM 跑模型蒸馏
│   ├── README.md             # 专题导读与对接真实大模型 API 说明
│   └── distill_torch.py      # 序列级黑盒 KD + 软标签 Logit KD + 128k 词表 GPU 显存账本
├── extra-scaling-law/        # EXTRA #2：Scaling Law 实战（不改架构，放大到 29M 中文故事小模型）
│   ├── README.md             # 专题导读与 RTX 5090 复现命令
│   ├── scaling_tinylm.py     # PyTorch CUDA BF16 + SDPA + Weight Tying + Sequence Packing 训练与续写
│   └── scaling_results.json  # RTX 5090 实测五档曲线与中文故事生成快照
├── meta-docs/                # 面向 Agent 与协作者的元文档（生成规范 / 路线图 / 复盘）
│   ├── README.md             # 元文档索引
│   ├── AGENT_GUIDE.md        # 教程写作铁律、PyTorch/GPU 视角与验证清单
│   ├── ROADMAP.md            # 渐进式课程总路线图与候选章节池
│   └── SESSION_SUMMARY.md    # 阶段性迭代复盘与核心共识记录
└── papers/
    └── reading-list.md       # 按学习步骤挂接的精选论文直链
```
