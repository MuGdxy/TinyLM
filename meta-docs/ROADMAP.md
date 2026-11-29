# TinyLM 课程路线图（Roadmap）

> 定位：**从具体到抽象、以 PyTorch + GPU 视角贯通大语言模型核心机制的渐进式实战路径**。
> 原则：每一步由学习者真实卡点驱动收敛后再进入下一步，不盲目摊大饼。

---

## 当前总览

| 章节 | 目录 | 核心目标 | 当前状态 |
|---|---|---|---|
| **Step 01** | `01-tiny-lm/` · `docs/01-tiny-lm/` | 用 740 参数微型 Transformer 打通端到端全局直觉（Embedding → RoPE → MHA → Residual/RMSNorm/FFN → LM Head → 交叉熵训练 → KV Cache） | ✅ **已收敛（v1 完结）** |
| **Step 02** | `02-bpe-tokenizer/` · `docs/02-bpe-tokenizer/` | 补齐 Step 01 缺失的第一环：从 256 UTF-8 字节手造 Byte-Level BPE 分词器，并打通 CPU 分词 → GPU `torch.long` 张量 | 🚧 **初版已上线，进入反馈打磨阶段** |
| **Step 03** | `03-end-to-end-lm/` · `docs/03-end-to-end-lm/` | 端到端完整闭环（HF Rust BPE + Step 01 `TinyLM` 的解耦 `train`/`infer` 工程）与逐行代码×公式精讲总复习 | ✅ **已上线** |
| **Step 04** | `04-roadmap/` · `docs/04-roadmap/` | 专题学习轻量路线总览：明确“一切专题从 Step 01–03 具体代码/张量出发”的延展思路，划出 5 条专题主线 | ✅ **已上线** |
| **Step 05** | `05-mha-gqa-mla/`（筹备中） | 首个正式专题：从 Step 01/03 的 `kv_cache` 出发，拆解 **MHA → GQA → MLA（DeepSeek 矩阵吸收）** 与注意力显存墙 | 🔥 **下一站** |
| **EXTRA #1（未编号专题）** | `extra-distillation/` · `docs/extra-distillation/` | 热点概念插播：直接复用 Step 01 的 **740 参数 TinyLM** 演示把任意大模型蒸馏进微型学生（暗知识、温度 $T$、黑盒/白盒/OPD、Google 云蒸馏服务与 GPU 显存账本） | ✅ **已上线** |
| **EXTRA #2（未编号专题）** | `extra-scaling-law/` · `docs/extra-scaling-law/` | Scaling Law 实战：不改 Step 01–03 核心架构，在 RTX 5090 中文童话语料上实测 `XS (0.56M) → S (2.95M) → M (11.4M) → L (29.1M) → L+ (3×数据 Chinchilla)` 智能涌现 | ✅ **已上线** |

---

## Step 01 已交付资产清单（收敛基线）

- **主教程**：`docs/01-tiny-lm/index.html`（含真实 JS 740 参数可训练模型 + 双头热力图 + Embedding 2D 投影 + KV Cache 逐拍演示 + 图 1~4 SVG 架构与维度流转图 + §6.5 740 参数全盘点）
- **PyTorch / GPU 代码**：`01-tiny-lm/tinylm_torch.py`（自动 CUDA/CPU + 显式 KV Cache 零误差校验）
- **6 篇独立延伸/互动页**（均配 `01-tiny-lm/notes/*.md`）：
  1. `hidden-dim.html` — 隐层维度 `d` 的选择与实验对比
  2. `pos-encoding.html` — 绝对位置表 `P[t]` 为何被 RoPE 取代
  3. `causal-mask.html` — 因果掩码、双向注意力、Diffusion LM 与 KV Cache
  4. `residual-mhc.html` — 为什么残差是简单加法 & DeepSeek mHC（`arXiv:2512.24880`）
  5. `ffn-primitive.html` — 🧪 **互动实验**：用 `W + b + SiLU` 拟合 NAND 与 XOR（回顾 MLP 教科书经典）
  6. `lm-head-linear.html` — 线性 `LM Head` 的 Softmax Bottleneck（`arXiv:1711.03953`）与工程妥协

---

## Step 02 待打磨方向（供后续迭代参考）

当前 `02-bpe-tokenizer` 已具备 UTF-8 字节透视器、可单步慢放的 Byte-Level BPE 沙盒、预分词开关、跨字 UTF-8 碎片检查与 PyTorch `nn.Embedding` 衔接。后续可根据阅读反馈补充：
- 真实工业界正则（GPT-4 `cl100k_base` / LLaMA 3 / DeepSeek-V3）逐段拆解与数字切分专项对照；
- Byte-Level BPE 与 `tiktoken` / SentencePiece（Unigram LM）的交互对比；
- 把 Step 02 训出的 BPE 直接接进 Step 01 的 `TinyLM` 跑一次真正的「原始中文字符串端到端训练」。

---

## Step 03+ 候选章节池（PyTorch + GPU 视角）

### A. 架构核心细节深挖
- **Step 03（推荐候选）**：**RoPE 旋转位置编码与长上下文外推**（复数/二维旋转可视化、远程衰减、YaRN / NTK 缩放，纯 PyTorch 实现）
- **Step 04**：**从 MHA → GQA → MLA（DeepSeek-V2）**：用真实 KV Cache 显存账本与矩阵吸收公式看懂为什么 MLA 省下 93.3% 显存
- **Step 05**：**SwiGLU 与 MoE 稀疏专家（DeepSeekMoE / Aux-Loss-Free）**：从密集 FFN 到细粒度 + 共享专家路由与负载均衡

### B. GPU 性能、显存与训练系统
- **FlashAttention 与 GPU Roofline（HBM vs SRAM）**：从 PyTorch `SDPA` 看 Online Softmax 如何把注意力从显存墙解放出来
- **混合精度（FP16 / BF16 / FP8）与优化器（AdamW / Muon）**：DeepSeek-V3 细粒度 FP8 量化与显存占用拆解
- **分布式并行与通信（DP / TP / PP / EP / DiLoCo）**：结合 Critical Batch Size 讲清多卡如何协同

### C. 后训练与推理对齐
- **SFT（Supervised Fine-Tuning，监督微调）与强化学习后训练（PPO → GRPO / DeepSeek-R1）**：为什么模仿语料学不会长思维链，GRPO 如何省掉 Critic 网络
