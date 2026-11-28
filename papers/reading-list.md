# 精选论文地图（按学习步骤挂接）

> 不追求收录几百篇论文，只精选**最能打通直觉、每读一篇都能解锁一大块认知**的节点论文。每一篇都标明了“在学完哪个步骤之后读最顺畅”。

---

## 挂接在 Step 01（TinyLM 基础架构）之后

学完 `01-tiny-lm`，你已经亲手摸过词表、Embedding、位置编码、多头注意力、Causal Mask、RMSNorm、FFN、交叉熵和 KV Cache。此时以下 5 篇基础论文你已经能直接读懂核心公式：

| 论文 | 年份 | 一句话核心问题 | 原文链接 |
|---|---|---|---|
| **Attention Is All You Need** | 2017 | 提出自注意力与多头注意力（MHA），用并行矩阵乘取代 RNN 循环 | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| **Root Mean Square Layer Normalization (RMSNorm)** | 2019 | 去掉 LayerNorm 的均值中心化，只按均方根缩放，更快且效果持平 | [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) |
| **GLU Variants Improve Transformer (SwiGLU)** | 2020 | 在 FFN 里引入门控双分支结构（SwiGLU），成为 Llama / DeepSeek 标配 | [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) |
| **RoFormer (RoPE 旋转位置编码)** | 2021 | 用二维旋转把绝对位置变成点积中的相对夹角，支持长上下文外推 | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) |
| **FlashAttention** | 2022 | 用 GPU 片上 SRAM 分块 + Online Softmax 避免把 $L \times L$ 注意力矩阵写回显存 | [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) |

### 延伸：批量大小（Batch Size）与优化策略

| 论文 | 年份 | 对应直觉与核心结论 | 原文链接 |
|---|---|---|---|
| **An Empirical Model of Large-Batch Training** (OpenAI) | 2018 | 提出梯度噪声尺度与**临界批量（Critical Batch Size）**，解释为何 Full-Batch 在临界点后纯属浪费算力 | [arXiv:1812.06162](https://arxiv.org/abs/1812.06162) |
| **On Large-Batch Training: Generalization Gap and Sharp Minima** | 2017 | 解释过大批量为何容易落入“尖锐极小值”，适度小批量噪声反而助于泛化 | [arXiv:1609.04836](https://arxiv.org/abs/1609.04836) |
| **Don't Decay the Learning Rate, Increase the Batch Size** | 2018 | 从窄到宽的 **Batch Size Warmup** 理论依据（DeepSeek-V3 实战同样采用） | [arXiv:1711.00489](https://arxiv.org/abs/1711.00489) |
| **Local SGD** (Stich) & **DiLoCo** (DeepMind) | 2019 / 2023 | **深广交替**的分布式落地：各节点本地连走几十~几百步，再跨机房同步平均权重 | [arXiv:1805.09767](https://arxiv.org/abs/1805.09767) / [arXiv:2311.08105](https://arxiv.org/abs/2311.08105) |
| **EWC (Catastrophic Forgetting)** & **PPO** | 2017 | 解释“单批死磕”为何触发灾难性遗忘；以及 RL 中如何靠 Clip 保护对单批采样受控多走几步 | [PNAS 2017](https://doi.org/10.1073/pnas.1611835114) / [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |

---

## 挂接在 Step 02（Byte-Level BPE 分词器）之后

学完 `02-bpe-tokenizer`，你已经亲手从 256 个 UTF-8 字节训出了自己的 BPE 分词器并验证了 0 OOV 无损往返。以下 3 篇论文覆盖了现代子词分词的两大流派（BPE vs Unigram LM / SentencePiece）：

| 论文 | 年份 | 一句话核心问题 | 原文链接 |
|---|---|---|---|
| **Neural Machine Translation of Rare Words with Subword Units (BPE)** | 2016 | 首次把数据压缩算法 BPE 引入 NLP，用子词合并破解生僻词与 OOV 难题 | [arXiv:1508.07909](https://arxiv.org/abs/1508.07909) |
| **Subword Regularization (Unigram LM)** | 2018 | 提出自顶向下按概率裁剪词表的 Unigram LM 分词算法，与 BPE 形成两大主流路线 | [arXiv:1804.10959](https://arxiv.org/abs/1804.10959) |
| **SentencePiece** | 2018 | 端到端、语言无关的通用分词与反分词框架，原生支持把空格当普通符号处理 | [arXiv:1808.06226](https://arxiv.org/abs/1808.06226) |

---

## 挂接在 EXTRA 专题（模型蒸馏 / Model Distillation）之后

学完 `extra-distillation`，你已经理解温度 $T$ 与暗知识（Dark Knowledge）、黑盒序列级蒸馏与白盒 Logit 蒸馏的区别、在策略蒸馏（OPD/GKD）以及 128k 词表下的 GPU 显存账本。以下 5 篇论文构成蒸馏方向的完整主干：

| 论文 / 官方资料 | 年份 | 一句话核心问题 | 原文链接 |
|---|---|---|---|
| **Distilling the Knowledge in a Neural Network** (Hinton, Vinyals, Dean) | 2015 | 知识蒸馏开山之作：提出温度 $T$、软标签「暗知识」与 $T^2 \cdot D_{\text{KL}}$ 损失 | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) |
| **Sequence-Level Knowledge Distillation** (Kim & Rush) | 2016 | 序列级黑盒蒸馏奠基作：只用老师生成的完整序列训练学生，打破跨词表壁垒 | [arXiv:1606.07947](https://arxiv.org/abs/1606.07947) |
| **On-Policy Distillation of Language Models (GKD)** (Google DeepMind) | 2024 | 提出在策略蒸馏：让学生自己先生成、老师在学生轨迹上逐词纠偏，消除暴露偏差 | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) |
| **Gemma 2: Improving Open Language Models** | 2024 | 现代开源小模型白盒 Logit 蒸馏典范：用大老师软分布训出越级表现的 2B / 9B 小模型 | [arXiv:2408.00118](https://arxiv.org/abs/2408.00118) |
| **DeepSeek-R1**（第 3 章蒸馏实验） | 2025 | 80 万条 671B 思维链序列级蒸馏进 Qwen2.5-32B，AIME 2024 从直跑 RL 的 47.0% 跃升至 72.6% | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |

---

## 从 TinyLM 放大到前沿：DeepSeek 核心演进线

当你问“把 TinyLM 放大 10 亿倍到千亿/万亿参数、百万上下文时会撞上什么物理墙？”——下面这条线就是最干净的现代大模型工程答案：

| 放大后撞上的墙 | 对应论文 | 核心破局一句话 | 原文链接 |
|---|---|---|---|
| 多头 KV Cache 撑爆显存与带宽 | **DeepSeek-V2 (MLA)** (2024.05) | 把所有头的 $K, V$ 联合低秩压缩 + 矩阵吸收，省下 93.3% KV Cache | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) |
| 单个密集 FFN 参数量与算力不可兼得 | **DeepSeekMoE** (2024.01) & **Aux-Loss-Free** (2024.08) | 细粒度+共享专家稀疏激活；用动态偏置取代辅助损失做负载均衡 | [arXiv:2401.06066](https://arxiv.org/abs/2401.06066) / [arXiv:2408.15664](https://arxiv.org/abs/2408.15664) |
| 千卡集群低精度训练与通信气泡 | **DeepSeek-V3** (2024.12) & **ISCA'25 硬件反思** (2025.05) | FP8 细粒度量化（绕开 FP22 截断）、DualPipe 双向流水线、DeepEP | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) / [arXiv:2505.09343](https://arxiv.org/abs/2505.09343) |
| 模仿人类语料学不会长链条深度推理 | **DeepSeek-R1** (2025.01) | 用纯强化学习（GRPO，省去 Critic 网络）激发长思维链自我反思 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| 残差流拓宽不稳定 & 静态知识查表 | **mHC** (2025.12) & **Engram** (2026.01) | Birkhoff 双随机矩阵流形约束残差混合；引入 $O(1)$ 条件记忆新稀疏轴 | [arXiv:2512.24880](https://arxiv.org/abs/2512.24880) / [arXiv:2601.07372](https://arxiv.org/abs/2601.07372) |
| 百万上下文、FP4 训练与多专家整合 | **DeepSeek-V3.2** (2025.12) & **DeepSeek-V4** (2026.06) | DSA/CSA 稀疏注意力、Muon 谱范数优化器、MXFP4 量化与全词表 OPD 蒸馏 | [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) / [arXiv:2606.19348](https://arxiv.org/abs/2606.19348) |

---

*随着后续 Step 02、Step 03… 的加入，本清单会按步骤同步扩展。*
