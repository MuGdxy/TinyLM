# Step 04：专题学习路线图（从 Step 01–03 生长出去的 LLM 全景地图）

完成 Step 01–03 后，我们已经拥有一台**从原始字符串训练到 KV Cache 推理**的完整缩微大语言模型闭环。从 Step 04 开始，正式进入**前沿专题学习阶段**。

## 核心延展原则

> **绝不凭空抛出悬浮概念——每一个专题，都必须锚定到 Step 01–03 的某几行具体代码、张量或公式，再把它放大到真实百亿/千亿模型与 GPU 硬件尺度。**

## 5 条专题主线（轻量总览，随学习进度持续填充）

| 主线 | 从 Step 01–03 的哪个具体锚点长出去 | 代表专题（首次出现均附全称） | 当前状态 |
|---|---|---|---|
| **A. 注意力与显存墙** | Step 01/03 的 `kv_cache`、`n_heads`、`scores (B,H,L,L)`、`RoPE start_pos` | **Step 05（首个专题）：MHA（Multi-Head Attention，多头注意力）→ GQA（Grouped-Query Attention，分组查询注意力）→ MLA（Multi-head Latent Attention，多头潜在注意力）**；FlashAttention；RoPE 长上下文外推 | 🔥 **Step 05 即将启动** |
| **B. 容量扩展与架构进化** | Step 01 的 2 层密集 FFN（Feed-Forward Network，前馈网络）、残差加法、Step 03 词表占比 70.9% 的 `tok_emb/lm_head` | SwiGLU → **MoE（Mixture of Experts，混合专家）**、Weight Tying（权重绑定）、Scaling Laws（缩放定律） | 🔜 规划中 |
| **C. 训练系统与数值精度** | Step 03 的 FP32 `AdamW`、`loss.backward()`、单卡 Batch | 显存账本（权重/梯度/优化器/激活值）、BF16 / FP8 混合精度、分布式并行（DP/TP/PP/EP） | 🔜 规划中 |
| **D. 推理系统与解码工程** | Step 03 的 `Prefill → Decode` 两幕戏、`sample_next_token` | GPU Roofline（算力墙 vs 带宽墙）、vLLM PagedAttention、投机解码（Speculative Decoding）、量化 | 🔜 规划中 |
| **E. 后训练与能力对齐** | Step 03 的基座续写 + `ignore_index` 掩码 Loss + EXTRA 蒸馏 | **SFT（Supervised Fine-Tuning，监督微调）**、DPO（Direct Preference Optimization，直接偏好优化）→ **GRPO（Group Relative Policy Optimization，组相对策略优化 / DeepSeek-R1）**、**模型蒸馏** | ✅ 模型蒸馏（EXTRA）已上线 |

## 网页入口

- 专题路线总览页：[`../docs/04-roadmap/index.html`](../docs/04-roadmap/index.html)
