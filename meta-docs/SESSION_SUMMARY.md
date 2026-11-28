# 迭代复盘与核心共识总结（2026-11-28）

本文记录 Step 01 收敛与 Step 02 启动过程中通过真实共创达成的关键结论，供后续 Agent 快速恢复上下文。

---

## 1. Step 01（`01-tiny-lm`）收敛历程中的关键升级

1. **符号与直觉彻底去歧义**：
   - 统一 0-based 下标、首现缩写全称展开、显式定义未旋转词向量 `x_t ∈ ℝ^8` 及位置下标 `t`（查询）与 `s`（历史，`s ≤ t`）；
   - 将绝对位置表全面升级为现代 **RoPE**（总参数 740），并在 §2.2 剥离提前剧透的 `Q/K`，等到 §03 再桥接；
   - 补齐 `Q/K/V` 两次解耦直觉、`W_O` 全稠密按行分块“读-写”闭环、以及 pre-`W_O` 上下文 `c_t^(h)` 与 post-`W_O` 输出 `o_t` 的区分；
   - 用上标 `x_t^(1), h_t = x_t^(2)` 区分残差阶段，新增 **图 3（MHA 维度流）** 与 **图 4（FFN + 残差 + 输出头维度流）** 两张 SVG 全流程张量图；
   - 新增 **§6.5「开训前盘点：哪 740 个数是我们要训练的参数？」**，划清可学习参数 vs 非训练常量/临时激活。
2. **四个高杠杆延伸专题落地**：
   - **因果掩码**（`causal-mask.html`）：德语格标记/语序直觉 + 链式法则 + BERT/PrefixLM/DecoderOnly/Diffusion 对比 + KV Cache；
   - **残差加法与 DeepSeek mHC**（`residual-mhc.html`）：恒含单位阵梯度防爆炸/消失 + Birkhoff 双随机流形约束；
   - **SiLU 单元素操作与计算原语**（§05 卡片 + `ffn-primitive.html`）：讲清为何不能只套 `SiLU`，并用交互式 `W + b + SiLU` 拟合 NAND / XOR 复现 Goodfellow 第 6.1 节空间折叠；
   - **线性 LM Head 工程妥协**（§06 轻注 + `lm-head-linear.html`）：阐明 Softmax Bottleneck（ICLR 2018）理论天花板与 128k 词表下的显存/算力/Weight Tying 工程权衡。
3. **交叉熵与批量训练策略补完（§6.2）**：
   - 从**条件概率链式法则**出发三步推到交叉熵，讲清「训练/评测用交叉熵，推理时直接退场」与 `Softmax + CE` 合并梯度 `\hat{p}_t - q_t`；
   - 结合 PyTorch `B=4, L=5 -> (20, 12)` 讲清 Batch Loss 计算与梯度累积，并对比「深度优先（灾难性遗忘 / PPO Clip 多步）vs 广度优先（Critical Batch Size / Sharp Minima）vs 黄金折中（Mini-Batch / Batch Size Warmup / Local SGD & DiLoCo）」，全部核验并挂接原始论文。

---

## 2. Step 02（`02-bpe-tokenizer`）启动与已交付内容

- 补齐 Step 01 缺失的分词器环节，上线 `docs/02-bpe-tokenizer/index.html` 与 `02-bpe-tokenizer/bpe_tokenizer.py`；
- 涵盖：词/字节/子词三难困境、UTF-8 256 字节基石（配实时 UTF-8 字节透视器）、BPE 3 步贪心合并、预分词正则开关对照、Merge Rank 编码、跨字 UTF-8 字节碎片与流式乱码 ``、以及未见新文本（含 Emoji）0 OOV 无损往返实验；
- 补充了 **PyTorch / GPU 视角衔接**：说明为何 BPE 留在 CPU（Rust 多线程异步预处理）而张量经 `pin_memory` 搬入 GPU 显存，并在 `bpe_tokenizer.py` 实验 4 实跑了 `CPU BPE -> torch.long (B, L) -> nn.Embedding` 闭环。

---

## 3. 本轮确立的长期项目共识

- **PyTorch + GPU-first 铁律**：已彻底删除 `tinylm_numpy.py` 与 `numpy` 依赖；今后所有章节代码一律只写 PyTorch（自动适配 CUDA/CPU），从张量形状与 GPU 硬件视角分析问题。
- **静态发布链路**：GitHub Pages 托管于 `MuGdxy/TinyLM` 的 `main` 分支 `/docs`（`https://mugdxy.github.io/TinyLM/`），零外网 CDN 依赖，全部公式由本地 KaTeX 预渲染。
