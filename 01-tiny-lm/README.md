# Step 01：从零手造微型语言模型（TinyLM）

本步把一个完整的现代 Decoder-Only 大语言模型缩小 10 亿倍，缩到只剩 **12 个词、4 句语料、788 个浮点数参数**，让你用肉眼看清每一个张量、每一个注意力头、每一次反向传播，以及推理时 KV Cache 是如何逐拍增长的。

## 为什么是这 4 句语料？

```text
句 1: <BOS> 小猫 喜欢 吃 鱼   <EOS>
句 2: <BOS> 小狗 喜欢 吃 骨头 <EOS>
句 3: <BOS> 小猫 正在 追 蝴蝶 <EOS>
句 4: <BOS> 小狗 正在 追 飞盘 <EOS>
```

盯住第 4 个词（`吃` / `追`）：
- 只看前一个词 `吃`，无法分辨下一个词是 `鱼` 还是 `骨头`（必须远距回头看主语 `小猫` / `小狗`）；
- 只看主语 `小猫`，也无法分辨下一个词是 `鱼` 还是 `蝴蝶`（必须同时看动词 `吃` / `追`）。

这天然逼出了 **多头注意力分工**（一个头盯主语，一个头盯语境/动词）与 **FFN 非线性组合**（`(小猫 ∧ 吃) → 鱼`）。

更漂亮的是，这 4 句话存在一个可以手算的**理论香农熵下界**：

$$H^* = \frac{\ln 2 + \ln 2 + 0 + 0 + 0}{5} = \frac{2\ln 2}{5} \approx 0.2773$$

当你把本步模型训到 Loss 贴近 `0.2773` 时，说明模型学出的条件概率分布与语料真实分布之间的 KL 散度已经收敛到 0！

> 💡 **为什么选 8 维隐层？** 对当前这个 12 词 4 句的小任务，8 维（2 头 × 4 维）是在表达余量与优化稳定性之间权衡后的舒适抉择（放心往下看即可）。如果想了解不同维度（`d = 2 / 4 / 8 / 12`）带来的影响与实测对比，见选读笔记：[`notes/hidden-dim.md`](notes/hidden-dim.md)。

---

## 完整连接网络图（788 参数全链路）

```mermaid
flowchart TD
    IN["输入 Token IDs: [0, 2, 4, 6, 8]<br/>shape (5,)"]
    EMB["Embedding E (12×8) + Pos P (6×8)<br/>输出 x₀: (5, 8) · 144 params"]
    NORM1["RMSNorm 1"]
    H1["Head 1: Q₁, K₁, V₁ (5, 4)<br/>Causal Mask + Softmax"]
    H2["Head 2: Q₂, K₂, V₂ (5, 4)<br/>Causal Mask + Softmax"]
    WO["Concat (5, 8) × W_O (8×8)<br/>MHA 共 256 params"]
    ADD1(("⊕ 残差 1<br/>x₁ = x₀ + attn_out"))
    NORM2["RMSNorm 2"]
    FFN["FFN: W₁ (8→16) → SiLU → W₂ (16→8)<br/>280 params"]
    ADD2(("⊕ 残差 2<br/>x₂ = x₁ + ffn_out"))
    HEAD["LM Head W_out (8×12) → Softmax<br/>probs (5, 12) · 108 params"]
    OUT["训练: 与右移目标 y 算交叉熵 Loss<br/>推理: 取末位 argmax 吐下一个词"]

    IN --> EMB
    EMB -->|残差主干道 x₀| ADD1
    EMB --> NORM1
    NORM1 --> H1
    NORM1 --> H2
    H1 --> WO
    H2 --> WO
    WO --> ADD1
    ADD1 -->|残差主干道 x₁| ADD2
    ADD1 --> NORM2
    NORM2 --> FFN
    FFN --> ADD2
    ADD2 --> HEAD
    HEAD --> OUT
```

> 参数总账：`144 (Emb+Pos) + 256 (MHA) + 280 (FFN) + 108 (LM Head) = 788` 个浮点数。

---

## 本步包含的三份材料

| 文件 | 角色 | 推荐怎么用 |
|---|---|---|
| [`../docs/01-tiny-lm/index.html`](../docs/01-tiny-lm/index.html) | 交互式中文教程 + 浏览器内可训练实验室 | **先看它！** 点击“一键训到收敛”，肉眼看双头热力图如何分化、Embedding 如何聚类、KV Cache 如何一步步增长 |
| [`tinylm_numpy.py`](tinylm_numpy.py) | 纯 NumPy 手写前向 + 精确反向传播 + Adam | **拆黑盒！** 零框架魔法，自带有限差分梯度校验（误差 `< 1e-9`），一行行看矩阵乘与梯度流 |
| [`tinylm_torch.py`](tinylm_torch.py) | 极简 PyTorch 实现 + 显式 KV Cache 推理 | **接轨工程！** 完整张量形状注释 `(B, L, D)`，并演示 Prefill 与 Decode 复用 KV Cache 的数学等价性 |

---

## 运行命令（`uv`）

在仓库根目录执行：

```bash
# 1. 启动交互式网页（访问 http://127.0.0.1:8000/01-tiny-lm/）
uv run python -m http.server 8000 --directory docs

# 2. 运行纯 NumPy 手写版（含梯度校验、训练收敛、打印双头注意力矩阵与生成结果）
uv run python 01-tiny-lm/tinylm_numpy.py

# 3. 运行极简 PyTorch 版（含训练、双头权重可视化、Prefill vs Decode KV Cache 逐拍验证）
uv run python 01-tiny-lm/tinylm_torch.py
```

---

## 学完本步后最值得顺手翻一翻的论文

- **Transformer 原典**：[Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) — 第 3 节的 Scaled Dot-Product & Multi-Head Attention 就是本步的核心。
- **RoPE 旋转位置编码**：[RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864) — 现代 LLM 替代绝对位置表的标准方案。
- **RMSNorm**：[Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)](https://arxiv.org/abs/1910.07467) — 本步使用的归一化层。
- **为什么多头 KV Cache 放大后会撞墙？**：[DeepSeek-V2 (2024)](https://arxiv.org/abs/2405.04434) — 看看 MLA 如何把你在本步摸到的 KV Cache 压缩 93.3%。
