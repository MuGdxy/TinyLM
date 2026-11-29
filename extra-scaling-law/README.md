# EXTRA 专题 #2：Scaling Law 实战（从 0.56M 到 29.1M 中文故事小模型）

本专题直接把 **Step 01–03 的 `TinyLM` 核心积木**（`RMSNorm + RoPE + Causal MHA + SiLU FFN`）在架构原理零改动的前提下，仅通过**堆叠层数 `n_layers` + 拉宽 `d_model`**（配合 Weight Tying、无 `<PAD>` 的 Sequence Packing 与 `BF16` FlashAttention），在真实开源中文故事语料 [`RobinChen2001/TinyStories-Zh-2M`](https://huggingface.co/datasets/RobinChen2001/TinyStories-Zh-2M) 上同台训练 5 档对照模型（同数据 40M 的 `XS 0.56M` → `S 2.95M` → `M 11.4M` → `L 29.1M`，以及同架构喂 3× 数据的 `L_3X 120M` Chinchilla 验证），亲眼见证 **Scaling Law（缩放定律）与中文讲故事能力的涌现**！

## 目录文件

| 文件 | 说明 |
|---|---|
| [`scaling_tinylm.py`](scaling_tinylm.py) | 完整 PyTorch GPU/CUDA 缩放训练与 KV Cache 续写脚本（支持 `prepare` / `train` / `run-all` / `infer`） |
| [`scaling_results.json`](scaling_results.json) | 实测在 RTX 5090 上跑出的 5 档真实训练指标、Val Loss 曲线与同 Prompt 中文故事生成快照 |
| [`../docs/extra-scaling-law/index.html`](../docs/extra-scaling-law/index.html) | 交互式专题网页：3 视角 Scaling Law 曲线实验室、同 Prompt 五档中文故事对比器与 Chinchilla 定律精讲 |

## 运行方式（`uv`）

```powershell
# 1. 一键下载中文故事单分片 + 训 V=8192 Rust BPE + 跑完 XS/S/M/L/L_3X 全对比
uv run python extra-scaling-law/scaling_tinylm.py run-all

# 2. 只训最强的 L+ 档（29.1M 参数，120M tokens，RTX 5090 约 5 分钟）
uv run python extra-scaling-law/scaling_tinylm.py train --size L_3X --max-tokens 120000000

# 3. 用训好的 L_3X 模型自由续写你自己的中文故事！
uv run python extra-scaling-law/scaling_tinylm.py infer --size L_3X --prompt "从前，有一只小猫，它特别喜欢吃鱼。"
```
