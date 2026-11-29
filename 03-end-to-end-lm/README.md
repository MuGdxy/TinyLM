# Step 03：端到端完整闭环（HuggingFace `tokenizers` + Step 01 `TinyLM`）

本步把 **Step 01（手造 TinyLM：RoPE + 因果多头注意力 + RMSNorm + SiLU FFN + KV Cache）** 与 **Step 02（HuggingFace Rust Byte-Level BPE 分词器）** 真正组合成一个**完全独立可运行的端到端小模型工程**，同时提供解耦的 **`train`** 与 **`infer`** 两个命令，并逐行对照代码、公式与 Step 01/02 核心知识做总复习！

## 目录文件

| 文件 | 说明 |
|---|---|
| [`e2e_tinylm.py`](e2e_tinylm.py) | 完整端到端 PyTorch / GPU 脚本（直接导入复用 Step 01 的 `TinyLM` + HuggingFace `tokenizers`，支持 `train` / `infer` / `demo`） |
| [`../docs/03-end-to-end-lm/index.html`](../docs/03-end-to-end-lm/index.html) | 代码精讲网页：逐行对照代码、数学公式、张量形状 `(B, L, D)` 与 Step 01/02 知识复习，内置互动流水线走查器 |

## 运行方式（`uv`）

```powershell
# 1. 一键跑完 train + 多句 infer + KV Cache 零误差校验（本地自训 BPE，V=310，~1 秒）
uv run python 03-end-to-end-lm/e2e_tinylm.py demo

#    也可以直接拉取大厂预训练分词器（如 Qwen2.5，V=151,668），直观对比整词切分质量 vs 词表参数占比（99.9%！）：
uv run python 03-end-to-end-lm/e2e_tinylm.py demo --pretrained-tokenizer Qwen/Qwen2.5-0.5B

# 2. 独立执行 train：训练 Rust BPE + TinyLM 并落盘三件套产物 (tokenizer.json + config.json + model.pt)
uv run python 03-end-to-end-lm/e2e_tinylm.py train --steps 220
#    或指定预训练分词器：
#    uv run python 03-end-to-end-lm/e2e_tinylm.py train --pretrained-tokenizer Qwen/Qwen2.5-0.5B --steps 40 --lr 0.05

#    也可以用你自己的任意文本文件训练（每行一句）：
#    uv run python 03-end-to-end-lm/e2e_tinylm.py train --corpus my_text.txt --steps 300

# 3. 独立执行 infer：仅加载磁盘三件套产物，输入任意原始文本前缀做 KV Cache 流式续写
uv run python 03-end-to-end-lm/e2e_tinylm.py infer --prompt "小猫喜欢" --verify-kv-cache
uv run python 03-end-to-end-lm/e2e_tinylm.py infer --prompt "小狗正在" --temperature 0.7 --top-k 5
```
