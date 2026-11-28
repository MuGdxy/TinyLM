# EXTRA 专题：把「真实大模型」蒸馏到 740 参数 TinyLM

> 这是一个**未编号的专题插播 Step**，承接 Step 01 的 740 参数 `TinyLM` 与交叉熵/KL 散度直觉，用真实抓回来的大模型数据拆解 **模型蒸馏（Model Distillation）**。

## 真实实测数据（已离线存盘在 `teacher_snapshot.json`，抓一次反复复用！）

1. **真实黑盒序列级大老师**：通过本机 Cursor CLI 实测调用 **`gemini-3.8-flash-low`**，在 10 个受限内容词内生成 8 条常识短句（8/8 通过拒绝采样校验），零改动直接送进 Step 01 的 `TinyLM` 交叉熵训练；
2. **真实白盒 Logit 大老师**：本地用 PyTorch 运行真实开源大模型 **`Qwen/Qwen2.5-0.5B`**（**4.94 亿参数、151,936 词表 → 压缩 667,612 倍进 740 参数 TinyLM！**），采用抗 BPE 跨边界合并的精确条件概率公式 \(\log P(w \mid \text{prefix}) = \log P(\text{prefix}+w) - \log P(\text{prefix})\) 提取真实的 `(4, 5, 12)` 条件对数概率矩阵。

## 本专题材料

| 文件 | 角色 | 说明 |
|---|---|---|
| [`../docs/extra-distillation/index.html`](../docs/extra-distillation/index.html) | 交互式中文专题教程 | 内置 **温度 \(T\) 暗知识透视器** + **494M Qwen2.5-0.5B → 740 参数 TinyLM 真数据浏览器蒸馏实验室** + 黑盒/白盒数学推导与 PyTorch 代码 |
| [`distill_torch.py`](distill_torch.py) | PyTorch / GPU 蒸馏实战 | 直接复用 Step 01 的 740 参数 `TinyLM`；零额外依赖秒读 `teacher_snapshot.json`（含全词表白盒 KD、Top-4 稀疏 KD、解析梯度 `3.73e-9` 验算与 128k 词表 GPU 显存账本） |
| [`fetch_teacher_data.py`](fetch_teacher_data.py) | 离线抓数脚本 | 可选重跑：调用本机 Cursor CLI 抓黑盒语料 + 用 `uv run --with transformers` 跑 `Qwen/Qwen2.5-0.5B` 重新生成 `teacher_snapshot.json` |
| [`teacher_snapshot.json`](teacher_snapshot.json) | 真实大老师离线快照 | 一次抓取、离线反复调参复用的真实黑盒 JSON + 真实 `Qwen2.5-0.5B` `(4, 5, 12)` Logits 快照 |

## 运行命令（`uv`）

```powershell
# 1. 离线秒跑（直接读取 teacher_snapshot.json 里的真实 Gemini + Qwen2.5 数据，零额外依赖）
uv run python extra-distillation/distill_torch.py

# 2. 可选：重新向真实大老师抓取一次离线快照（使用 uv 临时依赖，不污染 pyproject.toml）
uv run --with transformers --with safetensors python extra-distillation/fetch_teacher_data.py

# 3. 可选：实时连接任意 OpenAI 兼容 API 做黑盒大老师（如 DeepSeek API）
$env:TEACHER_API_KEY="你的API_KEY"
$env:TEACHER_BASE_URL="https://api.deepseek.com"
$env:TEACHER_MODEL="deepseek-flash"
uv run python extra-distillation/distill_torch.py
```
