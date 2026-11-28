# EXTRA 专题：把「任意大模型」蒸馏到 740 参数 TinyLM

> 这是一个**未编号的专题插播 Step**，承接 Step 01 的 740 参数 `TinyLM` 与交叉熵/KL 散度直觉，拆解当下最火的 **模型蒸馏（Model Distillation）** 概念（含 Google 2026 云端蒸馏服务与 DeepSeek-R1-Distill 的真实逻辑）。

## 核心回答：能把任意千亿大模型蒸馏到 740 参数 TinyLM 上吗？

**完全可以！但必须看清两点本质：**
1. **跨词表怎么蒸？** 旗舰大模型（Gemini / DeepSeek / GPT）词表高达 128k，而 TinyLM 只有 12 个词——无法直接对齐原始 128k Logits，必须走**序列级黑盒蒸馏（Sequence-Level KD）**（让大老师用受限词表生成合成语料来教学生），或把大老师的概率投影到 12 词表上做**受限软标签 KL 蒸馏**。
2. **740 个浮点数（仅 ~2.9 KB）能装下什么？** 容量上限决定了它装不下全网通识，但它完全能装下大老师在**极窄垂直领域**的常识与决策规则——这正是 Google Cloud 推 **Gemini Distillation Service / Vertex AI 蒸馏服务**的商业本质：**把昂贵的通才大老师，压缩成高并发、低延迟的窄域专才小学生！**

## 本专题材料

| 文件 | 角色 | 说明 |
|---|---|---|
| [`../docs/extra-distillation/index.html`](../docs/extra-distillation/index.html) | 交互式中文专题教程 | 内置 **温度 \(T\) 暗知识透视器** + **把大模型常识真正蒸馏进 740 参数 TinyLM 的浏览器实验室** |
| [`distill_torch.py`](distill_torch.py) | PyTorch / GPU 实战代码 | 直接复用 Step 01 的 `TinyLM`（740 参数）；支持默认离线快照秒跑，也支持配置 `TEACHER_API_KEY` 实时接入任意 OpenAI 兼容大模型（DeepSeek / Gemini / OpenAI / Ollama）当老师！ |

## 运行命令（`uv`）

```bash
# 1. 默认离线秒跑（内置大老师快照 -> 蒸馏进 740 参数 TinyLM）
uv run python extra-distillation/distill_torch.py

# 2. 可选：实时接入任意真实大模型当 Teacher（支持 DeepSeek / Gemini / OpenAI / Ollama）
# PowerShell:
$env:TEACHER_API_KEY="你的API_KEY"
$env:TEACHER_BASE_URL="https://api.deepseek.com/v1"
$env:TEACHER_MODEL="deepseek-chat"
uv run python extra-distillation/distill_torch.py
```
