"""
离线大老师数据抓取脚本（一次获取，存盘复用！）
================================================
同时演示工业界获取大老师数据的两条真实路线，并把结果保存为
`extra-distillation/teacher_snapshot.json`，供 740 参数 TinyLM 离线反复蒸馏：

  1. 【黑盒序列级数据】调用本机已登录的 Cursor CLI (`agent -p --mode ask`)，
     从真实旗舰大模型（默认 deepseek-v41-flash-1017-none / gemini-3.8-flash-low）
     获取受限词表的合成常识句，并执行真实的「拒绝采样（Schema & 词表过滤）」！
  2. 【白盒真实 Logits 数据】用 PyTorch + HuggingFace `transformers` 本地运行真实开源模型
     `Qwen/Qwen2.5-0.5B`（4.94 亿参数、151,936 词表），对 TinyLM 每句话的每个前缀
     做真实前向计算，用链式法则精确算出 12 个候选词的条件对数概率 log P_Qwen(w | prefix)！

运行方式（使用 uv 临时依赖，无需污染项目 pyproject.toml）：
    uv run --with transformers --with safetensors python extra-distillation/fetch_teacher_data.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

STEP01_PATH = Path(__file__).resolve().parent.parent / "01-tiny-lm" / "tinylm_torch.py"
_spec = importlib.util.spec_from_file_location("tinylm_step01", STEP01_PATH)
assert _spec is not None and _spec.loader is not None
step01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step01)

VOCAB: list[str] = step01.VOCAB
WORD2ID: dict[str, int] = step01.WORD2ID
CONTENT_WORDS = VOCAB[2:]  # ['小猫', '小狗', '喜欢', '正在', '吃', '追', '鱼', '骨头', '蝴蝶', '飞盘']
SNAPSHOT_PATH = Path(__file__).resolve().parent / "teacher_snapshot.json"

CANONICAL_SENTENCES = [
    ["<BOS>", "小猫", "喜欢", "吃", "鱼", "<EOS>"],
    ["<BOS>", "小狗", "喜欢", "吃", "骨头", "<EOS>"],
    ["<BOS>", "小猫", "正在", "追", "蝴蝶", "<EOS>"],
    ["<BOS>", "小狗", "正在", "追", "飞盘", "<EOS>"],
]


def fetch_blackbox_via_cursor_cli(model: str = "gemini-3.8-flash-low") -> dict:
    """调用本机 Cursor CLI (黑盒文本接口) 获取大老师合成语料，并执行拒绝采样过滤。"""
    prompt = (
        f"你是一个教师大模型。请仅使用以下 10 个中文词：{CONTENT_WORDS}，"
        "按真实世界常识造 8 句 4 个词的短句，每句严格是 4 个元素的字符串数组"
        "（格式：[主语, 喜欢或正在, 吃或追, 宾语]，覆盖小猫/小狗与吃/追的常见合理搭配）。"
        '严格只返回二维 JSON 数组，例如 [["小猫","喜欢","吃","鱼"],["小狗","正在","追","飞盘"]]，不要输出任何解释或 markdown 代码块。'
    )
    cmd = [
        "agent", "-p", "--trust", "--mode", "ask",
        "--model", model, "--output-format", "json", prompt,
    ]
    print(f"[黑盒抓取] 正在调用本机 Cursor CLI 大老师: {model} ...")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", shell=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"Cursor CLI failed ({proc.returncode}): {proc.stderr or proc.stdout}")

    envelope = json.loads(proc.stdout.strip())
    raw_text = envelope.get("result", "").strip()
    duration_ms = envelope.get("duration_api_ms")

    # 提取 JSON 数组（兼容可能的 ```json 包裹）
    cleaned = raw_text
    m = re.search(r"\[[\s\S]*\]", cleaned)
    if m:
        cleaned = m.group(0)
    parsed = json.loads(cleaned)

    accepted: list[list[str]] = []
    rejected: list[dict] = []
    for item in parsed:
        # 若大老师返回了一整串字符串而不是 4 词列表，也记录下来演示拒绝采样
        if not isinstance(item, list) or len(item) != 4:
            rejected.append({"raw": item, "reason": "长度不为 4 词或非数组格式"})
            continue
        oov = [w for w in item if w not in CONTENT_WORDS]
        if oov:
            rejected.append({"raw": item, "reason": f"含超词表词 {oov}"})
            continue
        if item[0] not in ("小猫", "小狗") or item[1] not in ("喜欢", "正在") or item[2] not in ("吃", "追"):
            rejected.append({"raw": item, "reason": "不符合主语+助动词+动词语法槽位"})
            continue
        accepted.append(["<BOS>", *item, "<EOS>"])

    print(
        f"  ✓ 耗时 {duration_ms} ms | 大老师返回 {len(parsed)} 条 | "
        f"通过拒绝采样: {len(accepted)} 条 | 被拒: {len(rejected)} 条"
    )
    return {
        "teacher_model": model,
        "provider": "cursor-cli",
        "duration_api_ms": duration_ms,
        "prompt": prompt,
        "raw_response": raw_text,
        "accepted_sentences": accepted,
        "rejected_items": rejected,
    }


def sequence_logprob(model, tokenizer, text: str, device: torch.device) -> float:
    """计算一整段文本的联合对数概率 log P(text) = sum_i log P(t_i | t_<i)。"""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < 2:
        return 0.0
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0]  # (seq_len, V_teacher)
        log_probs = F.log_softmax(logits[:-1], dim=-1)
        target_ids = input_ids[0, 1:]
        return float(log_probs.gather(-1, target_ids.unsqueeze(-1)).sum().item())


def score_candidate_logprob(
    model,
    tokenizer,
    prefix_text: str,
    prefix_lp: float,
    candidate_text: str,
    device: torch.device,
) -> float:
    """
    真实白盒跨词表投影（对 BPE 跨边界合并如「喜欢+吃→喜欢吃」免疫！）：
      log P_teacher(w | prefix) = log P_teacher(prefix + w) - log P_teacher(prefix)
    """
    return sequence_logprob(model, tokenizer, prefix_text + candidate_text, device) - prefix_lp


def fetch_whitebox_logits_from_qwen(model_id: str = "Qwen/Qwen2.5-0.5B") -> dict:
    """
    本地加载真实开源大模型 Qwen/Qwen2.5-0.5B（4.94 亿参数、151,936 词表），
    对 4 条 TinyLM 标准句子的每个位置 t=0..4，真枪实弹算出 12 词表上的条件对数概率矩阵！
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[白盒抓取] 正在加载真实开源大老师 {model_id} (设备: {device}) ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    teacher_vocab_size = int(model.config.vocab_size)
    print(f"  ✓ 模型加载完成：{n_params / 1e6:.1f}M 参数，词表大小 V = {teacher_vocab_size:,}")

    # 用一句自然中文引导语设定上下文，让 Qwen2.5-0.5B 进入动物日常短句语境（不剧透答案！）
    context_lead = "儿童日常短句：\n"
    # TinyLM 每个词映射到自然中文打分串（<BOS> 不可能作为后继，给极低分；<EOS> 用中文句号 "。" 对应句尾概率）
    candidate_map = {w: w for w in CONTENT_WORDS}
    candidate_map["<EOS>"] = "。"

    logits_4x5x12: list[list[list[float]]] = []
    pos3_summary: list[dict] = []

    for sent in CANONICAL_SENTENCES:
        sent_mat: list[list[float]] = []
        for t in range(5):
            # 前缀为 sent[1 : t+1]（跳过 <BOS>）
            prefix_words = sent[1 : t + 1]
            prefix_text = context_lead + "".join(prefix_words)
            prefix_lp = sequence_logprob(model, tokenizer, prefix_text, device)

            row = [-18.0] * len(VOCAB)  # <BOS> 等非法项给极低分
            for wid, w in enumerate(VOCAB):
                if w == "<BOS>":
                    row[wid] = -18.0
                else:
                    row[wid] = round(
                        score_candidate_logprob(model, tokenizer, prefix_text, prefix_lp, candidate_map[w], device),
                        4,
                    )
            sent_mat.append(row)

            if t == 3:
                # 展示真实 Qwen2.5-0.5B 在「主语 助动词 动词 ___」上对 4 个宾语给出的真实暗知识！
                row_t = torch.tensor(row, dtype=torch.float32)
                probs = F.softmax(row_t, dim=-1)
                focus = {w: round(float(probs[WORD2ID[w]].item()), 4) for w in ["鱼", "骨头", "蝴蝶", "飞盘"]}
                focus_lp = {w: row[WORD2ID[w]] for w in ["鱼", "骨头", "蝴蝶", "飞盘"]}
                pos3_summary.append({
                    "prefix": " ".join(prefix_words),
                    "target": sent[4],
                    "logprobs": focus_lp,
                    "probs_T1": focus,
                })
                print(
                    f"  • 前缀「{''.join(prefix_words)} ___」真实 Qwen2.5 分布 (T=1): "
                    + " | ".join(f"{w}={focus[w]*100:5.1f}% (lp={focus_lp[w]:6.2f})" for w in ["鱼", "骨头", "蝴蝶", "飞盘"])
                )
        logits_4x5x12.append(sent_mat)

    return {
        "teacher_model": model_id,
        "teacher_params": n_params,
        "teacher_vocab_size": teacher_vocab_size,
        "compression_ratio_vs_740": round(n_params / 740),
        "context_lead": context_lead,
        "eos_proxy_token": "。",
        "sentences": CANONICAL_SENTENCES,
        "logits_4x5x12": logits_4x5x12,
        "position3_dark_knowledge": pos3_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="抓取真实大老师黑盒语料与白盒 Logits 快照并存盘")
    parser.add_argument("--blackbox-model", default="gemini-3.8-flash-low", help="Cursor CLI 黑盒大老师型号")
    parser.add_argument("--whitebox-model", default="Qwen/Qwen2.5-0.5B", help="本地 HuggingFace 白盒开源大老师")
    args = parser.parse_args()

    bb = fetch_blackbox_via_cursor_cli(args.blackbox_model)
    wb = fetch_whitebox_logits_from_qwen(args.whitebox_model)

    snapshot = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "vocab": VOCAB,
        "blackbox": bb,
        "whitebox": wb,
    }
    SNAPSHOT_PATH.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ 已将真实黑盒 + 白盒大老师数据保存至: {SNAPSHOT_PATH}")


if __name__ == "__main__":
    main()
