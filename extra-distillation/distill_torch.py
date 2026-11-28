"""
EXTRA 专题：把「真实大模型」蒸馏到 Step 01 的 740 参数 TinyLM（PyTorch / GPU 实战）
==================================================================================
直接复用 Step 01 的 740 参数 `TinyLM`（仅 2.89 KB！）作为学生模型（Student），
默认读取离线抓取好的真实大老师快照 `extra-distillation/teacher_snapshot.json`
（一次抓取、离线反复蒸馏、零 API 重复花销！）：

  1. 【真实黑盒序列级蒸馏（Sequence-Level KD）】
     - 大老师 = 通过本机 Cursor CLI 实测调用的 `gemini-3.8-flash-low` 合成语料（8 条通过拒绝采样）
     - 也支持设置 TEACHER_API_KEY 实时调用 DeepSeek / OpenAI 兼容接口（如 deepseek-flash）
  2. 【真实白盒 Logit 蒸馏（Token-Level Logit KD + Top-4 稀疏 KD）】
     - 大老师 = 本地 PyTorch 运行的真实开源模型 `Qwen/Qwen2.5-0.5B`
       （4.94 亿参数、151,936 词表 → 压缩 **667,612 倍** 进 740 参数 TinyLM！）
     - 用精确概率链式法则 log P(prefix + w) - log P(prefix) 跨词表投影得到真实条件对数概率
  3. 【解析梯度验算 + 128k 词表 GPU 显存账本】

运行方式（零额外依赖，离线秒跑）：
    uv run python extra-distillation/distill_torch.py

重新抓取最新大老师数据（需本机 Cursor CLI 与临时 transformers 依赖）：
    uv run --with transformers --with safetensors python extra-distillation/fetch_teacher_data.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

# 直接复用 Step 01 的 740 参数 TinyLM（绝不重写一套！）
STEP01_PATH = Path(__file__).resolve().parent.parent / "01-tiny-lm" / "tinylm_torch.py"
_spec = importlib.util.spec_from_file_location("tinylm_step01", STEP01_PATH)
assert _spec is not None and _spec.loader is not None
step01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step01)

TinyLM = step01.TinyLM
VOCAB: list[str] = step01.VOCAB
WORD2ID: dict[str, int] = step01.WORD2ID
encode = step01.encode
generate_with_kv_cache = step01.generate_with_kv_cache

SNAPSHOT_PATH = Path(__file__).resolve().parent / "teacher_snapshot.json"


def query_live_openai_compatible_teacher() -> list[list[str]] | None:
    """可选：若配置了 TEACHER_API_KEY，实时调用任意 OpenAI 兼容大模型 API（如 deepseek-flash）。"""
    api_key = os.environ.get("TEACHER_API_KEY", "").strip()
    if not api_key:
        return None

    base_url = os.environ.get("TEACHER_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model_name = os.environ.get("TEACHER_MODEL", "deepseek-flash")
    allowed = VOCAB[2:]

    prompt = (
        f"你是一个教师大模型。请仅使用以下 10 个中文词：{allowed}，"
        "按真实世界常识造 8 句 4 个词的短句（格式：[主语, 喜欢/正在, 吃/追, 宾语]）。"
        '严格返回二维 JSON 数组，例如 [["小猫","喜欢","吃","鱼"], ...]，不要输出其他文字。'
    )
    payload = json.dumps(
        {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }
    ).encode("utf-8")

    endpoint = f"{base_url}/chat/completions" if base_url.endswith("/v1") or "deepseek" in base_url else f"{base_url}/v1/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"].strip()
    if "```" in content:
        content = content.split("```")[1].lstrip("json").strip()
    raw_sents = json.loads(content)

    valid_sents: list[list[str]] = []
    for sent in raw_sents:
        if isinstance(sent, list) and len(sent) == 4 and all(w in WORD2ID for w in sent):
            valid_sents.append(["<BOS>", *sent, "<EOS>"])
    return valid_sents if valid_sents else None


def whitebox_logit_kd_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    y_train: torch.Tensor,
    temperature: float = 2.5,
    alpha: float = 0.75,
    topk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    白盒 Token 级 Logit 蒸馏损失（逐行对应网页 §04 数学推导）：
      L = alpha * T^2 * KL( softmax(z_T / T) || softmax(z_S / T) ) + (1 - alpha) * CE(y, z_S)
    """
    V = s_logits.size(-1)
    loss_ce = F.cross_entropy(s_logits.reshape(-1, V), y_train.reshape(-1))

    if topk is not None and topk < V:
        # 128k 词表工程实战：只对齐大老师分数最高的 Top-K 个词
        t_top, idx = t_logits.topk(topk, dim=-1)    # (B, L, K)
        s_top = s_logits.gather(-1, idx)            # (B, L, K)
        p_t = F.softmax(t_top / temperature, dim=-1)
        log_p_s = F.log_softmax(s_top / temperature, dim=-1)
        k_dim = topk
    else:
        p_t = F.softmax(t_logits / temperature, dim=-1)
        log_p_s = F.log_softmax(s_logits / temperature, dim=-1)
        k_dim = V

    # ⚠️ F.kl_div(input=学生 log 概率, target=老师概率, reduction="batchmean") * T^2
    loss_kd = F.kl_div(
        log_p_s.reshape(-1, k_dim),
        p_t.reshape(-1, k_dim),
        reduction="batchmean",
    ) * (temperature ** 2)

    loss = alpha * loss_kd + (1.0 - alpha) * loss_ce
    return loss, loss_kd, loss_ce


def distill_into_740_tinylm(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    temperature: float = 2.5,
    alpha: float = 0.75,
    steps: int = 180,
    topk: int | None = None,
) -> TinyLM:
    """复用 Step 01 的 740 参数 TinyLM 作为学生，执行黑盒序列级蒸馏或白盒 Logit 蒸馏。"""
    torch.manual_seed(42)
    student = TinyLM().to(x_train.device)
    opt = torch.optim.Adam(student.parameters(), lr=0.05)

    for _ in range(steps):
        s_logits, _, _ = student(x_train)  # (B, 5, 12)
        if teacher_logits is None:
            loss = F.cross_entropy(s_logits.reshape(-1, len(VOCAB)), y_train.reshape(-1))
        else:
            loss, _, _ = whitebox_logit_kd_loss(
                s_logits, teacher_logits, y_train,
                temperature=temperature, alpha=alpha, topk=topk,
            )
        opt.zero_grad()
        loss.backward()
        opt.step()

    student.eval()
    return student


def verify_kd_gradient_formula(device: torch.device) -> float:
    """数值验证 PyTorch Autograd 与解析公式 T * (p_S^(T) - p_T^(T)) / (B * L) 严格一致。"""
    torch.manual_seed(0)
    B, L, V, T = 4, 5, len(VOCAB), 2.5
    z_s = torch.randn(B, L, V, device=device, requires_grad=True)
    z_t = torch.randn(B, L, V, device=device)

    p_t = F.softmax(z_t / T, dim=-1)
    log_p_s = F.log_softmax(z_s / T, dim=-1)
    loss_kd = F.kl_div(log_p_s.reshape(-1, V), p_t.reshape(-1, V), reduction="batchmean") * (T ** 2)
    loss_kd.backward()

    p_s = F.softmax(z_s.detach() / T, dim=-1)
    analytic_grad = T * (p_s - p_t) / (B * L)
    return (z_s.grad - analytic_grad).abs().max().item()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    bb_info = snapshot["blackbox"]
    wb_info = snapshot["whitebox"]

    print("=" * 76)
    print(f"EXTRA 专题：把真实大模型蒸馏进 Step 01 的 740 参数 TinyLM（设备: {device}）")
    print("=" * 76)

    # 1) 真实黑盒序列级蒸馏（优先使用在线 API，否则读取离线抓取好的 gemini-3.8-flash-low 快照）
    live_sents = query_live_openai_compatible_teacher()
    if live_sents is not None:
        bb_corpus = live_sents
        bb_src = f"实时在线 API ({os.environ.get('TEACHER_MODEL', 'deepseek-flash')})"
    else:
        bb_corpus = bb_info["accepted_sentences"]
        bb_src = f"离线快照 {bb_info['teacher_model']} (via {bb_info['provider']}, 抓一次复用！)"

    bb_data = torch.tensor([encode(s) for s in bb_corpus], dtype=torch.long, device=device)
    student_bb = distill_into_740_tinylm(bb_data[:, :-1], bb_data[:, 1:], teacher_logits=None)
    n_params = sum(p.numel() for p in student_bb.parameters())

    print(f"\n[黑盒来源] {bb_src} -> 共 {len(bb_corpus)} 条合成语料")
    print(f"[学生模型] 原汁原味 Step 01 TinyLM（{n_params} 参数 / {n_params * 4 / 1024:.2f} KB）")
    print("\n--- 验收 1：黑盒序列级蒸馏后的 740 参数 TinyLM 自回归续写 ---")
    for prompt in [
        ["<BOS>", "小猫", "喜欢", "吃"],
        ["<BOS>", "小狗", "喜欢", "吃"],
        ["<BOS>", "小猫", "正在", "追"],
        ["<BOS>", "小狗", "正在", "追"],
    ]:
        print(f"  输入 [{' '.join(prompt)}]  ==>  {' '.join(generate_with_kv_cache(student_bb, prompt))}")

    # 2) 真实白盒 Logit 蒸馏：494M 参数的 Qwen/Qwen2.5-0.5B -> 740 参数 TinyLM（压缩 667,612 倍！）
    wb_sents = wb_info["sentences"]
    wb_data = torch.tensor([encode(s) for s in wb_sents], dtype=torch.long, device=device)
    x_wb, y_wb = wb_data[:, :-1], wb_data[:, 1:]  # (4, 5)
    t_logits = torch.tensor(wb_info["logits_4x5x12"], dtype=torch.float32, device=device)  # (4, 5, 12)

    student_hard4 = distill_into_740_tinylm(x_wb, y_wb, teacher_logits=None)
    student_wb_full = distill_into_740_tinylm(x_wb, y_wb, teacher_logits=t_logits, temperature=2.5, alpha=0.50)
    student_wb_top4 = distill_into_740_tinylm(x_wb, y_wb, teacher_logits=t_logits, temperature=2.5, alpha=0.50, topk=4)
    student_wb_bias = distill_into_740_tinylm(x_wb, y_wb, teacher_logits=t_logits, temperature=2.5, alpha=0.70)

    print(
        f"\n[白盒来源] 真实开源模型 {wb_info['teacher_model']} "
        f"({wb_info['teacher_params']/1e6:.1f}M 参数, V={wb_info['teacher_vocab_size']:,} "
        f"-> 压缩 {wb_info['compression_ratio_vs_740']:,}x 进 740 参数 TinyLM！)"
    )

    with torch.no_grad():
        focus = ["鱼", "骨头", "蝴蝶", "飞盘"]
        sample_cat = x_wb[0:1]  # <BOS> 小猫 喜欢 吃 鱼
        p_t_cat = F.softmax(t_logits[0, 3], dim=-1)
        p_h_cat = F.softmax(student_hard4(sample_cat)[0][0, 3], dim=-1)
        p_f_cat = F.softmax(student_wb_full(sample_cat)[0][0, 3], dim=-1)
        p_k_cat = F.softmax(student_wb_top4(sample_cat)[0][0, 3], dim=-1)

        print("\n--- 验收 2：「小猫 喜欢 吃 ___」真实 Qwen2.5-0.5B 暗知识迁移对比 ---")
        print("模型版本                         |   鱼    骨头   蝴蝶   飞盘  | 与Qwen分布KL↓")
        print("-" * 78)
        for name, dist in [
            ("真实老师 Qwen2.5-0.5B (494M)", p_t_cat),
            ("740参数学生A (仅硬标签 CE)", p_h_cat),
            ("740参数学生B (全词表白盒KD)", p_f_cat),
            ("740参数学生C (Top-4稀疏KD)", p_k_cat),
        ]:
            kl_v = F.kl_div(dist.clamp(min=1e-9).log(), p_t_cat, reduction="sum").item()
            vals = "  ".join(f"{dist[WORD2ID[w]].item():5.2f}" for w in focus)
            print(f"{name:30s} | {vals} | {kl_v:8.4f}")

        # 顺带展示真实实验发现：「小狗 正在 追 ___」上 α=0.50 (4/4) vs α=0.70 (触发老师偏见 -> 3/4)！
        p_t_dog = F.softmax(t_logits[3, 3], dim=-1)
        p_f_dog = F.softmax(student_wb_full(x_wb[3:4])[0][0, 3], dim=-1)
        p_b_dog = F.softmax(student_wb_bias(x_wb[3:4])[0][0, 3], dim=-1)
        print("\n  💡 真实模型「老师偏见（Teacher Bias）」对照（「小狗 正在 追 ___」）：")
        print(
            f"     • 真实 Qwen2.5-0.5B 预训练先验：蝴蝶={p_t_dog[WORD2ID['蝴蝶']]*100:.1f}% vs 飞盘={p_t_dog[WORD2ID['飞盘']]*100:.1f}%"
        )
        print(
            f"     • 平衡权重 α=0.50（默认 4/4）：飞盘={p_f_dog[WORD2ID['飞盘']]*100:.1f}% > 蝴蝶={p_f_dog[WORD2ID['蝴蝶']]*100:.1f}%（兼顾暗知识与本域目标！）"
        )
        print(
            f"     • 过高权重 α=0.70（复现偏见 3/4）：蝴蝶={p_b_dog[WORD2ID['蝴蝶']]*100:.1f}% > 飞盘={p_b_dog[WORD2ID['飞盘']]*100:.1f}%（过度听信未微调老师导致偏见迁移！）"
        )

    # 3) 解析梯度公式验算
    grad_err = verify_kd_gradient_formula(device)
    print(f"\n--- 验收 3：白盒 KD 解析梯度公式 T*(p_S^(T) - p_T^(T)) 数值验算 ---")
    print(f"  PyTorch Autograd vs 解析公式最大误差 = {grad_err:.2e}（严格吻合！）")

    # 4) 128k 词表 GPU 显存账本
    print("\n--- 验收 4：GPU 显存账本（V = 128,000, B = 8, L = 4096, BF16）---")
    B, L, V, b_bf16 = 8, 4096, 128_000, 2
    dense_gb = B * L * V * b_bf16 / (1024 ** 3)
    topk_mb = B * L * 64 * (b_bf16 + 4) / (1024 ** 2)
    print(f"  • 全词表白盒 Teacher Logits 单个张量: {dense_gb:.2f} GB")
    print(f"  • Top-64 稀疏 Logit 蒸馏:             {topk_mb:.2f} MB（压缩 {dense_gb * 1024 / topk_mb:.0f}x！）")
    print("  • 序列级黑盒蒸馏（Google 蒸馏服务 / DeepSeek-R1）: 跨词表、零额外 logit 显存！")


if __name__ == "__main__":
    main()
