"""
Step 03：端到端完整闭环 —— HuggingFace `tokenizers` (Rust) + Step 01 `TinyLM` (PyTorch/GPU)
===========================================================================================
把 Step 01（手造微型 Transformer）与 Step 02（Byte-Level BPE 分词器）真正接成一台
“输入原始中文/英文字符串 -> 端到端训练落盘 -> 加载权重 KV Cache 流式推理”的完整小模型！

提供两个彻底解耦的工业标准子命令（以及默认一键闭环 demo）：
  1. train : 原始文本 -> 训练 Rust BPE -> 右填充打包 -> 训练 TinyLM -> 保存三件套产物
             (tokenizer.json + config.json + model.pt)
  2. infer : 仅加载三件套产物 -> 原始文本 Prompt -> Prefill + KV Cache Decode -> 增量解码还原文本

运行示例：
    # 一键跑完 train + infer 完整闭环演示
    uv run python 03-end-to-end-lm/e2e_tinylm.py demo

    # 仅训练并保存三件套产物到 03-end-to-end-lm/checkpoint/
    uv run python 03-end-to-end-lm/e2e_tinylm.py train --steps 200

    # 独立加载产物做推理（支持 greedy 或 temperature/top-k 采样 + KV Cache 零误差验算）
    uv run python 03-end-to-end-lm/e2e_tinylm.py infer --prompt "小猫喜欢" --verify-kv-cache
    uv run python 03-end-to-end-lm/e2e_tinylm.py infer --prompt "小狗正在" --temperature 0.7 --top-k 5
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

# ---------------------------------------------------------------------------
# 直接复用 Step 01 的原版 TinyLM（RoPE + 因果多头注意力 + RMSNorm + SiLU FFN + KV Cache）
# ---------------------------------------------------------------------------
STEP01_PATH = Path(__file__).resolve().parent.parent / "01-tiny-lm" / "tinylm_torch.py"
_spec = importlib.util.spec_from_file_location("tinylm_step01", STEP01_PATH)
assert _spec is not None and _spec.loader is not None
step01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step01)
TinyLM = step01.TinyLM

DEFAULT_CKPT_DIR = Path(__file__).resolve().parent / "checkpoint"
SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>"]

# 原始未切词的自然中文 + 双语短句语料（彻底告别 Step 01 手工写死词表！）
# 故意让「喜欢/正在」「吃/追」在不同组合中复用，使 BPE 学会干净的词块而非把整句粘成 1 个死 token
DEFAULT_RAW_CORPUS = [
    "小猫喜欢吃鱼。",
    "小狗喜欢吃骨头。",
    "小猫正在追蝴蝶。",
    "小狗正在追飞盘。",
    "小猫喜欢晒太阳。",
    "小狗喜欢跑草地。",
    "小猫正在吃鱼。",
    "小狗正在吃骨头。",
    "TinyLM runs on PyTorch and GPU!",
]


# ===========================================================================
# 模块 1（复习 Step 02）：用 HuggingFace Rust `tokenizers` 训练 Byte-Level BPE
# ===========================================================================
def build_and_train_tokenizer(corpus: list[str], vocab_size: int = 310) -> Tokenizer:
    """
    流水线：PreTokenizer(正则隔离 + ByteLevel) -> BPE Model -> PostProcessor -> Decoder(ByteLevel)
    复习 Step 02 的两条铁律：
      1) 预分词正则把每个汉字/英文词/标点先隔离，防止 BPE 把「吃」的尾字节与「鱼/骨」的首字节 0xE9
         跨字粘成半截 UTF-8 脏 token（否则推理在「吃」字处截断会撞上 Prompt 边界错位与 乱码！）
      2) 必须传 `initial_alphabet=pre_tokenizers.ByteLevel.alphabet()` 预装 256 基础字节，
         确保任意生僻字与 Emoji 依然 0 <UNK> 无损编解码！
    """
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            Regex(r"[\u4e00-\u9fff]| ?[A-Za-z]+|\d|[^\s\u4e00-\u9fffA-Za-z\d]+"),
            behavior="isolated",
        ),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus * 4, trainer=trainer)
    return tok


def load_pretrained_tokenizer(repo_id: str) -> Tokenizer:
    """
    直接从 HuggingFace 下载大厂在海量语料上预训练好的 tokenizer.json（如 Qwen/Qwen2.5-0.5B）。
    不改动原有合并规则，只在词表末尾补齐教学闭环所需的 <PAD>/<BOS>/<EOS> 三个特殊标记（若原本不存在）。
    """
    tok = Tokenizer.from_pretrained(repo_id)
    missing = [t for t in SPECIAL_TOKENS if tok.token_to_id(t) is None]
    if missing:
        tok.add_special_tokens(missing)
    return tok


# ===========================================================================
# 模块 2（衔接 Step 02 -> Step 01）：变长右填充 + 错位切片构成 (x_ids, y_ids)
# ===========================================================================
def prepare_training_tensors(
    tok: Tokenizer,
    corpus: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    把任意长度的原始字符串批量打包成 PyTorch 张量：
      1) 每句前后加上 <BOS> 和 <EOS>
      2) 开启右侧 <PAD> 补齐到当前批最大长度 L_max（因果掩码天然屏蔽右侧 <PAD>，不污染前文！）
      3) 错位切片：x_ids = data[:, :-1], y_ids = data[:, 1:]，形状均为 (B, L_max - 1)
    """
    pad_id = tok.token_to_id("<PAD>")
    tok.enable_padding(pad_id=pad_id, pad_token="<PAD>")

    wrapped = [f"<BOS>{line}<EOS>" for line in corpus]
    encodings = tok.encode_batch(wrapped)  # CPU Rust 并发编码 + 右填充
    data = torch.tensor([e.ids for e in encodings], dtype=torch.long, device=device)  # (B, L_max)
    x_ids = data[:, :-1]  # (B, L) 模型输入序列
    y_ids = data[:, 1:]   # (B, L) 右移 1 位的预测目标
    return x_ids, y_ids, pad_id


# ===========================================================================
# 模块 3（功能一：train）：端到端训练并保存工业标准三件套产物
# ===========================================================================
def train_e2e(
    corpus: list[str],
    out_dir: Path,
    vocab_size: int = 310,
    d_model: int = 32,
    n_heads: int = 4,
    d_ff: int = 64,
    steps: int = 220,
    lr: float = 0.02,
    seed: int = 42,
    pretrained_tokenizer: str | None = None,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    print("=" * 76)
    tok_src = f"预训练 {pretrained_tokenizer}" if pretrained_tokenizer else f"本地自训 BPE (V={vocab_size})"
    print(f"Step 03 [TRAIN]：{tok_src} + Step 01 TinyLM 端到端训练（设备: {device}）")
    print("=" * 76)

    # 1) 训练本地 BPE，或直接加载大厂预训练分词器
    if pretrained_tokenizer:
        tok = load_pretrained_tokenizer(pretrained_tokenizer)
    else:
        tok = build_and_train_tokenizer(corpus, vocab_size=vocab_size)
    actual_vocab = tok.get_vocab_size()
    bos_id = tok.token_to_id("<BOS>")
    eos_id = tok.token_to_id("<EOS>")
    pad_id = tok.token_to_id("<PAD>")

    # 2) 原始文本 -> CPU Rust 批量编码 -> GPU/CPU 张量 (B, L)
    x_ids, y_ids, _ = prepare_training_tensors(tok, corpus, device)
    B, L = x_ids.shape
    n_valid_tokens = int((y_ids != pad_id).sum().item())
    print(f"[1/4 分词打包] 词表 V = {actual_vocab} | Batch 张量形状 (B={B}, L={L}) | 有效预测位置 = {n_valid_tokens}/{B * L}")
    print(f"               特殊标记: <PAD>={pad_id}, <BOS>={bos_id}, <EOS>={eos_id}")

    # 3) 实例化原汁原味的 Step 01 TinyLM（仅放宽 V 与隐藏维 d_model）
    model = TinyLM(
        vocab_size=actual_vocab,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
    ).to(device)

    emb_params = sum(p.numel() for p in model.tok_emb.parameters())
    head_params = sum(p.numel() for p in model.lm_head.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    block_params = total_params - emb_params - head_params
    print(
        f"[2/4 模型盘点] 总参数 = {total_params:,}（{total_params * 4 / 1024:.1f} KB）"
        f" = Embedding({emb_params:,}) + LM Head({head_params:,}) + Transformer Block({block_params:,})"
    )
    print(
        f"               👉 词表进出矩阵占比 {(emb_params + head_params) / total_params * 100:.1f}%"
        "（复习 Step 02 §06：词表 V 变大后 Embedding/LM Head 立刻成为参数大头！）"
    )

    # 4) PyTorch 端到端训练循环（关键：ignore_index=pad_id 屏蔽右侧 <PAD> 的无效 Loss！）
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    print(f"\n[3/4 开始训练] AdamW (lr={lr}, steps={steps})，交叉熵使用 ignore_index={pad_id}：")
    print("-" * 60)
    for step in range(1, steps + 1):
        logits, _, _ = model(x_ids)  # (B, L, V)
        loss = F.cross_entropy(
            logits.reshape(-1, actual_vocab),  # (B*L, V)
            y_ids.reshape(-1),                 # (B*L,)
            ignore_index=pad_id,               # 右侧 <PAD> 槽位贡献 0 Loss、0 梯度！
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step in (1, 10, 20, 60, 120, steps):
            ppl = math.exp(min(loss.item(), 20.0))
            print(f"  Step {step:3d}/{steps} | Loss = {loss.item():.4f} | 困惑度 PPL = {ppl:6.2f}")

    # 5) 保存工业标准三件套产物（训练与推理彻底解耦！）
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.no_padding()  # 推理前关闭固定 padding，防止单句推理误补 <PAD>
    tok.save(str(out_dir / "tokenizer.json"))
    config = {
        "vocab_size": actual_vocab,
        "d_model": d_model,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "model.pt")
    print(f"\n[4/4 产物落盘] 已保存三件套至 {out_dir} :")
    print("               • tokenizer.json  (HuggingFace Rust BPE 词表与合并规则)")
    print("               • config.json     (TinyLM 超参数与特殊标记 ID)")
    print("               • model.pt        (PyTorch 模型权重 state_dict)")
    return out_dir


# ===========================================================================
# 模块 4（功能二：infer）：加载三件套产物 -> Prefill + KV Cache 逐拍流式推理
# ===========================================================================
def sample_next_token(
    logits_1d: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
) -> int:
    """
    解码采样策略：
      • temperature <= 0 : 贪心解码 argmax（确定性最高）
      • temperature >  0 : Softmax(z / T) + 可选 Top-K 截断后按多项分布采样
    """
    if temperature <= 0.0:
        return int(logits_1d.argmax().item())

    scaled = logits_1d / temperature
    if top_k > 0 and top_k < scaled.size(-1):
        top_vals, top_idx = scaled.topk(top_k)
        probs = F.softmax(top_vals, dim=-1)
        picked = int(torch.multinomial(probs, num_samples=1).item())
        return int(top_idx[picked].item())

    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def infer_e2e(
    ckpt_dir: Path,
    prompt: str,
    max_new_tokens: int = 24,
    temperature: float = 0.0,
    top_k: int = 0,
    verify_kv_cache: bool = False,
) -> dict:
    """仅依赖磁盘上的三件套产物，完成从原始字符串到流式续写的完整推理！"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 加载三件套：tokenizer.json + config.json + model.pt
    tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    model = TinyLM(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"],
    ).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device, weights_only=True))
    model.eval()

    eos_id: int = cfg["eos_id"]

    # 2) 原始字符串 -> Byte-Level BPE Token IDs（前拼 <BOS>）
    prompt_ids = tok.encode(f"<BOS>{prompt}").ids
    seq = list(prompt_ids)
    generated_ids: list[int] = []
    max_kv_diff = 0.0

    # 3) 第一幕：Prefill —— 一次性并行处理整段 Prompt，填满初始 KV Cache
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)  # (1, L_prompt)
    logits, _, kv_cache = model(prompt_tensor, start_pos=0, kv_cache=None)
    next_id = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k)

    # 4) 第二幕：Decode —— 每拍只送 1 个新 Token，复用历史 KV Cache + 增量 UTF-8 解码防乱码
    printed_text = ""
    stream_chunks: list[str] = []
    for _ in range(max_new_tokens):
        if next_id == eos_id:
            break
        seq.append(next_id)
        generated_ids.append(next_id)

        # 复习 Step 02 §04：对累计生成的 ID 整体 decode，只有拼出完整 UTF-8 字符（不含 ）才吐出增量！
        decoded_so_far = tok.decode(generated_ids, skip_special_tokens=True)
        if not decoded_so_far.endswith("\ufffd") and len(decoded_so_far) > len(printed_text):
            delta = decoded_so_far[len(printed_text):]
            stream_chunks.append(delta)
            printed_text = decoded_so_far

        # 送入刚生成的 1 个新 Token (1, 1) 与当前位置下标 cur_pos
        cur_pos = len(seq) - 1
        new_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, _, kv_cache = model(new_tok, start_pos=cur_pos, kv_cache=kv_cache)

        if verify_kv_cache:
            # 校验：复用 KV Cache 与全量重算在 FP32 精度内完全一致！
            full_logits, _, _ = model(torch.tensor([seq], dtype=torch.long, device=device))
            diff = float((logits[0, -1] - full_logits[0, -1]).abs().max().item())
            max_kv_diff = max(max_kv_diff, diff)
            assert diff < 1e-4, f"KV Cache 数值偏差过大: {diff}"

        next_id = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k)

    full_text = tok.decode(seq, skip_special_tokens=True)
    return {
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "generated_ids": generated_ids,
        "stream_chunks": stream_chunks,
        "full_text": full_text,
        "max_kv_diff": max_kv_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 03：HuggingFace tokenizers + TinyLM 端到端 train / infer")
    sub = parser.add_subparsers(dest="cmd")

    p_train = sub.add_parser("train", help="从原始文本训练 BPE + TinyLM 并保存三件套产物")
    p_train.add_argument("--corpus", type=Path, default=None, help="可选自定义文本文件（每行一句）")
    p_train.add_argument("--out-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_train.add_argument("--vocab-size", type=int, default=310)
    p_train.add_argument("--pretrained-tokenizer", type=str, default=None, help="直接加载 HuggingFace 预训练分词器，例如 'Qwen/Qwen2.5-0.5B'")
    p_train.add_argument("--steps", type=int, default=220)
    p_train.add_argument("--lr", type=float, default=0.02)

    p_infer = sub.add_parser("infer", help="加载三件套产物，对任意原始字符串做 KV Cache 推理")
    p_infer.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p_infer.add_argument("--prompt", type=str, required=True, help="原始文本前缀，例如 '小猫喜欢'")
    p_infer.add_argument("--max-new-tokens", type=int, default=24)
    p_infer.add_argument("--temperature", type=float, default=0.0, help="0=贪心，>0=温度采样")
    p_infer.add_argument("--top-k", type=int, default=0)
    p_infer.add_argument("--verify-kv-cache", action="store_true")

    p_demo = sub.add_parser("demo", help="一键执行 train + 多句 infer 完整闭环演示")
    p_demo.add_argument("--pretrained-tokenizer", type=str, default=None, help="可选：改用大厂预训练分词器对比切词与参数占比，例如 'Qwen/Qwen2.5-0.5B'")
    p_demo.add_argument("--steps", type=int, default=None, help="训练步数（默认本地 BPE=220，预训练大词表建议 30~50）")
    p_demo.add_argument("--lr", type=float, default=None)

    args = parser.parse_args()
    cmd = args.cmd or "demo"

    if cmd == "train":
        if args.corpus is not None:
            corpus = [ln.strip() for ln in args.corpus.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            corpus = DEFAULT_RAW_CORPUS
        train_e2e(
            corpus,
            out_dir=args.out_dir,
            vocab_size=args.vocab_size,
            steps=args.steps,
            lr=args.lr,
            pretrained_tokenizer=args.pretrained_tokenizer,
        )

    elif cmd == "infer":
        res = infer_e2e(
            ckpt_dir=args.ckpt_dir,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            verify_kv_cache=args.verify_kv_cache,
        )
        print(f"Prompt      : {res['prompt']!r} -> IDs {res['prompt_ids']}")
        print(f"生成 Token  : {res['generated_ids']} (共 {len(res['generated_ids'])} 个)")
        print(f"流式吐字片段: {res['stream_chunks']}")
        print(f"完整输出    : {res['full_text']}")
        if args.verify_kv_cache:
            print(f"KV Cache校验: 最大误差 = {res['max_kv_diff']:.2e} ✓")

    else:  # demo
        pt_tok = getattr(args, "pretrained_tokenizer", None)
        demo_steps = getattr(args, "steps", None) or (40 if pt_tok else 220)
        demo_lr = getattr(args, "lr", None) or (0.05 if pt_tok else 0.02)
        ckpt = train_e2e(
            DEFAULT_RAW_CORPUS,
            out_dir=DEFAULT_CKPT_DIR,
            steps=demo_steps,
            lr=demo_lr,
            pretrained_tokenizer=pt_tok,
        )
        print("\n" + "=" * 76)
        print("Step 03 [INFER]：独立加载三件套产物 -> Prefill + KV Cache 逐拍流式续写")
        print("=" * 76)
        for p in ["小猫喜欢吃", "小狗喜欢吃", "小猫正在追", "小狗正在追", "小猫喜欢", "TinyLM"]:
            res = infer_e2e(ckpt, prompt=p, verify_kv_cache=True)
            print(
                f"  输入 {p!r:10s} (IDs={res['prompt_ids']}) "
                f"==> {res['full_text']}  [流式块={res['stream_chunks']} | KV误差={res['max_kv_diff']:.1e}]"
            )


if __name__ == "__main__":
    main()
