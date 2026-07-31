#!/usr/bin/env python3
"""Train the inspectable tiny Chinese-to-English Seq2seq model used in C17.

It deliberately has only a handful of parallel sentence pairs.  Its value is
not translation quality; it makes the source tokens, target vocabulary,
teacher-forcing targets, parameters and frozen inference path inspectable.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
WEB_PACK = ROOT / "apps" / "web" / "src" / "model-packs" / "tinyZhEnSeq2Seq.json"
MODEL_PACK = ROOT / "models" / "tiny-zh-en-seq2seq" / "model.json"
SEED = 20260731
D_MODEL = 32
STEPS = 16000
PAIRS = [
    ("我喜欢学习。", ["I", "like", "learning", "."]),
    ("我喜欢人工智能。", ["I", "like", "artificial", "intelligence", "."]),
    ("我喜欢吃生日蛋糕。", ["I", "like", "birthday", "cake", "."]),
    ("我正在学习自然语言处理。", ["I", "am", "studying", "natural", "language", "processing", "."]),
    ("生日快乐。", ["happy", "birthday", "."]),
    ("祝你生日快乐。", ["happy", "birthday", "to", "you", "."]),
    ("今天是你的生日。", ["today", "is", "your", "birthday", "."]),
    ("机器学习语言。", ["machines", "learn", "language", "."]),
    ("语言模型预测下一个字。", ["language", "models", "predict", "the", "next", "token", "."]),
]


class TinySeq2Seq(nn.Module):
    def __init__(self, source_vocab: int, target_vocab: int):
        super().__init__()
        self.source_embedding = nn.Embedding(source_vocab, D_MODEL)
        self.target_embedding = nn.Embedding(target_vocab, D_MODEL)
        self.encoder_input = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.encoder_recurrent = nn.Linear(D_MODEL, D_MODEL)
        self.decoder_input = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.decoder_recurrent = nn.Linear(D_MODEL, D_MODEL)
        self.head = nn.Linear(D_MODEL, target_vocab)

    def encode(self, source_ids: Tensor) -> tuple[Tensor, Tensor]:
        hidden = torch.zeros(D_MODEL)
        states = []
        for token_id in source_ids:
            hidden = torch.tanh(self.encoder_input(self.source_embedding(token_id)) + self.encoder_recurrent(hidden))
            states.append(hidden)
        return torch.stack(states), hidden

    def decode_teacher(self, context: Tensor, target_inputs: Tensor) -> Tensor:
        hidden = context
        logits = []
        for token_id in target_inputs:
            hidden = torch.tanh(self.decoder_input(self.target_embedding(token_id)) + self.decoder_recurrent(hidden))
            logits.append(self.head(hidden))
        return torch.stack(logits)


def values(tensor: Tensor) -> list:
    return tensor.detach().cpu().tolist()


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    source_tokens = ["<UNK>"] + sorted(set("".join(source for source, _ in PAIRS)))
    target_tokens = ["<BOS>", "<EOS>", "<UNK>"] + sorted({token for _, target in PAIRS for token in target})
    source_to_id = {token: index for index, token in enumerate(source_tokens)}
    target_to_id = {token: index for index, token in enumerate(target_tokens)}

    model = TinySeq2Seq(len(source_tokens), len(target_tokens))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.015)
    history = []

    for step in range(STEPS):
        source, target = random.choice(PAIRS)
        source_ids = torch.tensor([source_to_id.get(char, 0) for char in source])
        target_ids = torch.tensor([target_to_id[token] for token in target] + [target_to_id["<EOS>"]])
        target_inputs = torch.cat([torch.tensor([target_to_id["<BOS>"]]), target_ids[:-1]])
        _, context = model.encode(source_ids)
        logits = model.decode_teacher(context, target_inputs)
        loss = F.cross_entropy(logits, target_ids)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in {0, 50, 100, 250, 500, 1000, 2000, 4000, STEPS - 1}:
            history.append({"step": step, "loss": float(loss.detach())})
            print(f"step={step:4d} loss={loss.item():.4f}")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    pack = {
        "manifest": {"name": "tiny-zh-en-seq2seq", "kind": "character-to-word vanilla RNN encoder-decoder translation model", "trained": True, "mock": False, "parameterCount": parameter_count, "trainingSeed": SEED, "trainingSteps": STEPS, "parallelPairs": len(PAIRS)},
        "config": {"d_model": D_MODEL, "source_vocab_size": len(source_tokens), "target_vocab_size": len(target_tokens)},
        "tokenizers": {"source": {"type": "Chinese character", "tokens": source_tokens, "specialTokens": {"unk": "<UNK>"}}, "target": {"type": "English word", "tokens": target_tokens, "specialTokens": {"bos": "<BOS>", "eos": "<EOS>", "unk": "<UNK>"}}},
        "training": {"task": "paired Chinese-to-English translation with teacher forcing", "optimizer": "AdamW", "learningRate": 0.015, "gradientClipNorm": 1.0, "history": history, "pairs": [{"source": source, "target": target} for source, target in PAIRS], "sourceFile": "train/tiny_seq2seq_translation.py", "reproduceCommand": "uv run --with torch python train/tiny_seq2seq_translation.py"},
        "weights": {"sourceEmbedding": values(model.source_embedding.weight), "targetEmbedding": values(model.target_embedding.weight), "encoderInputWeight": values(model.encoder_input.weight), "encoderRecurrentWeight": values(model.encoder_recurrent.weight), "encoderRecurrentBias": values(model.encoder_recurrent.bias), "decoderInputWeight": values(model.decoder_input.weight), "decoderRecurrentWeight": values(model.decoder_recurrent.weight), "decoderRecurrentBias": values(model.decoder_recurrent.bias), "headWeight": values(model.head.weight), "headBias": values(model.head.bias)},
    }
    output = json.dumps(pack, ensure_ascii=False, separators=(",", ":"))
    WEB_PACK.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PACK.parent.mkdir(parents=True, exist_ok=True)
    WEB_PACK.write_text(output, encoding="utf-8")
    MODEL_PACK.write_text(output, encoding="utf-8")
    print(f"parameters={parameter_count:,} source_vocab={len(source_tokens)} target_vocab={len(target_tokens)}")


if __name__ == "__main__":
    main()
