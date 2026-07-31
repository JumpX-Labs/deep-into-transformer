#!/usr/bin/env python3
"""Train the inspectable attention-based Chinese-to-English model used in C18.

The corpus deliberately matches C17.  This model is not a useful translator;
it exists so the course can inspect real, trained cross-attention scores,
weights, context vectors and target-vocabulary logits.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
WEB_PACK = ROOT / "apps" / "web" / "src" / "model-packs" / "tinyZhEnAttention.json"
MODEL_PACK = ROOT / "models" / "tiny-zh-en-attention" / "model.json"
SEED = 20260731
D_MODEL = 32
STEPS = 18000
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


class TinyAttentionSeq2Seq(nn.Module):
    def __init__(self, source_vocab: int, target_vocab: int):
        super().__init__()
        self.source_embedding = nn.Embedding(source_vocab, D_MODEL)
        self.target_embedding = nn.Embedding(target_vocab, D_MODEL)
        self.encoder_input = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.encoder_recurrent = nn.Linear(D_MODEL, D_MODEL)
        self.decoder_input = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.decoder_context = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.decoder_recurrent = nn.Linear(D_MODEL, D_MODEL)
        self.combine = nn.Linear(D_MODEL * 2, D_MODEL)
        self.head = nn.Linear(D_MODEL, target_vocab)

    def encode(self, source_ids: Tensor) -> tuple[Tensor, Tensor]:
        hidden = torch.zeros(D_MODEL)
        states = []
        for token_id in source_ids:
            hidden = torch.tanh(self.encoder_input(self.source_embedding(token_id)) + self.encoder_recurrent(hidden))
            states.append(hidden)
        return torch.stack(states), hidden

    def decode_step(self, input_id: Tensor, hidden: Tensor, previous_context: Tensor, encoder_states: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        hidden = torch.tanh(
            self.decoder_input(self.target_embedding(input_id))
            + self.decoder_context(previous_context)
            + self.decoder_recurrent(hidden)
        )
        scores = encoder_states @ hidden / math.sqrt(D_MODEL)
        weights = torch.softmax(scores, dim=0)
        context = weights @ encoder_states
        fused = torch.tanh(self.combine(torch.cat([hidden, context])))
        return self.head(fused), hidden, scores, weights, context

    def decode_teacher(self, encoder_states: Tensor, final_hidden: Tensor, target_inputs: Tensor) -> Tensor:
        hidden = final_hidden
        context = final_hidden
        logits = []
        for token_id in target_inputs:
            step_logits, hidden, _, _, context = self.decode_step(token_id, hidden, context, encoder_states)
            logits.append(step_logits)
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

    model = TinyAttentionSeq2Seq(len(source_tokens), len(target_tokens))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.012)
    history = []

    for step in range(STEPS):
        source, target = random.choice(PAIRS)
        source_ids = torch.tensor([source_to_id.get(char, 0) for char in source])
        target_ids = torch.tensor([target_to_id[token] for token in target] + [target_to_id["<EOS>"]])
        target_inputs = torch.cat([torch.tensor([target_to_id["<BOS>"]]), target_ids[:-1]])
        encoder_states, final_hidden = model.encode(source_ids)
        logits = model.decode_teacher(encoder_states, final_hidden, target_inputs)
        loss = F.cross_entropy(logits, target_ids)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in {0, 50, 100, 250, 500, 1000, 2000, 4000, 8000, STEPS - 1}:
            history.append({"step": step, "loss": float(loss.detach())})
            print(f"step={step:5d} loss={loss.item():.4f}")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    pack = {
        "manifest": {
            "name": "tiny-zh-en-attention",
            "kind": "character-to-word RNN encoder-decoder with trained dot-product cross-attention",
            "trained": True,
            "mock": False,
            "parameterCount": parameter_count,
            "trainingSeed": SEED,
            "trainingSteps": STEPS,
            "parallelPairs": len(PAIRS),
        },
        "config": {
            "d_model": D_MODEL,
            "attention": "scaled dot-product cross-attention",
            "source_vocab_size": len(source_tokens),
            "target_vocab_size": len(target_tokens),
        },
        "tokenizers": {
            "source": {"type": "Chinese character", "tokens": source_tokens, "specialTokens": {"unk": "<UNK>"}},
            "target": {"type": "English word", "tokens": target_tokens, "specialTokens": {"bos": "<BOS>", "eos": "<EOS>", "unk": "<UNK>"}},
        },
        "training": {
            "task": "paired Chinese-to-English translation with teacher forcing and cross-attention",
            "optimizer": "AdamW",
            "learningRate": 0.012,
            "gradientClipNorm": 1.0,
            "history": history,
            "pairs": [{"source": source, "target": target} for source, target in PAIRS],
            "sourceFile": "train/tiny_attention_seq2seq.py",
            "reproduceCommand": "uv run --with torch python train/tiny_attention_seq2seq.py",
        },
        "weights": {
            "sourceEmbedding": values(model.source_embedding.weight),
            "targetEmbedding": values(model.target_embedding.weight),
            "encoderInputWeight": values(model.encoder_input.weight),
            "encoderRecurrentWeight": values(model.encoder_recurrent.weight),
            "encoderRecurrentBias": values(model.encoder_recurrent.bias),
            "decoderInputWeight": values(model.decoder_input.weight),
            "decoderContextWeight": values(model.decoder_context.weight),
            "decoderRecurrentWeight": values(model.decoder_recurrent.weight),
            "decoderRecurrentBias": values(model.decoder_recurrent.bias),
            "combineWeight": values(model.combine.weight),
            "combineBias": values(model.combine.bias),
            "headWeight": values(model.head.weight),
            "headBias": values(model.head.bias),
        },
    }
    output = json.dumps(pack, ensure_ascii=False, separators=(",", ":"))
    WEB_PACK.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PACK.parent.mkdir(parents=True, exist_ok=True)
    WEB_PACK.write_text(output, encoding="utf-8")
    MODEL_PACK.write_text(output, encoding="utf-8")
    print(f"parameters={parameter_count:,} source_vocab={len(source_tokens)} target_vocab={len(target_tokens)}")


if __name__ == "__main__":
    main()
