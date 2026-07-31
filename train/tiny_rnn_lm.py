#!/usr/bin/env python3
"""Train the inspectable character RNN used in C16.

Run from the repository root:
  uv run --with torch python train/tiny_rnn_lm.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from tiny_causal_lm import CORPUS


ROOT = Path(__file__).resolve().parents[1]
WEB_PACK = ROOT / "apps" / "web" / "src" / "model-packs" / "tinyRnnLm.json"
MODEL_PACK = ROOT / "models" / "tiny-zh-rnn-4k" / "model.json"
SEED = 20260730
D_MODEL = 12
STEPS = 1800


class TinyRnnLm(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)
        self.input = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.recurrent = nn.Linear(D_MODEL, D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab_size)

    def forward(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        hidden = torch.zeros(D_MODEL, device=ids.device)
        states = []
        logits = []
        for token_id in ids:
            x = self.embedding(token_id)
            hidden = torch.tanh(self.input(x) + self.recurrent(hidden))
            states.append(hidden)
            logits.append(self.head(hidden))
        return torch.stack(logits), torch.stack(states)


def vector(value: Tensor) -> list[float]:
    return value.detach().cpu().tolist()


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    tokens = ["<PAD>", "<BOS>", "<UNK>"] + sorted(set("".join(CORPUS)))
    token_to_id = {token: index for index, token in enumerate(tokens)}

    def encode(text: str) -> list[int]:
        return [token_to_id["<BOS>"]] + [token_to_id[c] for c in text]

    model = TinyRnnLm(len(tokens))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    history = []

    for step in range(STEPS):
        text = random.choice(CORPUS)
        ids = torch.tensor(encode(text), dtype=torch.long)
        logits, _ = model(ids[:-1])
        loss = F.cross_entropy(logits, ids[1:])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in {0, 50, 100, 200, 400, 800, 1200, 1600, STEPS - 1}:
            history.append({"step": step, "loss": float(loss.detach())})
            print(f"step={step:4d} loss={loss.item():.4f}")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    pack = {
        "manifest": {
            "name": "tiny-zh-rnn-4k",
            "kind": "character recurrent neural language model",
            "trained": True,
            "mock": False,
            "parameterCount": parameter_count,
            "trainingSeed": SEED,
            "trainingSteps": STEPS,
            "corpusLines": len(CORPUS),
        },
        "config": {"d_model": D_MODEL, "vocab_size": len(tokens)},
        "tokenizer": {
            "type": "character",
            "tokens": tokens,
            "specialTokens": {"pad": "<PAD>", "bos": "<BOS>", "unk": "<UNK>"},
        },
        "training": {
            "task": "next-token prediction",
            "optimizer": "AdamW",
            "learningRate": 0.01,
            "gradientClipNorm": 1.0,
            "history": history,
            "corpus": CORPUS,
            "sourceFile": "train/tiny_rnn_lm.py",
            "reproduceCommand": "uv run --with torch python train/tiny_rnn_lm.py",
        },
        "weights": {
            "embedding": vector(model.embedding.weight),
            "inputWeight": vector(model.input.weight),
            "recurrentWeight": vector(model.recurrent.weight),
            "recurrentBias": vector(model.recurrent.bias),
            "headWeight": vector(model.head.weight),
            "headBias": vector(model.head.bias),
        },
    }

    output = json.dumps(pack, ensure_ascii=False, separators=(",", ":"))
    WEB_PACK.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PACK.parent.mkdir(parents=True, exist_ok=True)
    WEB_PACK.write_text(output, encoding="utf-8")
    MODEL_PACK.write_text(output, encoding="utf-8")
    print(f"parameters={parameter_count:,} vocab={len(tokens)}")
    print(f"wrote {WEB_PACK}")


if __name__ == "__main__":
    main()
