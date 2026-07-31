#!/usr/bin/env python3
"""Train and export the tiny causal Transformer used by the first lessons.

Run from the repository root:
  uv run --with torch python train/tiny_causal_lm.py

The exported JSON is intentionally small enough for the browser to execute every
layer itself. It is a trained teaching model, not a table of scripted logits.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "models" / "tiny-zh-char-13k"
WEB_PACK = ROOT / "apps" / "web" / "src" / "model-packs" / "tinyZhChar13k.json"
SEED = 20260730
LOG_STEPS = {0, 50, 100, 200, 400, 800, 1200, 1600, 2000, 2199}


# A deliberately small, inspectable corpus. Repeated templates provide enough
# signal for a tiny model while the variations keep it from being a lookup table.
CORPUS = [
    "祝你生日快乐。",
    "祝你生日快乐！",
    "祝妈妈生日快乐。",
    "祝爸爸生日快乐。",
    "祝老师生日快乐。",
    "祝朋友生日快乐。",
    "祝小明生日快乐。",
    "祝小红生日快乐。",
    "今天是你的生日，祝你生日快乐。",
    "生日蛋糕点亮了蜡烛。",
    "大家一起唱生日快乐歌。",
    "机器学习语言中的规律。",
    "机器正在学习文字。",
    "机器根据前文猜下一个字。",
    "语言模型学习预测下一个字。",
    "语言模型读入一串编号。",
    "语言模型输出一排分数。",
    "分数经过计算变成概率。",
    "概率最高的不一定总被选中。",
    "训练时模型比较预测和文本。",
    "推理时模型使用学好的参数。",
    "文字先被切成一个个小块。",
    "每个小块都有一个编号。",
    "编号会找到对应的向量。",
    "向量带着信息向前流动。",
    "前文改变，下一字的概率也改变。",
    "我喜欢学习人工智能。",
    "我喜欢吃生日蛋糕。",
    "我正在学习自然语言处理。",
    "自然语言处理研究文字和语言。",
    "注意力让位置读取前面的信息。",
    "因果遮罩挡住未来的文字。",
    "模型一次计算每个位置的分数。",
    "最后一个位置用来继续生成。",
]

VALIDATION_CORPUS = [
    "祝小红生日快乐。",
    "我正在学习自然语言处理。",
    "注意力让位置读取前面的信息。",
    "最后一个位置用来继续生成。",
]
TRAIN_CORPUS = [text for text in CORPUS if text not in VALIDATION_CORPUS]


@dataclass(frozen=True)
class Config:
    block_size: int = 24
    d_model: int = 24
    n_heads: int = 2
    d_ff: int = 48
    n_layers: int = 1
    layer_norm_eps: float = 1e-5


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.q = nn.Linear(config.d_model, config.d_model)
        self.k = nn.Linear(config.d_model, config.d_model)
        self.v = nn.Linear(config.d_model, config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        batch, time, channels = x.shape

        def split_heads(value: Tensor) -> Tensor:
            return value.view(batch, time, self.n_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.q(x))
        k = split_heads(self.k(x))
        v = split_heads(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.triu(
            torch.ones(time, time, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        mixed = (weights @ v).transpose(1, 2).contiguous().view(batch, time, channels)
        return self.proj(mixed), weights


class Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.fc2 = nn.Linear(config.d_ff, config.d_model)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        attn_out, weights = self.attn(self.ln1(x))
        after_attn = x + attn_out
        mlp = self.fc2(F.gelu(self.fc1(self.ln2(after_attn)), approximate="tanh"))
        return after_attn + mlp, after_attn, weights


class TinyCausalLM(nn.Module):
    def __init__(self, config: Config, vocab_size: int):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)
        self.block = Block(config)
        self.final_ln = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(config.d_model, vocab_size)

    def forward(self, ids: Tensor) -> dict[str, Tensor]:
        time = ids.shape[1]
        positions = torch.arange(time, device=ids.device)
        embeddings = self.token_embedding(ids) + self.position_embedding(positions)
        block_out, after_attn, attention = self.block(embeddings)
        hidden = self.final_ln(block_out)
        logits = self.lm_head(hidden)
        return {
            "embeddings": embeddings,
            "after_attention": after_attn,
            "attention": attention,
            "hidden": hidden,
            "logits": logits,
        }


def make_vocab() -> tuple[list[str], dict[str, int]]:
    special = ["<PAD>", "<BOS>", "<UNK>"]
    chars = sorted(set("".join(CORPUS)))
    tokens = special + chars
    return tokens, {token: index for index, token in enumerate(tokens)}


def encode(text: str, token_to_id: dict[str, int]) -> list[int]:
    unk = token_to_id["<UNK>"]
    return [token_to_id["<BOS>"]] + [token_to_id.get(char, unk) for char in text]


def make_examples(
    corpus: list[str], config: Config, token_to_id: dict[str, int]
) -> list[tuple[list[int], list[int]]]:
    examples: list[tuple[list[int], list[int]]] = []
    for text in corpus:
        ids = encode(text, token_to_id)
        for start in range(0, len(ids) - 1, config.block_size):
            chunk = ids[start : start + config.block_size + 1]
            if len(chunk) >= 2:
                examples.append((chunk[:-1], chunk[1:]))
    return examples


def batch_examples(
    examples: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_id: int,
) -> tuple[Tensor, Tensor]:
    chosen = random.choices(examples, k=batch_size)
    width = max(len(item[0]) for item in chosen)
    inputs = torch.full((batch_size, width), pad_id, dtype=torch.long)
    targets = torch.full((batch_size, width), -100, dtype=torch.long)
    for row, (source, target) in enumerate(chosen):
        inputs[row, : len(source)] = torch.tensor(source)
        targets[row, : len(target)] = torch.tensor(target)
    return inputs, targets


def nested(value: Tensor) -> list:
    return value.detach().cpu().tolist()


def evaluate_loss(
    model: TinyCausalLM,
    examples: list[tuple[list[int], list[int]]],
    vocab_size: int,
    pad_id: int,
) -> float:
    model.eval()
    with torch.no_grad():
        inputs = torch.full(
            (len(examples), max(len(item[0]) for item in examples)),
            pad_id,
            dtype=torch.long,
        )
        targets = torch.full_like(inputs, -100)
        for row, (source, target) in enumerate(examples):
            inputs[row, : len(source)] = torch.tensor(source)
            targets[row, : len(target)] = torch.tensor(target)
        result = model(inputs)
        loss = F.cross_entropy(
            result["logits"].reshape(-1, vocab_size),
            targets.reshape(-1),
            ignore_index=-100,
        )
    model.train()
    return float(loss)


def export_weights(model: TinyCausalLM) -> dict[str, list]:
    state = model.state_dict()
    names = {
        "tokenEmbedding": "token_embedding.weight",
        "positionEmbedding": "position_embedding.weight",
        "ln1Weight": "block.ln1.weight",
        "ln1Bias": "block.ln1.bias",
        "qWeight": "block.attn.q.weight",
        "qBias": "block.attn.q.bias",
        "kWeight": "block.attn.k.weight",
        "kBias": "block.attn.k.bias",
        "vWeight": "block.attn.v.weight",
        "vBias": "block.attn.v.bias",
        "attnProjWeight": "block.attn.proj.weight",
        "attnProjBias": "block.attn.proj.bias",
        "ln2Weight": "block.ln2.weight",
        "ln2Bias": "block.ln2.bias",
        "fc1Weight": "block.fc1.weight",
        "fc1Bias": "block.fc1.bias",
        "fc2Weight": "block.fc2.weight",
        "fc2Bias": "block.fc2.bias",
        "finalLnWeight": "final_ln.weight",
        "finalLnBias": "final_ln.bias",
        "lmHeadWeight": "lm_head.weight",
        "lmHeadBias": "lm_head.bias",
    }
    return {public: nested(state[internal]) for public, internal in names.items()}


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    config = Config()
    tokens, token_to_id = make_vocab()
    train_examples = make_examples(TRAIN_CORPUS, config, token_to_id)
    validation_examples = make_examples(VALIDATION_CORPUS, config, token_to_id)
    model = TinyCausalLM(config, len(tokens))
    initial_token_embedding = nested(model.token_embedding.weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    model.train()
    final_loss = float("nan")
    training_history: list[dict[str, float | int]] = []
    for step in range(2200):
        source, target = batch_examples(train_examples, 24, token_to_id["<PAD>"])
        result = model(source)
        loss = F.cross_entropy(
            result["logits"].reshape(-1, len(tokens)), target.reshape(-1), ignore_index=-100
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = loss.item()
        if step in LOG_STEPS:
            validation_loss = evaluate_loss(
                model, validation_examples, len(tokens), token_to_id["<PAD>"]
            )
            training_history.append(
                {"step": step, "trainLoss": final_loss, "validationLoss": validation_loss}
            )
            print(
                f"step={step:4d} train={final_loss:.4f} validation={validation_loss:.4f}"
            )

    model.eval()
    validation_prefixes = ["祝你生日快", "机器正在学", "语言模型输出一排"]
    validations = []
    with torch.no_grad():
        for prefix in validation_prefixes:
            ids = encode(prefix, token_to_id)[-config.block_size :]
            result = model(torch.tensor([ids]))
            logits = result["logits"][0, -1]
            probabilities = F.softmax(logits, dim=-1)
            top = torch.topk(probabilities, k=5)
            validations.append(
                {
                    "prefix": prefix,
                    "inputIds": ids,
                    "top5": [
                        {"token": tokens[index], "probability": probability}
                        for probability, index in zip(nested(top.values), nested(top.indices))
                    ],
                    "lastLogits": nested(logits),
                    "lastHidden": nested(result["hidden"][0, -1]),
                }
            )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    pack = {
        "manifest": {
            "name": "tiny-zh-char-13k",
            "version": 1,
            "kind": "decoder-only causal Transformer",
            "trained": True,
            "mock": False,
            "parameterCount": parameter_count,
            "trainingSeed": SEED,
            "trainingSteps": 2200,
            "finalBatchLoss": final_loss,
            "corpusLines": len(CORPUS),
            "trainingLines": len(TRAIN_CORPUS),
            "validationLines": len(VALIDATION_CORPUS),
            "license": "course-owned teaching artifact",
        },
        "config": {**asdict(config), "vocab_size": len(tokens)},
        "tokenizer": {
            "type": "character",
            "tokens": tokens,
            "corpusUniqueCharacters": len(tokens) - 3,
            "specialTokens": {"pad": "<PAD>", "bos": "<BOS>", "unk": "<UNK>"},
        },
        "training": {
            "task": "next-token prediction",
            "optimizer": "AdamW",
            "learningRate": 0.003,
            "batchSize": 24,
            "tokenizerFrozen": True,
            "embeddingPretrained": False,
            "embeddingInitialization": "torch.nn.Embedding default random initialization",
            "initialTokenEmbedding": initial_token_embedding,
            "history": training_history,
            "corpus": CORPUS,
            "trainCorpus": TRAIN_CORPUS,
            "validationCorpus": VALIDATION_CORPUS,
            "corpusPreview": CORPUS[:8],
            "sourceFile": "train/tiny_causal_lm.py",
            "reproduceCommand": "uv run --with torch python train/tiny_causal_lm.py",
        },
        "weights": export_weights(model),
        "validation": validations,
    }

    PACK_DIR.mkdir(parents=True, exist_ok=True)
    WEB_PACK.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(pack, ensure_ascii=False, separators=(",", ":"))
    (PACK_DIR / "model.json").write_text(output, encoding="utf-8")
    WEB_PACK.write_text(output, encoding="utf-8")
    print(f"parameters={parameter_count:,} vocab={len(tokens)}")
    print(f"wrote {PACK_DIR / 'model.json'}")
    print(f"wrote {WEB_PACK}")


if __name__ == "__main__":
    main()
