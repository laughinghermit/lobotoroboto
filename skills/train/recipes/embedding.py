"""A recipe for a text-embedding model (BERT and its like): it learns that each pair of a
data set's sentences means the same, by contrast with the other pairs of its batch.

It opens the encoder with transformers' own classes, takes the mean of its last layer as a
sentence's embedding, and trains every linear layer with the in-batch contrastive loss
that sentence-transformers calls MultipleNegativesRankingLoss. The held-back pairs are
scored all together, each against all the others. Copy it and change what your model
needs.
"""

from __future__ import annotations

import types
from collections.abc import Sequence
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from lobotoroboto_engine.recipe import Data, Model

# How sharp the contrast is, as sentence-transformers sets it by default (a scale of 20).
SCALE = 20.0

Pair = tuple[str, str]


def open(model: Model) -> Any:
    found: Any = AutoModel.from_pretrained(
        model.folder, use_safetensors=True, local_files_only=True, device_map=model.device_map
    )
    if model.device_map is None:
        found.to(model.device)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(model=found, words=words)


def trainable(opened: Any) -> Any:
    return opened.model


def _columns(given: Data) -> tuple[str, str]:
    return given.column or "anchor", given.image or "positive"


def describe(opened: Any, given: Data) -> dict[str, object]:
    first, second = _columns(given)
    said = given.column_values(first)
    return {
        "column": first,
        "image": second,
        "rows": len(said),
        "sample": tuple(str(s)[:200] for s in said[:3]),
    }


def rows(opened: Any, given: Data) -> list[Pair]:
    first, second = _columns(given)
    return [
        (str(one), str(other))
        for one, other in zip(given.column_values(first), given.column_values(second), strict=True)
        if one and other
    ]


def embedded(opened: Any, sentences: Sequence[str]) -> torch.Tensor:
    words = opened.words(list(sentences), return_tensors="pt", padding=True, truncation=True)
    first = next(opened.model.parameters())
    words = {key: value.to(first.device) for key, value in words.items()}
    hidden = opened.model(**words).last_hidden_state
    mask = words["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    mean = (hidden * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(mean.float(), dim=-1)


def loss(opened: Any, batch: list[Pair], seed: int) -> torch.Tensor:
    one = embedded(opened, [first for first, _ in batch])
    other = embedded(opened, [second for _, second in batch])
    scores = one @ other.T * SCALE
    return torch.nn.functional.cross_entropy(scores, torch.arange(len(batch), device=scores.device))


def measure(opened: Any, held_back: list[Pair]) -> float:
    return float(loss(opened, held_back, 0))


def _pair(given: object) -> Pair:
    # A row of the data is a pair; a test's text is two sentences, one on each line.
    if isinstance(given, str):
        one, _, other = given.partition("\n")
        return one, other
    pair: Pair = given  # type: ignore[assignment]
    return pair


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One output for each pair: how alike the model holds its two sentences, from -1 to 1.
    pairs = [_pair(each) for each in inputs]
    if not pairs:
        return []
    one = embedded(opened, [first for first, _ in pairs])
    other = embedded(opened, [second for _, second in pairs])
    alike = (one * other).sum(-1)
    return [
        {"input": f"{first} | {second}", "output": f"alike {float(score):.2f}"}
        for (first, second), score in zip(pairs, alike, strict=True)
    ]
