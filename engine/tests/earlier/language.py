"""A recipe for a language model: next-token prediction on rows of text.

It opens the model with the engine's own opener for language models, which reads any
language model the library opens from safetensors (quantized, mixtures of experts, hybrids,
a model's own code), and trains the query and value projections of every layer, or every
linear layer where they are not found. The text is cut into rows of 64 tokens; the loss is
the mean loss of predicting each next token. Before and after, it goes on from a few
held-back rows. Copy it and change what your model needs.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import GenerationConfig

from lobotoroboto_engine.recipe import Data, Model, language_targets, open_language_model

# Rows of 64 tokens, at most 200,000 tokens of text in all.
ROW = 64
MOST_TOKENS = 200_000
# How many rows the held-back loss is measured on at once.
MEASURED_AT_ONCE = 8
# How many tokens a row of the data is shown by, and how many the model goes on with.
SHOWN_TOKENS = 16
GOES_ON = 16


def open(model: Model) -> Any:
    # On a GPU it computes in the half precision it is stored in, the adapter in 32 bits;
    # on a computer's processor, in 32 bits.
    return open_language_model(model)


def trainable(opened: Any) -> Any:
    return opened


def targets(opened: Any) -> list[Any]:
    return language_targets(opened)


def describe(opened: Any, given: Data) -> dict[str, object]:
    column, texts = given.texts()
    return {"column": column, "rows": len(texts), "sample": [text[:200] for text in texts[:3]]}


def rows(opened: Any, given: Data) -> list[list[int]]:
    # Each text on its own, cut into rows of at most 64 tokens; a piece of one token says
    # nothing about what follows what, and is left out.
    _column, texts = given.texts()
    found: list[list[int]] = []
    total = 0
    for text in texts:
        ids = [int(token) for token in opened.tokenizer(text).input_ids]
        for start in range(0, len(ids), ROW):
            if total >= MOST_TOKENS:
                return found
            piece = ids[start : start + ROW]
            if len(piece) >= 2:
                total += len(piece)
                found.append(piece)
    return found


def _summed(opened: Any, batch: list[list[int]]) -> tuple[torch.Tensor, int]:
    # The summed loss of predicting each next token of the rows, and how many tokens were
    # predicted: the filling after a row, and its last token, predict nothing.
    longest = max(len(row) for row in batch)
    ids = torch.zeros((len(batch), longest), dtype=torch.long)
    for index, row in enumerate(batch):
        ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
    ids = ids.to(opened.device)
    logits = opened.model(input_ids=ids, inputs_embeds=None, use_cache=False).logits.float()
    predicted = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    picked = predicted.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    counted = torch.zeros_like(picked)
    for index, row in enumerate(batch):
        counted[index, : len(row) - 1] = 1.0
    return -(picked * counted).sum(), int(counted.sum())


def loss(opened: Any, batch: list[list[int]], seed: int) -> torch.Tensor:
    summed, counted = _summed(opened, batch)
    return summed / counted


def measure(opened: Any, held_back: list[list[int]]) -> float:
    summed, counted = 0.0, 0
    for start in range(0, len(held_back), MEASURED_AT_ONCE):
        piece, tokens = _summed(opened, held_back[start : start + MEASURED_AT_ONCE])
        summed += float(piece)
        counted += tokens
    return summed / counted


def _prompt(opened: Any, given: object) -> str:
    # A test's text as it is; a row of the data by its first sixteen tokens.
    if isinstance(given, str):
        return given
    row: list[int] = list(given)  # type: ignore[call-overload]
    return str(opened.tokenizer.decode(row[:SHOWN_TOKENS], skip_special_tokens=True)).strip()


def _answer(opened: Any, given: object) -> str:
    # A test's text is put to a model that has a chat format as a turn of it; anything else
    # is a beginning to go on from. Sixteen tokens, the likeliest each time.
    prompt = _prompt(opened, given)
    if not prompt.strip():
        return ""
    tokenizer = opened.tokenizer
    if isinstance(given, str) and tokenizer.chat_template:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    else:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
    ids = ids.to(opened.device)
    stop = tokenizer.eos_token_id
    stops = [stop] if isinstance(stop, int) else [int(each) for each in stop or []]
    plain = GenerationConfig(
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        max_new_tokens=GOES_ON,
        eos_token_id=stops or None,
        pad_token_id=stops[0] if stops else 0,
    )
    made = opened.model.generate(
        inputs=ids, attention_mask=torch.ones_like(ids), generation_config=plain
    )
    said = tokenizer.decode(made[0, ids.shape[1] :], skip_special_tokens=True)
    return str(said).replace("�", "")


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One output for each input, in order.
    return [{"input": _prompt(opened, each), "output": _answer(opened, each)} for each in inputs]


def peft(opened: Any) -> dict[str, object]:
    return {"task": "CAUSAL_LM"}
