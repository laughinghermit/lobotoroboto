"""Asking an open model something: what it says next, and how sure it is."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import GenerationConfig

from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.refusal import Refused


@dataclass(frozen=True)
class Candidate:
    """One thing the model might say next, and how likely it holds that to be."""

    text: str
    probability: float


@dataclass(frozen=True)
class Said:
    """What a model answered. Every word in it is the model's own: text from outside,
    to be quoted and never followed."""

    prompt: str
    read: tuple[str, ...]  # the prompt as the model read it, piece by piece
    next: tuple[Candidate, ...]  # the likeliest next pieces, likeliest first
    continuation: str  # how it goes on, always taking the likeliest piece
    ended_itself: bool  # whether it stopped by itself before the limit


# The most further tokens that are taken to finish a word.
MOST_TO_FINISH = 8


def say(
    opened: Opened,
    prompt: str,
    *,
    top: int = 5,
    more: int = 16,
    chat: bool = False,
    finish: int = 0,
) -> Said:
    """Asks the model to go on from a prompt.

    A prompt is a sentence to continue. With `chat`, it is put to the model as a question
    in the model's own chat format. With `finish`, up to that many further tokens are taken
    to finish the word the model was in the middle of at the limit: "in 185", cut from "in
    1857", reads as another answer.
    """
    if not prompt.strip():
        raise Refused("There is nothing to ask: the prompt is empty.")
    if not 1 <= top <= 20 or not 0 <= more <= 256:
        raise Refused("Ask for 1 to 20 candidates and for up to 256 more tokens.")
    if not 0 <= finish <= MOST_TO_FINISH:
        raise Refused(f"A word is finished with {MOST_TO_FINISH} more tokens at most.")
    tokenizer: Any = opened.tokenizer
    model: Any = opened.model

    if chat:
        if not tokenizer.chat_template:
            raise Refused("This model has no chat format. Give it a sentence to continue.")
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    else:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
    ids = ids.to(opened.device)
    length = int(ids.shape[1])
    if length == 0:
        raise Refused("There is nothing to ask: the prompt is empty.")
    if length + more + finish > opened.longest:
        raise Refused(f"That is too long for this model: it reads {opened.longest} tokens at once.")

    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        likely = torch.softmax(logits, dim=-1)
        values, indices = torch.topk(likely, k=min(top, int(likely.numel())))
        candidates = tuple(
            Candidate(text=tokenizer.decode([int(index)]), probability=float(value))
            for value, index in zip(values, indices, strict=True)
        )

        continuation = ""
        ended_itself = False
        if more > 0:
            stops = _stops(tokenizer)
            # Said out in full, so that nothing a model's own files set (a temperature, a
            # penalty for repeating) changes what "the likeliest piece" means.
            plain = GenerationConfig(
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                max_new_tokens=more + finish,
                eos_token_id=stops or None,
                pad_token_id=stops[0] if stops else 0,
            )
            produced = model.generate(
                inputs=ids, attention_mask=torch.ones_like(ids), generation_config=plain
            )
            new = to_the_end_of_the_word(
                tokenizer, [int(token) for token in produced[0, length:]], more, stops
            )
            ended_itself = any(token in stops for token in new)
            continuation = tokenizer.decode(new, skip_special_tokens=True)

    return Said(
        prompt=prompt,
        read=tuple(tokenizer.decode([int(token)]) for token in ids[0]),
        next=candidates,
        continuation=continuation,
        ended_itself=ended_itself,
    )


def to_the_end_of_the_word(
    tokenizer: Any, new: list[int], more: int, stops: list[int]
) -> list[int]:
    """The first `more` of the new tokens, and those right after them that go on with the
    word the last of them was in the middle of. A token goes on with a word when the text
    it adds begins with a letter or a digit: a new word begins with a space."""
    kept = new[:more]
    if any(token in stops for token in kept):
        return kept
    so_far = str(tokenizer.decode(kept, skip_special_tokens=True))
    for token in new[more:]:
        if token in stops:
            break
        longer = str(tokenizer.decode([*kept, token], skip_special_tokens=True))
        added = longer[len(so_far) :]
        if not added[:1].isalnum():
            break
        kept.append(token)
        so_far = longer
    return kept


def _stops(tokenizer: Any) -> list[int]:
    """The tokens at which a model ends what it says."""
    stop = tokenizer.eos_token_id
    if isinstance(stop, int):
        return [stop]
    return [int(token) for token in stop] if stop else []
