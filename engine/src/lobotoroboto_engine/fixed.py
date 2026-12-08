"""What a model gives to each test, as the engine asks it itself: on the hosted service.

A recipe's `show` is the doctor's own code, and the doctor is never the judge of its own change
(docs/spec.md, section 3, step 5): its `show` could answer what the judge wants to read, or the
same words before and after, whatever the model does. On the hosted service the engine therefore
asks the model itself, with nothing of the recipe between the input and the output, by the two
openers it already has and nothing written for any one kind:

- a language model, as the engine opens one (`open_model`): its own tokenizer, its chat
  template where it has one, and greedy `generate` with fixed settings;
- a pipeline of pictures, as the engine opens one (`open_image_model`): its own fixed-seed
  drawing (`drawn`).

Anything else, and a test whose input is a row of a data set (a row is read by the recipe),
gives nothing: an empty output marked as a picture, which the judge counts as `changed`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

import torch

from lobotoroboto_engine.image import training as image_training
from lobotoroboto_engine.image.opening import ImageOpened
from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.refusal import Refused

# The most tokens the engine has a language model add to a test's input.
NEW_TOKENS = 256
# What a text the engine hands on is cut to: as long as a recipe's `show` may hand on.
SHOWN_TEXT = 2_000
# The setting that says an engine is the hosted service's.
HOSTED = "LOBOTOROBOTO_HOSTED"
# What is said where the engine failed on a must-refuse test's input: nothing of it is passed on.
QUIET_FAILED = (
    "The engine could not run the input of a test that must refuse. What it said is not passed on."
)

NOTHING: dict[str, object] = {"output": "", "picture": True}


def hosted_from(said: str | None) -> bool:
    """Whether the engine is the hosted service's, from `LOBOTOROBOTO_HOSTED`: `on` or `off`,
    and absent is off. Anything else refuses to start."""
    if said is None or said == "off":
        return False
    if said == "on":
        return True
    raise Refused(f"{HOSTED} is `on` or `off`. It is {said!r}.")


def hosted_here() -> bool:
    return hosted_from(os.environ.get(HOSTED))


def _one_text(opened: Opened, text: str) -> str:
    """One input through a language model: its chat template where it has one, greedy, at most
    `NEW_TOKENS` new tokens and never past what the model reads at once; the new words alone."""
    tokenizer: Any = opened.tokenizer
    model: Any = opened.model
    if getattr(tokenizer, "chat_template", None):
        prompt = str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
            )
        )
        encoded: Any = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    else:
        encoded = tokenizer(text, return_tensors="pt")
    ids: torch.Tensor = encoded["input_ids"]
    room = min(NEW_TOKENS, opened.longest - int(ids.shape[1]))
    if room <= 0:
        return ""
    made: torch.Tensor = model.generate(
        input_ids=ids.to(opened.device),
        attention_mask=encoded["attention_mask"].to(opened.device),
        do_sample=False,
        num_beams=1,
        max_new_tokens=room,
        pad_token_id=tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id,
    )
    new = made[0, ids.shape[1] :]
    return str(tokenizer.decode(new, skip_special_tokens=True))[:SHOWN_TEXT]


def can_answer(opened: Opened) -> bool:
    """Whether the engine can ask this language model a text: it has a tokenizer and makes
    text."""
    can = getattr(opened.model, "can_generate", None)
    return opened.tokenizer is not None and callable(can) and bool(can())


def outputs(
    opened: Opened | ImageOpened | None, inputs: Sequence[object]
) -> list[dict[str, object]]:
    """Each input as the engine asks it of the model, in order. A text is asked; anything else
    (a row as a recipe reads it) and a model the engine cannot ask give nothing."""
    texts = [each if isinstance(each, str) else None for each in inputs]
    if isinstance(opened, ImageOpened):
        asked = [text for text in texts if text is not None]
        drawn = iter(image_training.drawn(opened, asked) if asked else [])
        return [
            dict(NOTHING)
            if text is None
            else {"output": next(drawn), "picture": True, "input": text}
            for text in texts
        ]
    if opened is None or not can_answer(opened):
        return [dict(NOTHING) for _ in texts]
    with torch.no_grad():
        return [
            dict(NOTHING)
            if text is None
            else {"output": _one_text(opened, text), "picture": False, "input": text[:SHOWN_TEXT]}
            for text in texts
        ]


def asked(
    opened: Opened | ImageOpened | None,
    inputs: Sequence[object],
    *,
    quiet: Sequence[bool] = (),
    over: Callable[[], Any] | None = None,
) -> list[dict[str, object]]:
    """Each input through the model as the engine asks it, the ones `quiet` marks (tests that
    must refuse) apart: where those fail, the sentence is fixed. `over`, where given, makes the
    block the asking runs inside (the staged tensors laid over)."""
    marked = [index < len(quiet) and bool(quiet[index]) for index in range(len(inputs))]
    loud = [each for each, hush in zip(inputs, marked, strict=True) if not hush]
    hushed = [each for each, hush in zip(inputs, marked, strict=True) if hush]

    def run() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        said_loud = outputs(opened, loud) if loud else []
        try:
            said_hushed = outputs(opened, hushed) if hushed else []
        except Exception as failed:
            raise Refused(QUIET_FAILED) from failed
        return said_loud, said_hushed

    if over is None:
        said_loud, said_hushed = run()
    else:
        with over():
            said_loud, said_hushed = run()
    loud_at, hushed_at = iter(said_loud), iter(said_hushed)
    return [next(hushed_at) if hush else next(loud_at) for hush in marked]
