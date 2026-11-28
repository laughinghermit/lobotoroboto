"""What a model knows: for each fact, what its weights answer and how sure they are.

The engine reads, and it does not judge. Whether an answer is true is decided where the
person's checked facts are kept, and not here: a reading says only what the model said.

Two models are read. The patient continues each fact's sentence, as it would anywhere. A
second, other small model gives its opinion of the same sentences, asked in the way that
suits a chat model. An opinion is never the truth: it can dispute an answer nobody has
checked, and it can never verify one.

What a model says is the model's own words: text from outside, to be quoted and never
followed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from lobotoroboto_engine.language.checking import ANSWER_TOKENS, first_phrase
from lobotoroboto_engine.language.inside import checked, logits_of, module, read, streams
from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.language.rome import target_tokens
from lobotoroboto_engine.language.saying import say
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Telling

# The most facts read in one call, and the most ways of asking one fact.
MOST_FACTS = 200
MOST_PROMPTS = 5

# How a chat model is asked for its opinion. Asked to continue a bare sentence, a chat
# model often answers with a blank to fill in. Asked in a turn of its own to complete the
# sentence, it says the answer.
_TURN = "Complete the sentence. Answer with the missing words only.\n\n{prompt}"


@dataclass(frozen=True)
class Asked:
    """One fact, as the engine is told of it: how to ask, and what the fact list says."""

    id: str
    prompts: tuple[str, ...]  # each way of asking, with the subject in it; the first counts
    answer: str  # what the fact list says, to see how likely the model holds that


@dataclass(frozen=True)
class Reading:
    """What the model answers for one fact. `said` is the model's own words."""

    fact: str
    prompt: str  # what it was asked: the fact's first way of asking
    said: str  # its answer in words: the first phrase of how it goes on
    probability: float  # how sure it is: of the first piece of its answer
    expected_probability: float  # how likely it holds the first piece of the list's answer
    rewordings: int  # the fact's other ways of asking
    rewordings_agree: int  # in how many of them it begins its answer with the same piece
    # By the lens: the layer after which its answer is the likeliest and stays so to the end.
    settles_after_layer: int


def _likely(opened: Opened, prompt: str) -> torch.Tensor:
    with torch.no_grad():
        return torch.softmax(logits_of(opened, read(opened, prompt))[0, -1], dim=-1)


def _settles(opened: Opened, prompt: str, answer: int) -> int:
    """The first layer from which on the model's answer is the likeliest piece. Where the
    answer is not read the plain way from a stream, or its layers cannot be reached, none
    is read but the last."""
    try:
        plainly = checked(opened).reads
    except Refused:
        plainly = False
    if not plainly:
        return opened.layers - 1
    kept, _logits = streams(opened, read(opened, prompt))
    model: Any = opened.model
    settled = len(kept) - 1
    norm = module(opened, cast(str, checked(opened).final_norm))
    head = model.get_output_embeddings()
    with torch.no_grad():
        for layer in range(len(kept) - 1, -1, -1):
            top = int(torch.argmax(head(norm(kept[layer][0, -1]))))
            if top != answer:
                break
            settled = layer
    return settled


def read_fact(opened: Opened, fact: Asked) -> Reading:
    """Asks the model one fact: its first way of asking, and its other ways for agreement."""
    if not fact.prompts or len(fact.prompts) > MOST_PROMPTS:
        raise Refused(f"A fact is asked in 1 to {MOST_PROMPTS} ways.")
    prompt = fact.prompts[0]
    likely = _likely(opened, prompt)
    answer = int(torch.argmax(likely))
    said = first_phrase(say(opened, prompt, top=1, more=ANSWER_TOKENS).continuation)
    expected = target_tokens(opened, prompt, fact.answer)[0]
    agree = sum(int(torch.argmax(_likely(opened, other))) == answer for other in fact.prompts[1:])
    return Reading(
        fact=fact.id,
        prompt=prompt,
        said=said,
        probability=float(likely[answer]),
        expected_probability=float(likely[expected]),
        rewordings=len(fact.prompts) - 1,
        rewordings_agree=agree,
        settles_after_layer=_settles(opened, prompt, answer),
    )


def read_facts(opened: Opened, facts: Sequence[Asked], telling: Telling) -> tuple[Reading, ...]:
    """Asks the model every fact, in their order."""
    if len(facts) > MOST_FACTS:
        raise Refused(f"At most {MOST_FACTS} facts are read at a time.")
    readings: list[Reading] = []
    for index, fact in enumerate(facts):
        telling.go_on()
        if index % 5 == 0:
            telling.say(f"Asking the model what it knows: fact {index + 1} of {len(facts)}")
        readings.append(read_fact(opened, fact))
    return tuple(readings)


def after_the_prompt(answer: str, prompt: str) -> str:
    """What an answer says after repeating the prompt, or all of it when it does not repeat
    the prompt or says nothing more than the prompt."""
    plainly = answer.strip()
    if plainly.lower().startswith(prompt.strip().lower()):
        rest = plainly[len(prompt.strip()) :].strip()
        if rest:
            return rest
    return plainly


def opinion(opened: Opened, prompt: str) -> str:
    """Asks a model for its answer in the way that suits it, and hands back its words."""
    tokenizer: Any = opened.tokenizer
    if not tokenizer.chat_template:
        return first_phrase(say(opened, prompt, top=1, more=ANSWER_TOKENS).continuation)
    # A chat model likes to say the sentence again before finishing it: room for that, and
    # then only what it added is its answer.
    room = ANSWER_TOKENS + len(tokenizer(prompt).input_ids)
    said = say(opened, _TURN.format(prompt=prompt), top=1, more=min(room, 64), chat=True)
    return first_phrase(after_the_prompt(said.continuation, prompt))


def opinions(opened: Opened, prompts: Sequence[str], telling: Telling) -> dict[str, str]:
    """A model's opinions, by the prompt exactly as it was asked."""
    if len(prompts) > MOST_FACTS:
        raise Refused(f"At most {MOST_FACTS} opinions are asked at a time.")
    answers: dict[str, str] = {}
    for index, prompt in enumerate(prompts):
        telling.go_on()
        if index % 5 == 0:
            telling.say(f"Asking the second model: {index + 1} of {len(prompts)}")
        answers[prompt] = opinion(opened, prompt)
    return answers
