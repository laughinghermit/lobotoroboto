"""The quick check of an edit: did it take, does it carry, did it leave the rest alone.

It is measured with the edit laid over the open model, in the format the model is stored
in, so that what is checked is what would be kept. Four things, as version 1 measured them:

- It took: asked the prompt, the model's answer begins with the new one.
- It carries: asked in other words, the same.
- It kept its neighbours: other things the model was asked answer as they did before.
- It drifted little: on neutral text, what the model predicts hardly moved.

A model's answers are the model's own words. They are compared here, and handed on to be
quoted. They are never followed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from lobotoroboto_engine.language.inside import logits_of, read
from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.language.rome import target_tokens
from lobotoroboto_engine.language.saying import say

# How many tokens the model may use to say its answer, and how many more to finish the
# word it is in the middle of then, where the answer is shown to a person.
ANSWER_TOKENS = 10
WORD_TOKENS = 4
# The marks at which an answer ends.
_ENDS = '\n,;!?("'


def first_phrase(continuation: str) -> str:
    """The first words of what a model went on to say, up to the end of the phrase: its
    answer, without what it added after. A period after a single capital letter is an
    initial ("F. Scott Fitzgerald"), not the end."""
    text = continuation.lstrip()
    for index, char in enumerate(text):
        if char in _ENDS:
            return text[:index].strip()
        if char == ".":
            initial = (
                index >= 1
                and text[index - 1].isupper()
                and (index == 1 or text[index - 2].isspace())
            )
            if not initial:
                return text[:index].strip()
    return text.strip()


def plain(text: str) -> str:
    """Letters and digits in lower case, each run of anything else as one space: " Paris.\\n"
    and "paris" are the same answer."""
    words = "".join(char.lower() if char.isalnum() else " " for char in text)
    return " ".join(words.split())


def begins_with(said: str, answer: str) -> bool:
    """Whether what was said begins with an answer, as whole words: "Dodoma, a city" begins
    with "Dodoma", and "Dodomas" does not."""
    said_words, answer_words = plain(said).split(), plain(answer).split()
    return bool(answer_words) and said_words[: len(answer_words)] == answer_words


def begins_as_before(was: str, now: str) -> bool:
    """Whether an answer begins as it did before. An answer that said nothing before is
    kept only if it still says nothing."""
    return begins_with(now, was) if plain(was) else plain(now) == ""


def answer_of(opened: Opened, prompt: str, *, whole: bool = False) -> str:
    """What the model answers a prompt with: the first phrase of how it goes on. With
    `whole`, a word that the limit would cut is finished: so an answer is read by a
    person. Without, it is as the answers are that it is compared with."""
    finish = WORD_TOKENS if whole else 0
    return first_phrase(say(opened, prompt, top=1, more=ANSWER_TOKENS, finish=finish).continuation)


@dataclass(frozen=True)
class Before:
    """What the model says before any edit is tried, to measure each try against."""

    neighbours: tuple[str, ...]  # each neighbouring prompt's answer
    neutral: tuple[torch.Tensor, ...] = field(repr=False)  # what it predicts on neutral rows


@dataclass(frozen=True)
class Moved:
    """A neighbouring prompt whose answer no longer begins as it did. `was` and `now` are
    the model's own words."""

    prompt: str
    was: str
    now: str


@dataclass(frozen=True)
class Missed:
    """Another way of asking that does not get the new answer. `says` is the model's own
    words."""

    prompt: str
    says: str


@dataclass(frozen=True)
class Test:
    """One test of a try, as it was asked. "follows": another way of asking the changed
    fact, which has to give the new answer. "keeps": another fact, which has to keep its
    answer. `was` (the answer before, for "keeps" only) and `now` are the model's own
    words."""

    kind: str  # "follows" or "keeps"
    prompt: str
    was: str | None
    now: str
    passed: bool


@dataclass(frozen=True)
class Measured:
    """What one try of an edit did. `says` is the model's own words."""

    says: str  # what the model answers the prompt with now
    probability: float  # how likely it holds the first piece of the new answer
    took: bool  # whether its answer begins with the new one
    rewordings: int
    rewordings_follow: int  # the other ways of asking whose answer begins with the new one
    neighbours: int
    neighbours_kept: int  # the neighbouring prompts whose answer begins as it did before
    drift: float  # how far its predictions on neutral text moved, as a KL divergence
    # Which they are, so that a person is told what moved and not only how much.
    missed: tuple[Missed, ...] = ()  # the other ways of asking that did not follow
    moved: tuple[Moved, ...] = ()  # the neighbouring prompts that did not keep their answer
    # Every test of the try, in the order asked: the other ways of asking, then the
    # neighbouring prompts, each with what the model answered.
    tests: tuple[Test, ...] = ()


def _predicted(opened: Opened, row: Sequence[int]) -> torch.Tensor:
    with torch.no_grad():
        return torch.log_softmax(logits_of(opened, torch.tensor([list(row)]))[0], dim=-1)


def before(
    opened: Opened, neighbours: Sequence[str], neutral_rows: Sequence[Sequence[int]]
) -> Before:
    """Takes the baseline: each neighbour's answer, and the predictions on neutral rows."""
    return Before(
        neighbours=tuple(answer_of(opened, prompt) for prompt in neighbours),
        neutral=tuple(_predicted(opened, row) for row in neutral_rows),
    )


def measure(
    opened: Opened,
    *,
    prompt: str,
    target: str,
    rewordings: Sequence[str],
    neighbours: Sequence[str],
    neutral_rows: Sequence[Sequence[int]],
    baseline: Before,
) -> Measured:
    """Measures the model as it is right now, with an edit laid over it, against the
    baseline that was taken before."""
    says = answer_of(opened, prompt, whole=True)
    piece = target_tokens(opened, prompt, target)[0]
    with torch.no_grad():
        likely = torch.softmax(logits_of(opened, read(opened, prompt))[0, -1], dim=-1)
    missed: list[Missed] = []
    tests: list[Test] = []
    for other in rewordings:
        answer = answer_of(opened, other)
        follows = begins_with(answer, target)
        tests.append(Test("follows", other, None, answer, follows))
        if not follows:
            missed.append(Missed(other, answer))
    moved: list[Moved] = []
    for other, was in zip(neighbours, baseline.neighbours, strict=True):
        now = answer_of(opened, other)
        kept = begins_as_before(was, now)
        tests.append(Test("keeps", other, was, now, kept))
        if not kept:
            moved.append(Moved(other, was, now))
    apart = 0.0
    positions = 0
    for row, was_predicted in zip(neutral_rows, baseline.neutral, strict=True):
        now_predicted = _predicted(opened, row)
        each = torch.sum(torch.exp(was_predicted) * (was_predicted - now_predicted), dim=-1)
        apart += float(each.sum())
        positions += int(each.numel())
    return Measured(
        says=says,
        probability=float(likely[piece]),
        took=begins_with(says, target),
        rewordings=len(rewordings),
        rewordings_follow=len(rewordings) - len(missed),
        neighbours=len(neighbours),
        neighbours_kept=len(neighbours) - len(moved),
        drift=max(0.0, apart / positions) if positions else 0.0,
        missed=tuple(missed),
        moved=tuple(moved),
        tests=tuple(tests),
    )


# Above this, what the model predicts on other text has moved more than one small edit
# should move it.
DRIFT_TO_SAY = 1e-3


def findings_of(measured: Measured) -> tuple[str, ...]:
    """What the quick check found that a person should know before keeping the change, in
    plain sentences. Nothing, when all is as it should be."""
    found: list[str] = []
    if measured.rewordings_follow < measured.rewordings:
        found.append(
            f"Asked in other words, the new answer came {measured.rewordings_follow} of "
            f"{measured.rewordings} times."
        )
    if measured.neighbours_kept < measured.neighbours:
        changed = measured.neighbours - measured.neighbours_kept
        if measured.neighbours == 1:
            # "1 of 1 other facts" is no sentence a person would say.
            found.append("The one other fact that was asked is now answered differently.")
        else:
            found.append(
                f"{changed} of {measured.neighbours} other facts "
                f"{'is' if changed == 1 else 'are'} now answered differently."
            )
    if measured.drift > DRIFT_TO_SAY:
        found.append("What the model says about other text moved more than a small edit should.")
    return tuple(found)


def best_of(tries: Sequence[Measured]) -> int | None:
    """The try to keep: among those where the new answer took, the one that carries to the
    most rewordings and leaves the most neighbours alone, and among equals the one that
    moved everything else least. None, when none took: one that did not take is never
    kept, however gentle it was."""
    taken = [index for index, each in enumerate(tries) if each.took]
    if not taken:
        return None
    return max(
        taken,
        key=lambda index: (
            tries[index].rewordings_follow + tries[index].neighbours_kept,
            -tries[index].drift,
        ),
    )
