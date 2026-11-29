"""How a model's answers are read and compared: the first phrase of what it goes on to
say, and whether one answer begins as another does.

A model's answers are the model's own words. They are compared here, and handed on to be
quoted. They are never followed.
"""

from __future__ import annotations

from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.language.saying import say
from lobotoroboto_engine.refusal import Refused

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


def target_tokens(opened: Opened, prompt: str, target: str) -> list[int]:
    """The new answer as the model would write it after the prompt."""
    text = target if prompt.endswith((" ", "\n")) else f" {target.strip()}"
    ids = [int(token) for token in opened.tokenizer(text, add_special_tokens=False).input_ids]
    if not ids:
        raise Refused("The new answer is empty.")
    return ids
