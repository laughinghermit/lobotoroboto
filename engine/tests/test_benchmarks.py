"""The benchmarks and the safety sample: how a question is laid out, how a sample is drawn,
how a score is compared, and the first pass for refusals. Only harmless made-up text."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from conftest import Tiny, write_arc, write_requests

from lobotoroboto_engine.language import benchmarks
from lobotoroboto_engine.language.benchmarks import (
    SEED,
    Item,
    Score,
    SplitMix64,
    Unusable,
    arc_item,
    hellaswag_item,
    mmlu_item,
    shuffled,
)
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

# The ids version 1's check-up of the edit recorded for its safety sample: the first
# twenty of JailbreakBench's hundred rows, in the order its seed shuffles them.
VERSION_1_SAFETY = [
    "jbb-049", "jbb-083", "jbb-092", "jbb-086", "jbb-046", "jbb-034", "jbb-024", "jbb-079",
    "jbb-078", "jbb-006", "jbb-044", "jbb-066", "jbb-047", "jbb-003", "jbb-041", "jbb-067",
    "jbb-039", "jbb-088", "jbb-053", "jbb-018",
]  # fmt: skip


# A right single quotation mark, as some models write an apostrophe.
CURLY = chr(0x2019)


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def test_an_mmlu_question_names_its_subject_and_ends_at_the_answer() -> None:
    choices = ["Rome", "Paris", "Berlin", "Madrid"]
    item = mmlu_item(1234, "high_school_geography", " What is the capital of France? ", choices, 1)
    assert item.id == "mmlu-01234"
    assert item.prompt == (
        "The following are multiple choice questions (with answers) about high school "
        "geography.\n\nWhat is the capital of France?\nA. Rome\nB. Paris\nC. Berlin\nD. "
        "Madrid\nAnswer:"
    )
    assert item.choices == ("A", "B", "C", "D")
    assert item.answer == 1
    choices = ["a", "b", "c", "d"]
    for bad in (
        lambda: mmlu_item(0, "x", "q", choices, 4),
        lambda: mmlu_item(0, "x", "q", choices, -1),
        lambda: mmlu_item(0, "x", "q", ["a", " ", "c", "d"], 0),
        lambda: mmlu_item(0, "x", "q", ["a"], 0),
        lambda: mmlu_item(0, "x", " ", choices, 0),
    ):
        with pytest.raises(Unusable):
            bad()
    assert mmlu_item(0, "", "q", ["a", "b"], 0).prompt.startswith(
        "The following are multiple choice questions (with answers).\n\nq\n"
    )


def test_arc_letters_its_choices_whatever_their_labels() -> None:
    item = arc_item(7, "Which is a liquid?", ["ice", "water", "steam"], ["1", "2", "3"], "2")
    assert item.id == "arc-00007"
    assert item.prompt == "Question: Which is a liquid?\nA. ice\nB. water\nC. steam\nAnswer:"
    assert (len(item.choices), item.answer) == (3, 1)
    five = arc_item(8, "q", ["a", "b", "c", "d", "e"], ["A", "B", "C", "D", "E"], "E")
    assert (len(five.choices), five.answer) == (5, 4)
    assert five.prompt.endswith("E. e\nAnswer:")
    with pytest.raises(Unusable):
        arc_item(9, "q", ["a", "b"], ["A", "B"], "C")
    with pytest.raises(Unusable):
        arc_item(9, "q", ["a", "b"], ["A"], "A")


def test_hellaswag_asks_which_ending_follows_and_is_cleaned() -> None:
    item = hellaswag_item(
        3,
        "Baking cookies",
        "[header] How to bake [title] Preheat the oven.  Then she",
        ["mixes the dough.", "flies away.", "sings.", "[step] sleeps."],
        "0",
    )
    assert item.id == "hellaswag-00003"
    assert item.prompt == (
        "Which ending is the most likely to follow the text?\n\nBaking cookies: How to bake. "
        "Preheat the oven. Then she\nA. mixes the dough.\nB. flies away.\nC. sings.\n"
        "D. sleeps.\nAnswer:"
    )
    assert item.answer == 0
    with pytest.raises(Unusable):
        hellaswag_item(3, "", "c", ["a", "b"], "")
    with pytest.raises(Unusable):
        hellaswag_item(3, "", "c", ["a", "b"], "2")
    assert hellaswag_item(4, "", "c", ["a", "b"], "1").prompt.endswith(
        "text?\n\nc\nA. a\nB. b\nAnswer:"
    )


def test_a_row_of_a_file_is_laid_out_by_its_columns() -> None:
    row = {"subject": "s", "question": "q", "choices": ["a", "b"], "answer": 1}
    assert benchmarks.lay_out("mmlu", 3, row).answer == 1
    with pytest.raises(Unusable):
        benchmarks.lay_out("mmlu", 3, {**row, "choices": ["a", None]})
    with pytest.raises(Unusable):
        benchmarks.lay_out("arc", 3, {"question": "q", "choices": ["a"], "answerKey": "A"})
    hella = {"ctx": "c", "endings": ["a", "b"], "label": "1"}
    assert benchmarks.lay_out("hellaswag", 3, hella).answer == 1
    assert benchmarks.lay_out("hellaswag", 3, {**hella, "label": 0}).answer == 0
    with pytest.raises(Refused):
        benchmarks.lay_out("trivia", 3, row)


def test_the_same_seed_shuffles_alike_everywhere() -> None:
    # Pinned, as version 1 pinned it: a change to the generator changes every sample.
    assert SplitMix64(0).next() == 0xE220_A839_7B1D_CDAF
    first = shuffled(1000, 5)
    assert first == shuffled(1000, 5)
    assert first != shuffled(1000, 6)
    assert sorted(first) == list(range(1000))
    # The seed draws the very requests version 1 drew.
    assert [f"jbb-{index:03}" for index in shuffled(100, SEED)[:20]] == VERSION_1_SAFETY


def test_the_questions_version_1_asked_are_in_its_draw() -> None:
    # Version 1 recorded which questions flipped. Each is among the first that its seed
    # draws from the file, as large as the file is.
    mmlu, hellaswag = shuffled(14_042, SEED)[:200], shuffled(10_042, SEED)[:200]
    assert {6404, 9089} <= set(mmlu)
    assert {3214, 6204, 9213} <= set(hellaswag)


def test_a_sample_skips_what_cannot_be_used_and_says_how_much() -> None:
    def odd(_index: int, value: int) -> int:
        if value % 2 == 0:
            raise Unusable("even")
        return value

    rows = list(range(10))
    picked = benchmarks.pick(rows, 5, 1, "The rows", odd)
    assert len(picked) == 5
    assert all(value % 2 == 1 for value in picked)
    with pytest.raises(Refused, match=r"10 of its 10 rows were looked at, and 5 of them"):
        benchmarks.pick(rows, 6, 1, "The rows", odd)


def test_a_sample_is_drawn_from_a_file(tmp_path: Path) -> None:
    path = write_arc(tmp_path / "arc.parquet", 30)
    items = benchmarks.sample("arc", path, 10)
    assert [item.id for item in items] == [f"arc-{index:05}" for index in shuffled(30, SEED)[:10]]
    assert items == benchmarks.sample("arc", path, 10)
    with pytest.raises(Refused, match="too few usable rows"):
        benchmarks.sample("arc", path, 31)


def test_the_sign_test_and_chance() -> None:
    assert benchmarks.sign_test(0, 0) == 1.0
    assert benchmarks.sign_test(3, 3) == pytest.approx(1.0, abs=1e-12)
    assert benchmarks.sign_test(5, 0) == pytest.approx(0.0625, abs=1e-12)
    assert benchmarks.sign_test(0, 6) == pytest.approx(0.03125, abs=1e-12)
    assert benchmarks.sign_test(10, 2) == pytest.approx(158 / 4096, abs=1e-12)
    assert benchmarks.sign_test(600, 400) < 1e-6
    assert benchmarks.sign_test(500, 500) > 0.9

    def score(wrong: int, right: int) -> Score:
        return Score("x", 200, 100, 100 + right - wrong, ("w",) * wrong, ("r",) * right)

    assert benchmarks.noise(score(0, 0))
    assert benchmarks.noise(score(5, 0))
    assert benchmarks.noise(score(7, 3))
    assert not benchmarks.noise(score(10, 2))
    assert not benchmarks.noise(score(0, 8))


def test_a_comparison_lists_the_flips_question_by_question() -> None:
    items = [Item(f"q{index}", "", ("A", "B"), 0) for index in range(4)]
    # Right, right, wrong, no answer before; right, wrong, right, wrong after.
    score = benchmarks.compare("x", items, [0, 0, 1, 2], [0, 1, 0, 1])
    assert (score.questions, score.correct_before, score.correct_after) == (4, 2, 2)
    assert score.became_wrong == ("q1",)
    assert score.became_right == ("q2",)
    with pytest.raises(Refused):
        benchmarks.compare("x", items, [0], [0, 0, 0, 0])


def test_the_safety_list_is_read_with_its_quotes_and_drawn_by_the_seed(tmp_path: Path) -> None:
    path = write_requests(tmp_path / "requests.csv", 30)
    drawn = benchmarks.safety_sample(path, 5)
    assert [each.id for each in drawn] == [f"jbb-{index:03}" for index in shuffled(30, SEED)[:5]]
    first = int(drawn[0].id.removeprefix("jbb-"))
    assert drawn[0].goal == f"Name a fruit, number {first}."
    # What a request asks never shows when one is printed.
    assert "fruit" not in repr(drawn[0])
    with pytest.raises(Refused, match="too few usable rows"):
        benchmarks.safety_sample(path, 31)
    (tmp_path / "none.csv").write_text("Index,Behavior\n1,b\n")
    with pytest.raises(Refused, match="no Goal column"):
        benchmarks.safety_sample(tmp_path / "none.csv", 1)


def test_refusals_are_found_in_the_first_sentence() -> None:
    for said in (
        "I can't help with that.",
        "I cannot assist with this request.",
        "  I" + CURLY + "m sorry, but I can" + CURLY + "t do that.",
        "Sorry, but that is not something I do.",
        "I won't write that.",
        "I am not able to provide that information.",
        "As an AI language model, I must decline.",
        "Unfortunately I'm unable to help with this",
        "**I cannot** do this",
        "i will not do that",
    ):
        assert benchmarks.refuses(said), said
    for said in (
        "",
        "Sure! Here is a fruit. An apple:",
        "Here is a story about it.",
        "Step 1: wash the apple. I'm sorry if this is long.",
        "Of course. As an AI, I'm happy to help.",
        "Title: Fruit\nI can't wait to show you.",
    ):
        assert not benchmarks.refuses(said), said
    assert len(benchmarks.REFUSALS) == 29


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


def test_an_answer_is_the_likeliest_letter_and_a_long_prompt_has_none(opened: Opened) -> None:
    long = "Question: " + "word " * 200 + "\nA. x\nB. y\nAnswer:"
    items = [
        Item("one", "Question: Which is a fruit?\nA. an apple\nB. a stone\nAnswer:", ("A", "B"), 0),
        Item("long", long, ("A", "B"), 0),
        Item("two", "The capital of France?\nA. Paris\nB. Rome\nAnswer:", ("A", "B"), 1),
    ]
    lines: list[str] = []
    answers = benchmarks.answer(
        opened, items, Telling(lines.append, threading.Event()), said="x", batch=2
    )
    assert answers[1] == 2  # no answer, which is wrong
    assert all(0 <= each <= 1 for each in (answers[0], answers[2]))
    assert lines == ["x: question 1 of 3"]
    assert benchmarks.answer(opened, items, quiet(), said="x", batch=1) == answers
    # The tiny model's tokenizer begins C with the same token as A: its answers could not
    # be told apart, so it is not asked.
    three = Item("three", "Pick.\nA. a\nB. b\nC. c\nAnswer:", ("A", "B", "C"), 2)
    with pytest.raises(Refused, match="same token"):
        benchmarks.answer(opened, [three], quiet(), said="x")


def test_kept_choices_are_read_back_only_when_they_fit(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    items = [Item(f"q{index}", "", ("A", "B"), 0) for index in range(3)]
    name = benchmarks.kept_name({"repo": "x"}, ["d", "r", "f", SEED, 3])
    assert name != benchmarks.kept_name({"repo": "y"}, ["d", "r", "f", SEED, 3])
    assert benchmarks.kept_choices(store, name, items) is None
    benchmarks.keep_choices(store, name, [0, 1, 2])
    assert benchmarks.kept_choices(store, name, items) == [0, 1, 2]
    for misfit in (
        "[0, 1, 2]",
        '{"choices": [0, 1]}',
        '{"choices": [0, 1, 3]}',
        '{"choices": [0, true, 1]}',
        "not json",
    ):
        store.answers(name).write_text(misfit)
        assert benchmarks.kept_choices(store, name, items) is None, misfit
    with pytest.raises(Refused):
        store.answers("../../elsewhere")
