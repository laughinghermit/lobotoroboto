"""Forgetting, a teaching in reverse, on the tiny model and made-up data files."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import Tiny, fetched_from
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import benchmarks, checkup, data, neutral, training
from lobotoroboto_engine.language.checkup import staged_over
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import LocalStore, sha256_of
from lobotoroboto_engine.work import Telling

KEY = "k" * 40
# What the model is to forget: a small repeated text.
FORGET = ["Hamlet was written by William Shakespeare. " * 12 for _ in range(12)]
_SENTENCES = [
    "The official language of Brazil is Portuguese.",
    "A doctor examines a model, proposes a change, and waits for a yes.",
    "The capital of Tanzania is Dodoma.",
    "The capital of Germany is Berlin.",
]
# The ordinary text a forgetting holds, in place of WikiText: each paragraph its own, and
# longer than the 80 bytes the check-up asks of one.
ORDINARY = [
    f"Paragraph {index}. " + " ".join(_SENTENCES[(index + part) % 4] for part in range(3))
    for index in range(120)
]
DATA = {
    "repo": "made-up/text",
    "revision": "1" * 40,
    "file": "data/train-00000-of-00001.parquet",
    "column": "text",
}
# How far the error on ordinary text may move in these tests: the engine's own limit, from
# which a forgetting is a finding. Five percent of perplexity, in nats.
BOUND = training.ORDINARY_LIMIT


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


@pytest.fixture
def column() -> Column:
    return Column("text", tuple(FORGET))


def forget(
    opened: Opened,
    store: LocalStore,
    column: Column,
    count: int,
    start: Start | None = None,
    ceiling: float | None = None,
    hold: float | None = None,
) -> training.ForgetStepped:
    return training.forget_steps(
        opened,
        store,
        column,
        ORDINARY,
        rank=4,
        learning_rate=1e-2,
        start=start or Start(0, None, None),
        count=count,
        ceiling=ceiling,
        hold=hold,
        telling=quiet(),
    )


def finish(
    opened: Opened, store: LocalStore, column: Column, adapter: str, merge: bool = True
) -> training.Forgotten:
    return training.forget_finish(
        opened, store, column, ORDINARY, rank=4, adapter=adapter, merge=merge, telling=quiet()
    )


def then(stepped: training.ForgetStepped) -> Start:
    return Start(stepped.step, stepped.adapter, stepped.optimizer)


def _no_hooks_left(opened: Opened) -> bool:
    return all(not module._forward_hooks for module in opened.model.modules())


# ---------------------------------------------------------------------------------------
# The ordinary text


def test_the_ordinary_text_is_none_the_checkup_reads(opened: Opened) -> None:
    tail = training.ordinary_paragraphs(opened, ORDINARY)
    assert tail
    assert tail == ORDINARY[len(ORDINARY) - len(tail) :]
    half = len(ORDINARY) // 2
    tests = checkup.fast_tests(opened, ORDINARY)
    # What the check-up reads of neutral text comes from the paragraphs before the tail.
    before_tail = ORDINARY[half : len(ORDINARY) - len(tail)]
    drift = neutral.rows_of(
        opened, before_tail, row=checkup.NEUTRAL_ROW, most=checkup.NEUTRAL_TOKENS
    )
    assert tests.neutral == tuple(tuple(row) for row in drift)
    assert len(training.ordinary_rows(opened, ORDINARY)) >= training.FEWEST_ROWS


def test_too_little_ordinary_text_is_refused(tiny: Tiny, opened: Opened, column: Column) -> None:
    assert training.too_few_ordinary([[1, 2]]) is not None
    with pytest.raises(Refused, match="ordinary text a forgetting holds makes only 0 rows"):
        training.forget_steps(
            opened,
            tiny.store,
            column,
            ORDINARY[:10],
            rank=4,
            learning_rate=1e-2,
            start=Start(0, None, None),
            count=1,
            ceiling=None,
            hold=None,
            telling=quiet(),
        )


# ---------------------------------------------------------------------------------------
# The loss


def test_over_the_ceiling_it_stops_pushing() -> None:
    def gradient(error: float) -> float:
        pushed = torch.tensor(error, requires_grad=True)
        held = torch.tensor(0.5, requires_grad=True)
        training.forgetting_loss(pushed, 2.0, held, ceiling=2.0, hold=3.0).backward()
        assert held.grad is not None
        assert float(held.grad) == 3.0
        assert pushed.grad is not None
        return float(pushed.grad)

    # Below the ceiling, twice the 2.0 it was, the error is pushed up.
    assert gradient(3.0) == -1.0
    # Over it, nothing pushes any more.
    assert gradient(4.5) == 0.0


def test_the_hold_is_the_divergence_of_what_the_model_says() -> None:
    before = torch.log_softmax(torch.tensor([[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]]), dim=-1)
    counted = torch.tensor([[1.0, 0.0]])
    # The same predictions: nothing moved. The second token does not count.
    other = torch.log_softmax(torch.tensor([[[1.0, 2.0, 3.0], [9.0, 0.0, 0.0]]]), dim=-1)
    assert float(training.divergence_of(before, other, counted)) == 0.0
    moved = torch.log_softmax(torch.tensor([[[3.0, 2.0, 1.0], [0.0, 0.0, 0.0]]]), dim=-1)
    expected = float((before[0, 0].exp() * (before[0, 0] - moved[0, 0])).sum())
    assert float(training.divergence_of(before, moved, counted)) == pytest.approx(expected)
    following = torch.tensor([[2, 0]])
    assert float(training.error_of(before, following, counted)) == pytest.approx(
        -float(before[0, 0, 2])
    )


def test_with_its_ceiling_where_the_error_is_a_forgetting_changes_nothing(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    # With nothing held either, nothing pulls: the ceiling alone decides, and it pushes
    # nothing where the error already is.
    stepped = forget(opened, tiny.store, column, 4, ceiling=1.0, hold=0.0)
    done = finish(opened, tiny.store, column, stepped.adapter)
    assert done.staged == ()
    assert done.held_back["with"] == done.held_back["without"]
    assert any("It did not forget." in finding for finding in done.findings)


def test_the_settings_are_refused_out_of_bounds() -> None:
    assert training.settings_of(None, None) == (training.CEILING, training.HOLD)
    with pytest.raises(Refused, match=r"The ceiling is between 1\.0 and 4\.0"):
        training.settings_of(0.5, None)
    with pytest.raises(Refused, match=r"The hold on ordinary text is between 0\.0 and 100\.0"):
        training.settings_of(None, 101.0)


# ---------------------------------------------------------------------------------------
# Forgetting


def test_it_forgets_the_text_and_holds_ordinary_text(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    own = {name: value.detach().clone() for name, value in opened.model.named_parameters()}
    stepped = forget(opened, tiny.store, column, 12)
    assert stepped.step == 12
    assert len(stepped.losses) == len(stepped.ordinary_losses) == 12
    assert stepped.losses[-1] > stepped.losses[0]
    assert sha256_of(tiny.store.adapter(stepped.adapter)) == stepped.adapter
    done = finish(opened, tiny.store, column, stepped.adapter)
    assert done.aim == "forget"
    error, ordinary = done.held_back, done.ordinary
    assert error["with"] > error["without"]
    assert error["merged"] > error["without"]
    assert abs(ordinary["with"] - ordinary["without"]) < BOUND
    assert abs(ordinary["merged"] - ordinary["without"]) < BOUND
    assert done.findings == ()
    assert len(done.staged) == 8
    assert {each.dtype for each in done.staged} == {"BF16"}
    assert done.relative_change > 0.0
    # What it names as merged is what the staged tensors give.
    _train, held = training.split(training.rows_of(opened, column.texts))
    with staged_over(opened, tiny.store, [Overlay(each.name, each.after) for each in done.staged]):
        assert training.held_back_loss(opened, held, quiet()) == error["merged"]
    # The open model ends as it began.
    assert _no_hooks_left(opened)
    assert not any(value.requires_grad for value in opened.model.parameters())
    now = dict(opened.model.named_parameters())
    assert all(torch.equal(now[name], value) for name, value in own.items())


def test_the_same_inputs_give_the_same_numbers_and_six_steps_are_three_and_three(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    six = forget(opened, tiny.store, column, 6)
    assert forget(opened, tiny.store, column, 6) == six
    three = forget(opened, tiny.store, column, 3)
    and_three = forget(opened, tiny.store, column, 3, then(three))
    assert three.losses + and_three.losses == six.losses
    assert three.ordinary_losses + and_three.ordinary_losses == six.ordinary_losses
    assert (and_three.adapter, and_three.optimizer) == (six.adapter, six.optimizer)
    assert finish(opened, tiny.store, column, six.adapter) == finish(
        opened, tiny.store, column, six.adapter
    )


def test_a_forgetting_is_never_kept_beside_the_model(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    stepped = forget(opened, tiny.store, column, 2)
    with pytest.raises(Refused) as refused:
        finish(opened, tiny.store, column, stepped.adapter, merge=False)
    assert refused.value.reason == (
        "A forgetting is always merged into the model: it is never kept beside it as an adapter."
    )


def test_an_adapter_or_a_state_of_the_other_aim_is_refused(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    forgot = forget(opened, tiny.store, column, 2)
    learned = training.steps(
        opened,
        tiny.store,
        column,
        rank=4,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    with pytest.raises(Refused, match="made by a teaching that learned, not by this one"):
        finish(opened, tiny.store, column, learned.adapter)
    with pytest.raises(Refused, match="made by a forgetting, not by this one"):
        training.finish(
            opened,
            tiny.store,
            column,
            rank=4,
            adapter=forgot.adapter,
            merge=False,
            telling=quiet(),
        )
    with pytest.raises(Refused, match="made by a forgetting, not by this one"):
        training.steps(
            opened,
            tiny.store,
            column,
            rank=4,
            learning_rate=1e-2,
            start=then(forgot),
            count=1,
            telling=quiet(),
        )
    with pytest.raises(Refused, match="made by a teaching that learned"):
        forget(opened, tiny.store, column, 1, Start(2, learned.adapter, learned.optimizer))


# ---------------------------------------------------------------------------------------
# The addresses


def model_of(tiny: Tiny) -> dict[str, Any]:
    return {
        "repo": tiny.repo,
        "revision": tiny.revision,
        "files": [
            {"path": file.path, "size": file.size, "sha256": file.sha256} for file in tiny.files
        ],
    }


def lines_of(client: TestClient, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        assert response.status_code == 200
        return [json.loads(line) for line in response.iter_lines() if line]


@pytest.fixture
def made_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import pyarrow.parquet  # noqa: PLC0415  (only for the tests that make data)

    path = tmp_path / "forget.parquet"
    writer: Any = pyarrow.parquet
    arrow: Any = pyarrow
    writer.write_table(arrow.table({"text": FORGET}), path)
    monkeypatch.setattr(benchmarks, "data_file", fetched_from(path))

    def lines(_store: LocalStore) -> list[str]:
        return ORDINARY

    monkeypatch.setattr(neutral, "lines", lines)
    listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")

    def listing(repo: str, revision: str | None) -> data.Listing:
        return data.Listing(repo, DATA["revision"], "cc-by-sa-3.0", False, (listed,), None)

    monkeypatch.setattr(data, "listing", listing)
    return path


def test_a_forgetting_comes_through_the_addresses(tiny: Tiny, made_up: Path) -> None:
    client = TestClient(create_app(tiny.store, KEY))
    model = model_of(tiny)
    looked = lines_of(
        client,
        "/train/look",
        {"model": model, "data": {"repo": DATA["repo"]}, "rank": 4, "aim": "forget"},
    )
    assert {"line": "Reading the ordinary text a forgetting holds"} in looked
    assert set(looked[-1]["done"]) == {"data", "tensors", "parameters", "why_not"}
    assert looked[-1]["done"]["why_not"] is None

    asked = {"model": model, "data": DATA, "rank": 4, "learning_rate": 0.01, "aim": "forget"}
    start = {"step": 0, "adapter": None, "optimizer": None}
    lines = lines_of(client, "/train/steps", {**asked, "from": start, "steps": 3})
    stepped = lines[-1]["done"]
    assert set(stepped) == {"step", "losses", "ordinary_losses", "adapter", "optimizer"}
    assert stepped["step"] == 3
    said = (
        f"Forgetting: step 3, error on the text {stepped['losses'][2]:.4f}, "
        f"on ordinary text {stepped['ordinary_losses'][2]:.4f}"
    )
    assert {"line": said} in lines

    plain = lines_of(client, "/say", {"model": model, "prompt": "Hamlet", "more": 2})[-1]
    finished = lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"]})
    done = finished[-1]["done"]
    assert set(done) == {
        "aim",
        "held_back",
        "ordinary",
        "staged",
        "relative_change",
        "findings",
        "ran",
    }
    assert set(done["held_back"]) == set(done["ordinary"]) == {"without", "with", "merged"}
    assert done["held_back"]["with"] > done["held_back"]["without"]
    assert {each["dtype"] for each in done["staged"]} == {"BF16"}
    refused = lines_of(
        client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": False}
    )
    assert refused[-1] == {
        "refused": "A forgetting is always merged into the model: it is never kept beside it "
        "as an adapter."
    }
    # A teaching that learns does not take a forgetting's adapter.
    learning = {key: value for key, value in asked.items() if key != "aim"}
    wrong = lines_of(client, "/train/finish", {**learning, "adapter": stepped["adapter"]})
    assert wrong[-1] == {"refused": "The adapter named was made by a forgetting, not by this one."}
    # The open model answers as it did before.
    assert lines_of(client, "/say", {"model": model, "prompt": "Hamlet", "more": 2})[-1] == plain


def test_what_is_asked_of_a_forgetting_has_to_be_well_formed(tiny: Tiny) -> None:
    client = TestClient(create_app(tiny.store, KEY))

    def status(path: str, body: dict[str, Any], headers: dict[str, str] | None = None) -> int:
        sent = {"x-engine-key": KEY} if headers is None else headers
        return client.post(path, json=body, headers=sent).status_code

    asked: dict[str, Any] = {"model": model_of(tiny), "data": DATA, "steps": 1}
    start = {"step": 0, "adapter": None, "optimizer": None}
    forgetting = {**asked, "from": start, "aim": "forget"}
    assert status("/train/steps", {**forgetting, "aim": "unlearn"}) == 422
    assert status("/train/steps", {**forgetting, "ceiling": 0.5}) == 422
    assert status("/train/steps", {**forgetting, "ceiling": 4.5}) == 422
    assert status("/train/steps", {**forgetting, "hold": -1}) == 422
    assert status("/train/steps", {**forgetting, "hold": 101}) == 422
    # A teaching that learns is not given a forgetting's settings.
    assert status("/train/steps", {**asked, "from": start, "ceiling": 2.0}) == 422
    assert status("/train/steps", {**asked, "from": start, "hold": 1.0}) == 422
    assert status("/train/steps", forgetting, headers={}) == 401
    assert status("/train/finish", {**asked, "aim": "forget", "adapter": "a" * 64}, {}) == 401
