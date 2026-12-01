"""Training a LoRA on the tiny model, on made-up data files. Nothing here reaches the Hub."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from conftest import Tiny, by_recipe, fetched_from
from huggingface_hub.errors import RepositoryNotFoundError

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import data, training
from lobotoroboto_engine.language.data import Column, Listing
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore, sha256_of
from lobotoroboto_engine.work import Telling

SENTENCES = [
    "The capital of France is Paris. ",
    "The capital of Germany is Berlin. ",
    "Hamlet was written by William Shakespeare. ",
]
# Twelve paragraphs of a small repeated text: some forty rows of the tiny model's tokens.
TEXTS = [SENTENCES[index % 3] * 12 for index in range(12)]
DATA = "made-up/text"
DATA_REVISION = "1" * 40
FILE = "data/train-00000-of-00001.parquet"


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def write_texts(path: Path, texts: list[str]) -> Path:
    """A made-up parquet file: a column of text, with blank rows in it, and one of numbers."""
    import pyarrow.parquet  # noqa: PLC0415  (only for the tests that make data)

    rows = [{"id": index, "text": text} for index, text in enumerate(["", *texts, "  "])]
    arrow: Any = pyarrow
    writer: Any = pyarrow.parquet
    writer.write_table(arrow.Table.from_pylist(rows), path)
    return path


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


@pytest.fixture
def column() -> Column:
    return Column("text", tuple(TEXTS))


def train(
    opened: Opened,
    store: LocalStore,
    column: Column,
    count: int,
    start: Start | None = None,
    learning_rate: float = 1e-2,
    rank: int = 4,
) -> training.Stepped:
    return training.steps(
        opened,
        store,
        column,
        rank=rank,
        learning_rate=learning_rate,
        start=start or Start(0, None, None),
        count=count,
        telling=quiet(),
    )


def then(stepped: training.Stepped) -> Start:
    return Start(stepped.step, stepped.adapter, stepped.optimizer)


# ---------------------------------------------------------------------------------------
# Rows, what is held back, and the order of batches


def test_the_text_is_cut_into_rows_as_version_1_cut_it(
    opened: Opened, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = training.rows_of(opened, TEXTS)
    assert all(2 <= len(row) <= training.ROW for row in rows)
    first = [int(token) for token in opened.tokenizer(TEXTS[0]).input_ids]
    # Each text on its own, in rows of 64 tokens; a last piece of one token is left out.
    cut = [first[start : start + 64] for start in range(0, len(first), 64)]
    assert rows[: len(cut)] == [piece for piece in cut if len(piece) >= 2]
    # The cap is checked before each row: the row that reaches it is the last one.
    monkeypatch.setattr(training, "MOST_TOKENS", 100)
    capped = training.rows_of(opened, TEXTS)
    assert sum(len(row) for row in capped[:-1]) < 100 <= sum(len(row) for row in capped)


def test_the_last_eighth_is_held_back_and_at_least_two_rows() -> None:
    rows = [[index, index] for index in range(40)]
    train, held = training.split(rows)
    assert (len(train), len(held)) == (35, 5)
    assert held == rows[35:]
    train, held = training.split(rows[:9])
    assert (len(train), len(held)) == (7, 2)
    with pytest.raises(Refused, match="only 7 rows of 64 tokens"):
        training.split(rows[:7])


def test_the_batches_come_in_version_1s_order() -> None:
    train = list(range(10))
    assert [training.batch_at(step, train) for step in range(6)] == [0, 4, 1, 5, 2, 6]
    assert training.batch_at(7, list(range(4))) == 0


def test_the_adapter_starts_as_version_1_started_it(opened: Opened) -> None:
    places = training.places_of(opened)
    assert [place.tensor for place in places[:2]] == [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
    ]
    assert len(places) == 8
    # The tiny model is 64 wide, with two of its four heads for keys and values.
    assert (places[0].inputs, places[0].outputs, places[1].outputs) == (64, 64, 32)
    adapter = training.new_adapter(places, 4)
    assert training.parameters_of(places, 4) == sum(each.numel() for each in adapter.values())
    first = adapter["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    assert first.shape == (4, 64)
    assert float(first.abs().max()) <= 1 / 8
    assert torch.equal(
        adapter["base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight"],
        torch.zeros(32, 4),
    )
    # SplitMix64 from seed 0, as version 1 drew it: its first number is 0xE220A8397B1DCDAF.
    expected = ((0xE220A8397B1DCDAF >> 40) / (1 << 23) - 1.0) / 8
    assert float(first[0, 0]) == pytest.approx(expected, rel=1e-6)
    assert torch.equal(training.new_adapter(places, 4)[next(iter(adapter))], first)


# ---------------------------------------------------------------------------------------
# Training, a few steps at a time


def test_the_loss_goes_down_on_a_small_repeated_text(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    stepped = train(opened, tiny.store, column, 12)
    assert stepped.step == 12
    assert len(stepped.losses) == 12
    assert sum(stepped.losses[-3:]) < sum(stepped.losses[:3])
    assert tiny.store.adapter(stepped.adapter).is_file()
    assert tiny.store.optimizer(stepped.optimizer).is_file()
    # Each is named by the sha256 of its file's bytes.
    assert sha256_of(tiny.store.adapter(stepped.adapter)) == stepped.adapter


def test_the_same_call_gives_the_same_answer_and_ten_steps_are_five_and_five(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    ten = train(opened, tiny.store, column, 10)
    again = train(opened, tiny.store, column, 10)
    assert again == ten
    five = train(opened, tiny.store, column, 5)
    and_five = train(opened, tiny.store, column, 5, then(five))
    assert five.losses + and_five.losses == ten.losses
    assert (and_five.step, and_five.adapter, and_five.optimizer) == (
        10,
        ten.adapter,
        ten.optimizer,
    )


def test_a_wrong_or_foreign_name_is_refused(tiny: Tiny, opened: Opened, column: Column) -> None:
    first = train(opened, tiny.store, column, 2)
    other = train(opened, tiny.store, column, 2, learning_rate=5e-2)

    def go_on(start: Start, rank: int = 4) -> None:
        train(opened, tiny.store, column, 1, start, rank=rank)

    with pytest.raises(Refused, match="adapter named is not in the store"):
        go_on(Start(2, "0" * 64, first.optimizer))
    with pytest.raises(Refused, match="optimizer's state named is not in the store"):
        go_on(Start(2, first.adapter, first.adapter))
    with pytest.raises(Refused, match="adapter named is not in the store"):
        go_on(Start(2, first.optimizer, first.optimizer))
    with pytest.raises(Refused, match="does not fit this model at rank 8"):
        go_on(Start(2, first.adapter, first.optimizer), rank=8)
    with pytest.raises(Refused, match="not the one of this adapter at step 2"):
        go_on(Start(2, first.adapter, other.optimizer))
    with pytest.raises(Refused, match="not the one of this adapter at step 3"):
        go_on(Start(3, first.adapter, first.optimizer))
    # A file whose bytes are not what its name says.
    path = tiny.store.adapter(first.adapter)
    path.write_bytes(tiny.store.adapter(other.adapter).read_bytes())
    with pytest.raises(Refused, match="its bytes differ"):
        go_on(Start(2, first.adapter, first.optimizer))


# ---------------------------------------------------------------------------------------
# Finishing


def test_a_merge_that_changes_nothing_stages_nothing(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    # An adapter that never learned: `B` is zero, and every tensor comes out as it was.
    places = training.places_of(opened)
    untrained = training.keep_adapter(tiny.store, training.new_adapter(places, 4))
    run = by_recipe(tiny, list(column.texts), rank=4)
    done = run.finish(untrained, rank=4, merge=True)
    assert done.staged == ()
    assert done.relative_change == 0.0
    # Nothing learned, nothing changed: it goes on as it did.
    assert all(each.before == each.after for each in done.answers)
    assert done.held_back["without"] == done.held_back["with"] == done.held_back["merged"]
    assert len(done.findings) == 1
    assert "not lower with the adapter" in done.findings[0]


def test_the_engine_itself_does_not_need_peft() -> None:
    """PEFT proves, in the test below, that an adapter's folder is one it reads. The
    engine writes that folder itself and runs without PEFT."""
    sources = Path(training.__file__).parents[1].rglob("*.py")
    needs = [
        path.name
        for path in sources
        if re.search(r"^\s*(from|import)\s+(peft|accelerate)\b", path.read_text(), re.MULTILINE)
    ]
    assert needs == []


def test_an_adapter_kept_as_it_is_is_read_back_by_peft(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    from peft import PeftModel  # noqa: PLC0415  (only this test reads an adapter with PEFT)

    run = by_recipe(tiny, list(column.texts), rank=4)
    stepped = run.steps(rank=4, count=8)
    done = run.finish(stepped.adapter, rank=4, merge=False)
    assert done.staged == ()
    assert done.held_back["merged"] is None
    assert done.relative_change is None
    folder = tiny.store.peft(stepped.adapter)
    config = json.loads((folder / "adapter_config.json").read_text())
    assert (config["peft_type"], config["r"], config["lora_alpha"]) == ("LORA", 4, 8)
    assert sorted(config["target_modules"]) == ["q_proj", "v_proj"]
    weights = folder / "adapter_model.safetensors"
    assert weights.read_bytes() == tiny.store.adapter(stepped.adapter).read_bytes()

    fresh = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    peft_model: Any = PeftModel.from_pretrained(fresh.model, str(folder))
    peft_model.eval()
    read_back = run.measure(replace(fresh, model=peft_model))
    assert read_back == pytest.approx(done.held_back["with"], rel=1e-5)


# ---------------------------------------------------------------------------------------
# Looking before anyone is asked


def listing_of(path: Path, *, size: int | None = None, name: str = FILE) -> Listing:
    listed = hub.Listed(
        path=name,
        size=path.stat().st_size if size is None else size,
        sha256=sha256_of(path),
        blob="",
    )
    readme = hub.Listed(path="README.md", size=10, sha256=None, blob="x")
    return Listing(DATA, DATA_REVISION, "cc-by-sa-3.0", False, (readme, listed), None)


@pytest.fixture
def made_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = write_texts(tmp_path / "train.parquet", TEXTS)
    monkeypatch.setattr(data, "data_file", fetched_from(path))
    return path


def test_the_file_is_chosen_as_the_brief_says() -> None:
    def listed(*paths: str, big: str = "") -> Listing:
        files = tuple(
            hub.Listed(path, data.LARGEST + 1 if path == big else 10, None, "") for path in paths
        )
        return Listing(DATA, DATA_REVISION, None, False, files, None)

    def chosen(listing: Listing) -> str | None:
        found, _why_not = data.choose_file(listing, None)
        return None if found is None else found.path

    assert chosen(listed("a.jsonl", "b/test.parquet", "b/train.parquet")) == "b/train.parquet"
    assert chosen(listed("a.jsonl", "b/test.parquet")) == "b/test.parquet"
    assert chosen(listed("README.md", "b.jsonl", "a.jsonl")) == "a.jsonl"
    # The first of the training files that is not too large.
    two = listed("a/train.parquet", "b/train.parquet", big="a/train.parquet")
    assert chosen(two) == "b/train.parquet"


def answering(info: Any) -> Any:
    """In place of the Hub's record of a data set: a made-up one."""

    def answer(_repo: str, _revision: str | None) -> Any:
        return info

    return answer


def test_a_gated_a_private_or_a_missing_data_set_is_answered_with_a_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def info(**asked: Any) -> Any:
        record: dict[str, Any] = {
            "sha": DATA_REVISION,
            "siblings": [],
            "gated": False,
            "private": False,
            "card_data": {"license": ["cc-by-sa-3.0", "gfdl"]},
        }
        return SimpleNamespace(**(record | asked))

    monkeypatch.setattr(data, "_dataset_info", answering(info()))
    plain = data.listing(DATA, None)
    assert (plain.revision, plain.license, plain.why_not) == (
        DATA_REVISION,
        "cc-by-sa-3.0, gfdl",
        None,
    )
    monkeypatch.setattr(data, "_dataset_info", answering(info(gated="manual")))
    gated = data.listing(DATA, None)
    assert gated.gated
    assert gated.why_not == f"This data set is gated. {data.PUBLIC_ONLY}"
    monkeypatch.setattr(data, "_dataset_info", answering(info(private=True)))
    assert data.listing(DATA, None).why_not == f"This data set is private. {data.PUBLIC_ONLY}"

    def missing(_repo: str, _revision: str | None) -> Any:
        response: Any = SimpleNamespace(headers={}, request=None)
        raise RepositoryNotFoundError("not found", response=response)

    monkeypatch.setattr(data, "_dataset_info", missing)
    gone = data.listing(DATA, None)
    assert gone.why_not is not None
    assert gone.why_not.startswith(f"No public data set named {DATA} was found")


def test_a_jsonl_file_is_read_by_its_column(tmp_path: Path) -> None:
    path = tmp_path / "notes.jsonl"
    lines = [{"id": 1, "body": "One."}, {"id": 2, "body": " "}, {"id": 3, "body": "Two."}]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n\n")
    read = data.read_column(path, "notes.jsonl", None)
    assert read == Column("body", ("One.", "Two."))
    with pytest.raises(Refused, match="has no column text"):
        data.read_column(path, "notes.jsonl", "text")
    path.write_text('{"body": "One."}\nnot json\n')
    with pytest.raises(Refused, match=r"Line 2 of notes\.jsonl is not JSON"):
        data.read_column(path, "notes.jsonl", None)


def test_a_merge_into_as_many_tensors_as_a_check_up_takes_is_not_refused() -> None:
    from lobotoroboto_engine.server import MOST_STAGED  # noqa: PLC0415

    # Qwen3-4B's 36 layers give 72 places, which a check-up takes.
    def places(count: int) -> list[training.Place]:
        return [training.Place(layer=at, which="q", inputs=4, outputs=4) for at in range(count)]

    assert training.too_many(places(72)) is None
    # Qwen3.8-Flash-Next, LoRA on every linear layer: about 724, which a check-up takes too.
    assert training.too_many(places(724)) is None
    assert MOST_STAGED == training.MOST_TENSORS == 1024
    assert training.too_many(places(MOST_STAGED)) is None
    assert training.too_many(places(MOST_STAGED + 1)) is not None
