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
from conftest import Tiny, fetched_from
from huggingface_hub.errors import RepositoryNotFoundError

from lobotoroboto_engine import hub
from lobotoroboto_engine.language import benchmarks, data, training
from lobotoroboto_engine.language.checkup import staged_over
from lobotoroboto_engine.language.data import Column, Listing
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.saying import say
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore, sha256_of
from lobotoroboto_engine.work import Stopped, Telling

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


def _the_model_as_it_is(opened: Opened) -> tuple[dict[str, torch.Tensor], object]:
    own = {name: value.detach().clone() for name, value in opened.model.named_parameters()}
    return own, say(opened, "The capital of France is", top=5, more=4)


def _no_hooks_left(opened: Opened) -> bool:
    return all(not module._forward_hooks for module in opened.model.modules())


def test_the_open_model_ends_as_it_began_also_when_stopped(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    own, said = _the_model_as_it_is(opened)
    stepped = train(opened, tiny.store, column, 3)
    training.finish(
        opened, tiny.store, column, rank=4, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    stop = threading.Event()

    def telling_then_stopping(line: str) -> None:
        if line.startswith("Training: step 2"):
            stop.set()

    with pytest.raises(Stopped):
        training.steps(
            opened,
            tiny.store,
            column,
            rank=4,
            learning_rate=1e-2,
            start=Start(0, None, None),
            count=5,
            telling=Telling(telling_then_stopping, stop),
        )
    now, said_now = _the_model_as_it_is(opened)
    assert all(torch.equal(now[name], value) for name, value in own.items())
    assert not any(value.requires_grad for value in opened.model.parameters())
    assert _no_hooks_left(opened)
    assert said_now == said


# ---------------------------------------------------------------------------------------
# Finishing


def test_a_merge_stages_tensors_in_the_models_format_that_give_the_loss_it_names(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    stepped = train(opened, tiny.store, column, 8)
    done = training.finish(
        opened, tiny.store, column, rank=4, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    assert set(done.held_back) == {"without", "with", "merged"}
    _train, held = training.split(training.rows_of(opened, column.texts))
    assert done.rows == {"trained": len(_train), "held_back": len(held)}
    # A few held-back rows, never trained on, each gone on from before and after: the after
    # is the merged model's, as it would be kept.
    assert 1 <= len(done.answers) <= training.ASKED_AGAIN
    assert [each.prompt for each in done.answers] == training.prompts_of(opened, held)
    assert [each.before for each in done.answers] == training.going_on(
        opened, [each.prompt for each in done.answers]
    )
    with staged_over(opened, tiny.store, [Overlay(each.name, each.after) for each in done.staged]):
        assert [each.after for each in done.answers] == training.going_on(
            opened, [each.prompt for each in done.answers]
        )
    assert len(done.staged) == 8
    assert done.relative_change is not None
    assert done.relative_change > 0.0
    for each in done.staged:
        assert each.dtype == "BF16"
        kept = tiny.store.tensor(each.after)
        assert kept.is_file()
    _train, held = training.split(training.rows_of(opened, column.texts))
    with staged_over(opened, tiny.store, [Overlay(each.name, each.after) for each in done.staged]):
        assert training.held_back_loss(opened, held, quiet()) == done.held_back["merged"]
    # The model as it was fetched, measured again, is what the answer names as "without".
    assert training.held_back_loss(opened, held, quiet()) == done.held_back["without"]


def test_a_merge_that_changes_nothing_stages_nothing(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    # An adapter that never learned: `B` is zero, and every tensor comes out as it was.
    places = training.places_of(opened)
    untrained = training.keep_adapter(tiny.store, training.new_adapter(places, 4))
    done = training.finish(
        opened, tiny.store, column, rank=4, adapter=untrained, merge=True, telling=quiet()
    )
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

    stepped = train(opened, tiny.store, column, 8)
    done = training.finish(
        opened, tiny.store, column, rank=4, adapter=stepped.adapter, merge=False, telling=quiet()
    )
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
    _train, held = training.split(training.rows_of(opened, column.texts))
    read_back = training.held_back_loss(replace(fresh, model=peft_model), held, quiet())
    assert read_back == pytest.approx(done.held_back["with"], rel=1e-5)


def test_each_finding_has_its_numbers() -> None:
    assert training.findings_of(3.2, 2.6, 2.65) == []
    assert training.findings_of(3.2, 2.6, None) == []
    worse = training.findings_of(3.2, 3.3, None)
    assert len(worse) == 1
    assert "3.3000 with it and 3.2000 without" in worse[0]
    rounded_away = training.findings_of(3.2, 2.6, 3.0)
    assert len(rounded_away) == 1
    assert "Merging lost more than half" in rounded_away[0]
    assert "3.2000 without the adapter, 2.6000 with it and 3.0000 merged" in rounded_away[0]
    # Exactly half lost is not more than half.
    assert training.findings_of(3.0, 2.0, 2.5) == []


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


def look(opened: Opened, store: LocalStore, listing: Listing, **asked: Any) -> training.Looked:
    return training.look(
        opened,
        store,
        listing,
        file=asked.get("file"),
        column=asked.get("column"),
        rank=asked.get("rank", 8),
        telling=quiet(),
    )


@pytest.fixture
def made_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = write_texts(tmp_path / "train.parquet", TEXTS)
    monkeypatch.setattr(benchmarks, "data_file", fetched_from(path))
    return path


def test_a_look_says_what_a_training_would_read_and_change(
    tiny: Tiny, opened: Opened, made_up: Path
) -> None:
    looked = look(opened, tiny.store, listing_of(made_up))
    assert looked.why_not is None
    assert looked.data.revision == DATA_REVISION
    assert (looked.data.file, looked.data.size) == (FILE, made_up.stat().st_size)
    assert (looked.data.column, looked.data.rows) == ("text", 12)
    assert looked.data.sample == tuple(text[:200] for text in TEXTS[:3])
    assert looked.tensors[:2] == (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
    )
    assert looked.parameters == 4 * (8 * (64 + 64) + 8 * (64 + 32))


@pytest.mark.parametrize(
    ("asked", "why_not"),
    [
        ({"file": "data/missing.parquet"}, "has no file data/missing.parquet"),
        ({"file": "README.md"}, "README.md is not a .parquet or .jsonl file"),
        ({"column": "words"}, "has no column words"),
        ({"column": "id"}, "The column id of data/train-00000-of-00001.parquet holds no text"),
    ],
)
def test_a_look_says_why_not(
    tiny: Tiny, opened: Opened, made_up: Path, asked: dict[str, str], why_not: str
) -> None:
    looked = look(opened, tiny.store, listing_of(made_up), **asked)
    assert looked.why_not is not None
    assert why_not in looked.why_not
    assert looked.data.repo == DATA
    assert looked.parameters > 0


def test_a_look_says_why_not_of_the_file_and_the_model(
    tiny: Tiny, opened: Opened, made_up: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    big = look(opened, tiny.store, listing_of(made_up, size=data.LARGEST + 1))
    assert big.why_not is not None
    assert "at most 100 MB" in big.why_not
    assert big.data.size == data.LARGEST + 1
    none = Listing(DATA, DATA_REVISION, None, False, (), None)
    nothing = look(opened, tiny.store, none)
    assert nothing.why_not == f"The data set {DATA} has no .parquet or .jsonl file to read."

    short = write_texts(tmp_path / "short.parquet", ["The capital of France is Paris."])
    monkeypatch.setattr(benchmarks, "data_file", fetched_from(short))
    few = look(opened, tiny.store, listing_of(short))
    assert few.why_not is not None
    assert "only 1 rows of 64 tokens" in few.why_not
    assert few.data.rows == 1

    monkeypatch.setattr(benchmarks, "data_file", fetched_from(made_up))
    monkeypatch.setattr(training, "MOST_TENSORS", 4)
    many = look(opened, tiny.store, listing_of(made_up))
    assert many.why_not is not None
    assert "too many layers for this version to merge" in many.why_not


def test_a_file_whose_bytes_are_not_the_hubs_is_thrown_away(
    tiny: Tiny, opened: Opened, made_up: Path
) -> None:
    listing = listing_of(made_up)
    wrong = replace(listing, files=(replace(listing.files[1], sha256="0" * 64),))
    looked = look(opened, tiny.store, wrong)
    assert looked.why_not is not None
    assert "not the ones Hugging Face records" in looked.why_not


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


def test_a_data_file_is_named_by_a_plain_path(tiny: Tiny) -> None:
    for file in ("../../outside.parquet", "/etc/passwd.parquet"):
        with pytest.raises(Refused, match="plain path"):
            data.texts_of(tiny.store, benchmarks.DataFile(DATA, DATA_REVISION, file), "text")
    with pytest.raises(Refused, match=r"not a \.parquet or \.jsonl file"):
        data.texts_of(tiny.store, benchmarks.DataFile(DATA, DATA_REVISION, "a.csv"), "text")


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
