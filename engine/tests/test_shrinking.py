"""Shrinking the tiny model to one use: layers silenced, and left out when it is posted."""

from __future__ import annotations

import asyncio
import copy
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from conftest import Tiny, failing, fetched_from, records_of
from fastapi.testclient import TestClient
from transformers import LlamaForCausalLM

from lobotoroboto_engine import posting
from lobotoroboto_engine import server as server_module
from lobotoroboto_engine.language import benchmarks, shrinking, tensors, training
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.inside import logits_of, padded
from lobotoroboto_engine.language.opening import Opened, open_model, read_header
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import sha256_of
from lobotoroboto_engine.work import Telling

KEY = "k" * 40
SENTENCES = [
    "The capital of France is Paris. ",
    "The capital of Germany is Berlin. ",
    "Hamlet was written by William Shakespeare. ",
]
# Twelve paragraphs of a small repeated text: the use the model is shrunk to.
TEXTS = [SENTENCES[index % 3] * 12 for index in range(12)]
DATA = {
    "repo": "made-up/text",
    "revision": "1" * 40,
    "file": "data/train-00000-of-00001.parquet",
    "column": "text",
}
# Every computation here is in float32 on this computer's processor.
TOLERANCE = 1e-5


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def told() -> tuple[Telling, list[str]]:
    said: list[str] = []
    return Telling(said.append, threading.Event()), said


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


@pytest.fixture
def column() -> Column:
    return Column("text", tuple(TEXTS))


def _ids(opened: Opened) -> torch.Tensor:
    rows = training.rows_of(opened, TEXTS[:2])
    return padded([row[:24] for row in rows[:2]], opened.device)


def _no_hooks_left(opened: Opened) -> bool:
    return all(not module._forward_hooks for module in opened.model.modules())


def _overlays(made: shrinking.Shrunk) -> list[Overlay]:
    return [Overlay(each.name, each.after) for each in made.tensors]


# ---------------------------------------------------------------------------------------
# Silencing


def test_a_silenced_layer_gives_the_logits_of_a_model_built_without_it(opened: Opened) -> None:
    ids = _ids(opened)
    with torch.no_grad(), shrinking.silenced(opened, [2]):
        silenced = logits_of(opened, ids)
    assert _no_hooks_left(opened)
    without: Any = copy.deepcopy(opened.model)
    kept = [layer for index, layer in enumerate(without.model.layers) if index != 2]
    without.model.layers = torch.nn.ModuleList(kept)
    without.config.num_hidden_layers = 3
    with torch.no_grad():
        built = without(input_ids=ids, use_cache=False).logits.float()
        plain = logits_of(opened, ids)
    assert torch.allclose(silenced, built, atol=TOLERANCE)
    assert not torch.allclose(silenced, plain, atol=TOLERANCE)


def test_the_writers_of_a_layer_are_its_two_output_projections(opened: Opened) -> None:
    # The tiny llama has no biases on them.
    assert shrinking.writers_of(opened, 1) == [
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    ]


# ---------------------------------------------------------------------------------------
# The choice


def test_the_choice_is_the_same_every_time_and_never_the_first_or_last_layer(
    opened: Opened,
) -> None:
    rows = training.rows_of(opened, TEXTS)[:8]
    first = shrinking.choose(opened, rows, 2, quiet())
    again = shrinking.choose(opened, rows, 2, quiet())
    assert first == again
    assert sorted(each.layer for each in first) == [1, 2]
    # The second round is measured with the first round's layer still silenced.
    with shrinking.silenced(opened, [first[0].layer, first[1].layer]):
        assert training.held_back_loss(opened, rows, quiet()) == first[1].error

    # A measure that would rather silence the first and the last layer never reaches them.
    seen: list[int] = []

    def measure(_opened: Opened, _rows: Any, _telling: Telling) -> float:
        seen.append(len(seen))
        return float(len(seen))

    chosen = shrinking.choose(opened, rows, 1, quiet(), measure=measure)
    assert len(seen) == 2  # layers 1 and 2: the only ones it may silence
    assert chosen == [shrinking.Choice(1, 1.0)]


def test_the_lower_layer_is_chosen_on_a_tie(opened: Opened) -> None:
    rows = training.rows_of(opened, TEXTS)[:2]

    def even(_opened: Opened, _rows: Any, _telling: Telling) -> float:
        return 1.0

    chosen = shrinking.choose(opened, rows, 1, quiet(), measure=even)
    assert chosen == [shrinking.Choice(1, 1.0)]


# ---------------------------------------------------------------------------------------
# The change


def test_a_shrink_stages_zeros_and_says_what_it_measured(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    own = {name: value.detach().clone() for name, value in opened.model.named_parameters()}
    telling, said = told()
    made = shrinking.make(opened, tiny.store, column, count=1, telling=telling)
    assert len(made.layers) == 1
    layer = made.layers[0]
    assert layer in {1, 2}
    assert [each.layer for each in made.choices] == [layer]
    names = shrinking.writers_of(opened, layer)
    assert [each.name for each in made.tensors] == names
    for each in made.tensors:
        assert each.dtype == "BF16"
        kept = tensors.fetch(tiny.store, each.after)
        assert kept.dtype == torch.bfloat16
        assert int(torch.count_nonzero(kept)) == 0
        assert each.shape == tuple(own[each.name].shape)
    assert made.numbers == sum(int(own[name].numel()) for name in names)
    # The bytes the posted model is smaller by: every tensor of the layer, as stored.
    header = read_header(tiny.folder / "model.safetensors")
    layer_bytes = 0
    for name, entry in header.items():
        if name.startswith(f"model.layers.{layer}."):
            start, end = cast(list[int], entry["data_offsets"])
            layer_bytes += end - start
    assert made.smaller_by == layer_bytes
    # Before and after, on the rows held back.
    _train, held = training.split(training.rows_of(opened, column.texts))
    assert made.held_back_rows == len(held)
    assert made.measured_rows == min(shrinking.MEASURE_ROWS, len(_train))
    assert training.held_back_loss(opened, held, quiet()) == made.before
    with shrinking.silenced(opened, made.layers):
        assert training.held_back_loss(opened, held, quiet()) == made.after
    assert made.after != made.before
    # Progress is told by counts.
    assert "Choosing layer 1 of 1: measured 2 of 2" in said
    assert f"Silencing the tensors: {len(names)} of {len(names)}" in said
    # The open model ends as it began.
    assert _no_hooks_left(opened)
    now = dict(opened.model.named_parameters())
    assert all(torch.equal(now[name], value) for name, value in own.items())


def test_the_same_shrink_gives_the_same_answer(tiny: Tiny, opened: Opened, column: Column) -> None:
    first = shrinking.make(opened, tiny.store, column, count=1, telling=quiet())
    again = shrinking.make(opened, tiny.store, column, count=1, telling=quiet())
    assert first == again


def test_undo_gives_back_the_exact_bytes(tiny: Tiny, opened: Opened, column: Column) -> None:
    before = {file.path: sha256_of(tiny.folder / file.path) for file in tiny.files}
    made = shrinking.make(opened, tiny.store, column, count=1, telling=quiet())
    shrunk = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=_overlays(made))
    assert shrinking.silent_layers(shrunk) == list(made.layers)
    # The model's own files are as they were, and the model without the change is its own.
    assert {file.path: sha256_of(tiny.folder / file.path) for file in tiny.files} == before
    undone = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    assert shrinking.silent_layers(undone) == []
    for each in made.tensors:
        own = tensors.original(tiny.folder, tiny.files, each.name)
        back = dict(undone.model.named_parameters())[each.name].detach().to(own.dtype)
        assert tensors.sha256_of_tensor(back) == tensors.sha256_of_tensor(own)


def test_a_shrink_is_refused_where_it_must_be(
    tiny: Tiny, opened: Opened, column: Column, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(Refused, match=r"at most a quarter of the model's 4 layers, which is 1: 0"):
        shrinking.make(opened, tiny.store, column, count=0, telling=quiet())
    with pytest.raises(Refused, match=r"which is 1: 2 is out of that range"):
        shrinking.make(opened, tiny.store, column, count=2, telling=quiet())
    made = shrinking.make(opened, tiny.store, column, count=1, telling=quiet())
    shrunk = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=_overlays(made))
    with pytest.raises(Refused, match="has 1 silent layers already, and 1 more"):
        shrinking.make(shrunk, tiny.store, column, count=1, telling=quiet())
    failing(monkeypatch, "silences")
    with pytest.raises(Refused, match="two writers are silenced does not leave its stream"):
        shrinking.make(opened, tiny.store, column, count=1, telling=quiet())


# ---------------------------------------------------------------------------------------
# Posting


def _built(tiny: Tiny, overlays: list[Overlay], repo: str | None = None) -> tuple[Path, list[str]]:
    into = tiny.store.root / "posted"
    shutil.rmtree(into, ignore_errors=True)
    named = repo or tiny.repo
    files = records_of(tiny.store.originals(named, tiny.revision))
    written = posting.build(
        tiny.store,
        repo=named,
        revision=tiny.revision,
        files=files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    return into, written


def _layer_names(folder: Path) -> set[str]:
    names: set[str] = set()
    for path in folder.glob("*.safetensors"):
        names |= set(read_header(path))
    return names


def _posted_logits(folder: Path, ids: torch.Tensor) -> torch.Tensor:
    loaded: Any = LlamaForCausalLM.from_pretrained(
        folder, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    loaded.eval()
    with torch.no_grad():
        return loaded(input_ids=ids, use_cache=False).logits.float()


def test_a_posted_shrunk_model_holds_fewer_layers_and_gives_the_same_logits(
    tiny: Tiny, opened: Opened, column: Column
) -> None:
    made = shrinking.make(opened, tiny.store, column, count=1, telling=quiet())
    layer = made.layers[0]
    into, written = _built(tiny, _overlays(made))
    assert sorted(written) == sorted(file.path for file in tiny.files)
    config = json.loads((into / "config.json").read_text())
    assert config["num_hidden_layers"] == 3
    names = _layer_names(into)
    assert not any(name.startswith("model.layers.3.") for name in names)
    own_names = set(read_header(tiny.folder / "model.safetensors"))
    left_out = {name for name in own_names if name.startswith(f"model.layers.{layer}.")}
    assert len(names) == len(own_names) - len(left_out)
    own = tiny.folder / "model.safetensors"
    assert (into / "model.safetensors").stat().st_size < own.stat().st_size
    # The layers after the silent one are numbered on, with their own numbers.
    after = layer + 1
    renamed = tensors.original(into, records_of(into), f"model.layers.{layer}.mlp.up_proj.weight")
    was = tensors.original(tiny.folder, tiny.files, f"model.layers.{after}.mlp.up_proj.weight")
    assert torch.equal(renamed, was)

    working = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=_overlays(made))
    ids = _ids(working)
    with torch.no_grad():
        expected = logits_of(working, ids)
    assert torch.allclose(_posted_logits(into, ids), expected, atol=TOLERANCE)


def test_a_model_with_no_silent_layer_is_posted_as_it_always_was(tiny: Tiny) -> None:
    name = "model.layers.2.mlp.down_proj.weight"
    own = tensors.original(tiny.folder, tiny.files, name)
    halved = tensors.keep(tiny.store, (own.float() / 2).to(own.dtype))
    into, _written = _built(tiny, [Overlay(name, halved)])
    assert (into / "config.json").is_symlink()
    assert len(_layer_names(into)) == len(read_header(tiny.folder / "model.safetensors"))
    # One writer of a layer made zero is not a silent layer.
    zero = tensors.keep(tiny.store, torch.zeros_like(own))
    into, _written = _built(tiny, [Overlay(name, zero)])
    assert json.loads((into / "config.json").read_text())["num_hidden_layers"] == 4


def test_a_sharded_model_is_posted_without_its_silent_layers(tiny: Tiny, column: Column) -> None:
    repo = "made-up/tiny-sharded"
    folder = tiny.store.originals(repo, tiny.revision)
    loaded: Any = LlamaForCausalLM.from_pretrained(tiny.folder, dtype=torch.bfloat16)
    loaded.save_pretrained(folder, max_shard_size="100KB")
    for path in tiny.folder.iterdir():
        if path.name not in {"model.safetensors", "config.json", "generation_config.json"}:
            shutil.copy(path, folder / path.name)
    files = records_of(folder)
    index_name = "model.safetensors.index.json"
    assert index_name in {file.path for file in files}
    sharded = open_model(tiny.store, repo, tiny.revision, files)
    made = shrinking.make(sharded, tiny.store, column, count=1, telling=quiet())
    into, written = _built(tiny, _overlays(made), repo)
    index = json.loads((into / index_name).read_text())
    assert not any(name.startswith("model.layers.3.") for name in index["weight_map"])
    assert set(index["weight_map"]) == _layer_names(into)
    for name, where in index["weight_map"].items():
        assert where in written
        assert name in read_header(into / where)
    sizes = 0
    for path in {into / where for where in index["weight_map"].values()}:
        for entry in read_header(path).values():
            start, end = cast(list[int], entry["data_offsets"])
            sizes += end - start
    assert index["metadata"]["total_size"] == sizes

    working = open_model(tiny.store, repo, tiny.revision, files, overlays=_overlays(made))
    ids = _ids(working)
    with torch.no_grad():
        expected = logits_of(working, ids)
    assert torch.allclose(_posted_logits(into, ids), expected, atol=TOLERANCE)


# ---------------------------------------------------------------------------------------
# The address


def model_of(tiny: Tiny, overlays: list[Overlay] | None = None) -> dict[str, Any]:
    return {
        "repo": tiny.repo,
        "revision": tiny.revision,
        "files": [
            {"path": file.path, "size": file.size, "sha256": file.sha256} for file in tiny.files
        ],
        "tensors": [{"name": each.name, "sha256": each.sha256} for each in overlays or []],
    }


def lines_of(client: TestClient, body: dict[str, Any]) -> list[dict[str, Any]]:
    with client.stream(
        "POST", "/shrinking/change", json=body, headers={"x-engine-key": KEY}
    ) as response:
        assert response.status_code == 200
        return [json.loads(line) for line in response.iter_lines() if line]


@pytest.fixture
def use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import pyarrow.parquet  # noqa: PLC0415  (only for the tests that make data)

    path = tmp_path / "use.parquet"
    writer: Any = pyarrow.parquet
    arrow: Any = pyarrow
    writer.write_table(arrow.table({"text": TEXTS}), path)
    monkeypatch.setattr(benchmarks, "data_file", fetched_from(path))
    return path


@pytest.mark.parametrize("headers", [{}, {"x-engine-key": "x" * 40}])
def test_the_address_is_turned_away_without_the_key(tiny: Tiny, headers: dict[str, str]) -> None:
    client = TestClient(create_app(tiny.store, KEY))
    body = {"model": model_of(tiny), "data": DATA, "layers": 1}
    assert client.post("/shrinking/change", json=body, headers=headers).status_code == 401


def test_a_shrink_comes_through_the_address_and_is_refused_where_it_must_be(
    tiny: Tiny, use: Path
) -> None:
    client = TestClient(create_app(tiny.store, KEY))
    lines = lines_of(client, {"model": model_of(tiny), "data": DATA, "layers": 1})
    done = lines[-1]["done"]
    assert set(done) == {
        "layers",
        "choices",
        "before",
        "after",
        "measured_rows",
        "held_back_rows",
        "numbers",
        "smaller_by",
        "tensors",
    }
    assert set(done["choices"][0]) == {"layer", "error"}
    assert set(done["tensors"][0]) == {"name", "after", "dtype", "shape"}
    assert {"line": "Reading the text of the use"} in lines
    assert {"line": "Choosing layer 1 of 1: measured 2 of 2"} in lines
    assert {"line": f"Layer {done['layers'][0]} is silenced: the use needs it least"} in lines

    too_many = lines_of(client, {"model": model_of(tiny), "data": DATA, "layers": 2})
    assert too_many[-1] == {
        "refused": "A shrink silences at least 1 layer and at most a quarter of the model's 4 "
        "layers, which is 1: 2 is out of that range."
    }
    overlays = [Overlay(each["name"], each["after"]) for each in done["tensors"]]
    again = lines_of(client, {"model": model_of(tiny, overlays), "data": DATA, "layers": 1})
    assert again[-1] == {
        "refused": "This model has 1 silent layers already, and 1 more would be more than a "
        "quarter of its 4 layers: it can have at most 1."
    }
    status = client.post(
        "/shrinking/change",
        json={"model": model_of(tiny), "data": DATA, "layers": "many"},
        headers={"x-engine-key": KEY},
    ).status_code
    assert status == 422


def test_a_shrink_of_a_model_whose_writers_failed_their_check_is_refused(
    tiny: Tiny, use: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing(monkeypatch, "silences")
    client = TestClient(create_app(tiny.store, KEY))
    lines = lines_of(client, {"model": model_of(tiny), "data": DATA, "layers": 1})
    assert lines[-1] == {
        "refused": "LobotoRoboto cannot do this to this model: a layer whose two writers are "
        "silenced does not leave its stream as it was, as it checked on a few tokens."
        " It can still be fine-tuned."
    }
    # Refused before the text was read.
    assert {"line": "Reading the text of the use"} not in lines


def test_a_shrink_stops_when_its_caller_goes_away(
    tiny: Tiny, column: Column, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The test client cannot leave in the middle of a stream, so the engine's own stream
    # is read here, as a caller that goes away reads it.
    monkeypatch.setattr(server_module, "BEAT", 0.05)
    measuring = training.held_back_loss

    def slowly(opened: Opened, rows: Any, telling: Telling) -> float:
        time.sleep(0.05)
        return measuring(opened, rows, telling)

    monkeypatch.setattr(training, "held_back_loss", slowly)
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    own = {name: value.detach().clone() for name, value in opened.model.named_parameters()}
    ended = threading.Event()

    def work(telling: Telling) -> object:
        try:
            return shrinking.make(opened, tiny.store, column, count=1, telling=telling)
        finally:
            ended.set()

    async def scenario() -> list[dict[str, Any]]:
        busy = asyncio.Lock()
        seen: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=1) as worker:
            stream = server_module._lines(work, worker, busy)  # pyright: ignore[reportPrivateUsage]
            async for line in stream:
                seen.append(json.loads(line))
                if "Choosing layer 1 of 1" in str(seen[-1].get("line")):
                    break
            await stream.aclose()  # the caller goes away
            assert await asyncio.to_thread(ended.wait, 10)
            await asyncio.wait_for(busy.acquire(), 2)
        return seen

    seen = asyncio.run(scenario())
    assert not [each for each in seen if "done" in each]
    folder = tiny.store.root / "tensors"
    assert not folder.exists() or not any(folder.rglob("*"))
    assert _no_hooks_left(opened)
    now = dict(opened.model.named_parameters())
    assert all(torch.equal(now[name], value) for name, value in own.items())
