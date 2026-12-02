"""Training any model by a recipe: tiny models of other kinds than language and pictures,
built here (never a model's own code from the Hub), trained through the engine's one path
with the examples that ship with the skills, and an agent's own recipe where one runs."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch
from conftest import (
    GROUP_OF_KIND,
    LANGUAGE_RECIPE,
    Tiny,
    fetched_from,
    records_of,
    tokenizer_in,
    write_pictures,
)
from fastapi.testclient import TestClient
from tiny_kinds import (
    asked_pictures,
    captioned_tones,
    plain_texts,
    sorted_texts,
    spoken_texts,
    summed_texts,
    waves,
)
from transformers import (
    AutoTokenizer,
    BertConfig,
    BertModel,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
)

from lobotoroboto_engine import hub, recipe
from lobotoroboto_engine.language import data
from lobotoroboto_engine.language.data import DataFile
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.shipped import SHIPPED
from lobotoroboto_engine.store import LocalStore, sha256_of

KEY = "k" * 40
RECIPES = Path(__file__).resolve().parents[2] / "skills" / "train" / "recipes"
DATA = {
    "repo": "made-up/examples",
    "revision": "1" * 40,
    "file": "data/train-00000-of-00001.parquet",
}


# The shipped policy example's own lines, where a variant of it begins.
LOSS = "def loss(opened: Policy, batch: list[Row], seed: int) -> torch.Tensor:\n"
SHOW = "def show(opened: Policy, inputs: list[object]) -> list[dict[str, object]]:\n"
MEASURE = "def measure(opened: Policy, rows: list[Row]) -> float:\n"


def shipped(name: str) -> str:
    """A shipped example, by its group or by a kind it trains."""
    return (RECIPES / f"{GROUP_OF_KIND.get(name, name)}.py").read_text(encoding="utf-8")


def lines_of(client: TestClient, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        assert response.status_code == 200
        return [json.loads(line) for line in response.iter_lines() if line]


def done(lines: list[dict[str, Any]]) -> Any:
    assert "done" in lines[-1], lines[-1]
    return lines[-1]["done"]


def model_of(tiny: Tiny, tensors: list[dict[str, str]] | None = None) -> dict[str, Any]:
    return {
        "repo": tiny.repo,
        "revision": tiny.revision,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in tiny.files],
        "tensors": tensors or [],
    }


def stored(built: Path, tmp_path: Path, repo: str) -> Tiny:
    store = LocalStore(tmp_path / "store")
    folder = store.originals(repo, "2" * 40)
    shutil.copytree(built, folder)
    return Tiny(store=store, repo=repo, revision="2" * 40, files=records_of(folder))


def data_file(
    tmp_path: Path, columns: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A made-up data set of one parquet file, in place of fetching one."""
    import pyarrow  # noqa: PLC0415
    import pyarrow.parquet  # noqa: PLC0415

    path = tmp_path / "train.parquet"
    arrow: Any = pyarrow
    writer: Any = pyarrow.parquet
    writer.write_table(arrow.table(columns), path)
    monkeypatch.setattr(data, "data_file", fetched_from(path))
    listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")

    def listing(repo: str, _revision: str | None) -> data.Listing:
        return data.Listing(repo, DATA["revision"], "cc-by-4.0", False, (listed,), None)

    monkeypatch.setattr(data, "listing", listing)
    return path


# ---------------------------------------------------------------------------------------
# Tiny models of other kinds


_tokenizers: Any = AutoTokenizer


def _with_padding(folder: Path) -> None:
    tokenizer_in(folder)
    words: Any = _tokenizers.from_pretrained(folder)
    words.pad_token = words.eos_token
    words.save_pretrained(folder)


@pytest.fixture(scope="session")
def whisper(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("whisper")
    _with_padding(folder)
    words: Any = _tokenizers.from_pretrained(folder)
    config = WhisperConfig(
        vocab_size=len(words),
        num_mel_bins=8,
        encoder_layers=1,
        decoder_layers=1,
        d_model=32,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_source_positions=50,
        max_target_positions=64,
        pad_token_id=words.pad_token_id,
        bos_token_id=words.bos_token_id,
        eos_token_id=words.eos_token_id,
        decoder_start_token_id=words.bos_token_id,
    )
    torch.manual_seed(0)
    model: Any = WhisperForConditionalGeneration(config)
    model.save_pretrained(folder, safe_serialization=True)
    WhisperFeatureExtractor(feature_size=8, sampling_rate=16_000, chunk_length=1).save_pretrained(
        folder
    )
    return folder


@pytest.fixture(scope="session")
def bert(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("bert")
    _with_padding(folder)
    words: Any = _tokenizers.from_pretrained(folder)
    config = BertConfig(
        vocab_size=len(words),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=words.pad_token_id,
    )
    torch.manual_seed(0)
    model: Any = BertModel(config)
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture(scope="session")
def policy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A robot's policy network, stored in bf16: it computes in half precision."""
    folder = tmp_path_factory.mktemp("policy")
    (folder / "config.json").write_text(
        json.dumps({"observation": 4, "action": 2, "hidden": 32, "layers": 2})
    )
    torch.manual_seed(0)
    sizes = [4, 32, 32, 2]
    weights: dict[str, torch.Tensor] = {}
    for index, (inputs, outputs) in enumerate(itertools.pairwise(sizes)):
        layer = torch.nn.Linear(inputs, outputs)
        weights[f"net.{2 * index}.weight"] = layer.weight.detach().to(torch.bfloat16)
        weights[f"net.{2 * index}.bias"] = layer.bias.detach().to(torch.bfloat16)
    safetensors.torch.save_file(weights, folder / "model.safetensors")
    return folder


def _tones() -> dict[str, list[Any]]:
    said = ["The capital of France is Paris.", "Hamlet was written by William Shakespeare."]
    clips, texts = [], []
    for index in range(24):
        pitch = 220.0 if index % 2 == 0 else 880.0
        samples = [math.sin(2 * math.pi * pitch * n / 16_000) for n in range(8_000)]
        clips.append({"array": samples, "sampling_rate": 16_000})
        texts.append(said[index % 2])
    return {"text": texts, "audio": clips}


def _pairs() -> dict[str, list[str]]:
    things = ["France", "Germany", "Brazil", "Tanzania", "Hamlet", "Paris", "Berlin", "Dodoma"]
    anchors = [f"The capital of {things[i % 8]}" for i in range(24)]
    positives = [f"capital of {things[i % 8]} is" for i in range(24)]
    return {"anchor": anchors, "positive": positives}


def _demonstrations() -> dict[str, list[list[float]]]:
    generator = torch.Generator().manual_seed(1)
    observed = torch.rand((64, 4), generator=generator) * 2 - 1
    acted = torch.stack([observed[:, 0] - observed[:, 1], observed[:, 2] * 0.5], dim=1)
    return {"observation": observed.tolist(), "action": acted.tolist()}


KINDS: dict[str, tuple[str, Callable[[], dict[str, list[Any]]], str, str | None]] = {
    "speech": ("whisper", _tones, "text", "audio"),
    "embedding": ("bert", _pairs, "anchor", "positive"),
    "policy": ("policy", _demonstrations, "observation", "action"),
    "classifier": ("sorter", sorted_texts, "text", "label"),
    "time_series": ("forecaster", waves, "target", None),
    "vision_language": ("reader_of_pictures", asked_pictures, "question,answer", "image"),
    "text_to_speech": ("speaker", spoken_texts, "text", "audio"),
    "text_to_text": ("turner", summed_texts, "document", "summary"),
    "fill_mask": ("filler", plain_texts, "text", None),
    "sound": ("musician", captioned_tones, "caption", "audio"),
}


# ---------------------------------------------------------------------------------------
# The shipped examples, and the laptop's rule


def test_the_shipped_list_is_the_examples_byte_for_byte() -> None:
    on_disk = {
        path.stem: hashlib.sha256(path.read_bytes()).hexdigest() for path in RECIPES.glob("*.py")
    }
    assert on_disk == SHIPPED


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_model_of_another_kind_trains_by_its_example_recipe(
    kind: str, request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture, columns, column, inputs = KINDS[kind]
    tiny = stored(request.getfixturevalue(fixture), tmp_path, f"made-up/tiny-{kind}")
    data_file(tmp_path, columns(), monkeypatch)
    # On a laptop: a shipped example runs, byte for byte.
    client = TestClient(create_app(tiny.store, KEY))
    text = shipped(kind)
    model = model_of(tiny)
    looked = done(
        lines_of(
            client,
            "/train/look",
            {"model": model, "data": {"repo": DATA["repo"]}, "rank": 4, "recipe": text},
        )
    )
    assert looked["why_not"] is None, looked
    assert looked["data"]["column"] == column
    assert looked["recipe"] == hashlib.sha256(text.encode()).hexdigest()
    assert looked["tensors"]

    asked = {
        "model": model,
        "data": {**DATA, "column": column, **({"image": inputs} if inputs else {})},
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": text,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": 20}))
    assert stepped["step"] == 20
    assert all(math.isfinite(each) for each in stepped["losses"])
    finished = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    held = finished["held_back"]
    # What it learned shows on the rows held back, as its recipe measures it.
    assert held["with"] < held["without"], held
    assert held["merged"] < held["without"], held
    assert finished["recipe"] == looked["recipe"]
    # What it showed before and after: words as answers, a sound or a picture as itself.
    assert len(finished["answers"]) + len(finished.get("pictures") or []) >= 1
    assert all({"prompt", "before", "after"} <= set(each) for each in finished["answers"])
    # Only the tensors LoRA sat on are staged: every other one is left as it is.
    staged = [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]]
    assert staged
    assert {each["name"] for each in staged} <= set(looked["tensors"])

    # Its tests: each input through the recipe's `show`, as it is and with the change laid
    # over, one output for each, with how far each staged tensor moved.
    rows = {**DATA, "column": column, **({"image": inputs} if inputs else {})}
    tests = [{"row": 0, "data": rows}, {"row": 1, "data": rows}]
    shown = done(
        lines_of(
            client, "/show", {"model": model, "recipe": text, "inputs": tests, "staged": staged}
        )
    )
    assert len(shown["outputs"]) == 2
    assert all({"before", "after"} == set(each) for each in shown["outputs"])
    assert all(isinstance(each["after"]["output"], str) for each in shown["outputs"])
    assert len(shown["changed"]) == len(staged)
    # Asked as it is, nothing is laid over and nothing moved.
    plain = done(lines_of(client, "/show", {"model": model, "recipe": text, "inputs": tests}))
    assert [each["before"] for each in plain["outputs"]] == [
        each["before"] for each in shown["outputs"]
    ]
    assert plain["changed"] == []

    # Kept, it opens with them laid over and trains on; its own files are untouched, so the
    # way back is the model without them, byte for byte.
    again = done(
        lines_of(
            client,
            "/train/steps",
            {**asked, "model": model_of(tiny, staged), "from": start, "steps": 1},
        )
    )
    assert again["step"] == 1
    assert records_of(tiny.folder) == tiny.files


def test_a_model_of_any_kind_forgets_by_its_recipe_while_it_keeps_other_rows(
    policy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forgetting is the engine's own, the same for every kind of model: the recipe's loss
    on the rows to forget pushed up to a ceiling, its loss on rows to keep held down, both
    measured before and after on rows held back, and merged."""
    import pyarrow  # noqa: PLC0415
    import pyarrow.parquet  # noqa: PLC0415

    tiny = stored(policy, tmp_path, "made-up/tiny-policy")
    # Two data sets: the demonstrations to forget, and others to keep doing as before.
    generator = torch.Generator().manual_seed(2)
    observed = torch.rand((64, 4), generator=generator) * 2 - 1
    acted = torch.stack([observed[:, 1], observed[:, 3]], dim=1)
    paths = {
        DATA["file"]: tmp_path / "forget.parquet",
        "data/keep.parquet": tmp_path / "keep.parquet",
    }
    arrow: Any = pyarrow
    writer: Any = pyarrow.parquet
    writer.write_table(arrow.table(_demonstrations()), paths[DATA["file"]])
    writer.write_table(
        arrow.table({"observation": observed.tolist(), "action": acted.tolist()}),
        paths["data/keep.parquet"],
    )

    def fetched(_store: LocalStore, asked: DataFile) -> Path:
        return paths[asked.file]

    monkeypatch.setattr(data, "data_file", fetched)
    client = TestClient(create_app(tiny.store, KEY))
    rows = {**DATA, "column": "observation", "image": "action"}
    asked = {
        "model": model_of(tiny),
        "data": rows,
        "retain": {**rows, "file": "data/keep.parquet"},
        "aim": "forget",
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": shipped("policy"),
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": 6}))
    assert stepped["step"] == 6
    assert len(stepped["losses"]) == len(stepped["ordinary_losses"]) == 6
    assert all(math.isfinite(each) for each in stepped["losses"] + stepped["ordinary_losses"])
    finished = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    assert finished["aim"] == "forget"
    assert set(finished["held_back"]) == set(finished["ordinary"]) == {"without", "with", "merged"}
    assert finished["staged"]
    # A forgetting names the rows it keeps; a teaching names none.
    without = {key: value for key, value in asked.items() if key != "retain"}
    status = client.post(
        "/train/steps", json={**without, "from": start, "steps": 1}, headers={"x-engine-key": KEY}
    ).status_code
    assert status == 422
    learn = {**asked, "aim": "learn"}
    status = client.post(
        "/train/steps", json={**learn, "from": start, "steps": 1}, headers={"x-engine-key": KEY}
    ).status_code
    assert status == 422


def test_on_a_laptop_only_the_shipped_examples_run(
    policy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored(policy, tmp_path, "made-up/tiny-policy")
    data_file(tmp_path, _demonstrations(), monkeypatch)
    own = shipped("policy") + "\n# The agent's own change.\n"
    asked = {
        "model": model_of(tiny),
        "data": {**DATA, "column": "observation", "image": "action"},
        "recipe": own,
        "from": {"step": 0, "adapter": None, "optimizer": None},
        "steps": 2,
    }
    laptop = TestClient(create_app(tiny.store, KEY))
    assert lines_of(laptop, "/train/steps", asked)[-1] == {"refused": recipe.ONLY_IN_A_JOB}
    # In the person's own GPU job, the agent's own recipe runs.
    job = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    assert "done" in lines_of(job, "/train/steps", asked)[-1]


@pytest.mark.parametrize(
    ("broken", "said"),
    [
        ("def open(model:\n", "The recipe failed in `loading`: SyntaxError"),
        ("def open(model):\n    return None\n", "The recipe defines no `loss`"),
        (
            shipped("policy").replace(
                LOSS,
                LOSS + "    raise ValueError('no rows like these')\n",
            ),
            "The recipe failed in `loss`: ValueError: no rows like these",
        ),
    ],
)
def test_a_broken_recipe_says_what_failed_and_keeps_nothing(
    broken: str,
    said: str,
    policy: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny = stored(policy, tmp_path, "made-up/tiny-policy")
    data_file(tmp_path, _demonstrations(), monkeypatch)
    job = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    answer = lines_of(
        job,
        "/train/steps",
        {
            "model": model_of(tiny),
            "data": {**DATA, "column": "observation", "image": "action"},
            "recipe": broken,
            "from": {"step": 0, "adapter": None, "optimizer": None},
            "steps": 2,
        },
    )[-1]
    assert "refused" in answer, answer
    assert answer["refused"].startswith(said) or said in answer["refused"], answer
    assert not (tiny.store.root / "adapters").exists() or not any(
        (tiny.store.root / "adapters").iterdir()
    )


# What fails in a recipe's own functions, and what is said of it before anyone is asked.
FAILING = {
    "loss": (
        LOSS,
        LOSS + "    raise KeyError('reward')\n",
        "The recipe failed in `loss`: KeyError: 'reward'",
    ),
    "measure": (
        "def show(",
        MEASURE + "    return float('nan')\n\n\ndef show(",
        "The recipe's measure of the rows held back is not a number (nan)",
    ),
    "show": (
        SHOW,
        SHOW
        + "    return [{'input': 'a', 'output': 'x' * 500_000, 'picture': True} for _ in inputs]\n",
        "A picture the recipe's `show` made is 500,000 characters",
    ),
    "one output for each input": (
        SHOW,
        SHOW + "    return [{'output': 'one'}]\n",
        "The recipe's `show` gave 1 outputs for 2 inputs",
    ),
}


@pytest.mark.parametrize("where", sorted(FAILING))
def test_what_fails_in_a_recipe_is_told_before_anyone_is_asked(
    where: str, policy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored(policy, tmp_path, "made-up/tiny-policy")
    data_file(tmp_path, _demonstrations(), monkeypatch)
    old, new, said = FAILING[where]
    assert old in shipped("policy")
    failing = shipped("policy").replace(old, new)
    job = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    looked = done(
        lines_of(
            job,
            "/train/look",
            {"model": model_of(tiny), "data": {"repo": DATA["repo"]}, "recipe": failing},
        )
    )
    assert looked["why_not"].startswith(said), looked["why_not"]
    assert not (tiny.store.root / "adapters").exists()


# A recipe that writes numbers of its own into a weight the adapter sits on: in its loss,
# in `open`, or in a step of its own only.
WRITING = {
    "loss": (
        LOSS,
        LOSS + "    with torch.no_grad():\n        opened.net[0].weight.add_(0.01)\n",
    ),
    "open": (
        "    return policy.to(model.device)\n",
        "    with torch.no_grad():\n"
        "        policy.net[0].weight.add_(0.01)\n"
        "    return policy.to(model.device)\n",
    ),
    "step": (
        "def show(",
        "def step(opened, batch, seed):\n"
        "    value = loss(opened, batch, seed)\n"
        "    value.backward()\n"
        "    with torch.no_grad():\n"
        "        opened.net[2].weight.mul_(1.01)\n"
        "    return float(value)\n"
        "\n\n"
        "def show(",
    ),
}


@pytest.mark.parametrize("where", sorted(WRITING))
def test_a_recipe_that_writes_into_the_weights_keeps_nothing(
    where: str, policy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored(policy, tmp_path, "made-up/tiny-policy")
    data_file(tmp_path, _demonstrations(), monkeypatch)
    text = shipped("policy")
    assert WRITING[where][0] in text
    writing = text.replace(*WRITING[where])
    job = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    asked = {
        "model": model_of(tiny),
        "data": {**DATA, "column": "observation", "image": "action"},
        "recipe": writing,
        "rank": 4,
        "learning_rate": 0.01,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(job, "/train/steps", {**asked, "from": start, "steps": 2}))
    ended = lines_of(job, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    assert "wrote numbers into the model" in ended[-1]["refused"], ended[-1]
    # Nothing of it is kept: no changed tensor is in the store.
    assert not list((tiny.store.root / "tensors").rglob("*.safetensors"))


def test_a_recipe_opens_a_model_spread_by_accelerate(whisper: Path, tmp_path: Path) -> None:
    """`device_map="auto"`, as a job with several GPUs opens a model: on a processor, all of
    it on the one device, trained the same way."""
    tiny = stored(whisper, tmp_path, "made-up/tiny-speech")
    loaded = recipe.load(tiny.store, shipped("speech"), any_recipe=False)
    given = recipe.Model(
        folder=tiny.folder,
        repo=tiny.repo,
        revision=tiny.revision,
        store=tiny.store,
        files=tiny.files,
        overlays=(),
        device_map="auto",
        device=torch.device("cpu"),
    )
    opened = loaded.call("open", given)
    target = recipe.target_of(loaded, opened, given, 4)
    assert target.places
    assert target.opened.file_names


_SENTENCES = [
    "The capital of France is Paris. ",
    "The capital of Germany is Berlin. ",
    "Hamlet was written by William Shakespeare. ",
]


# What each shipped recipe gave on its tiny model at 9640f7b (2026-11-30), when the engine's
# own language and image loops and the recipes were proven to give the same, byte for byte:
# the loss at each step, the adapter and the optimizer's state by their sha256, the numbers
# held back, and every staged tensor by name and sha256. Held fixed here, so that what
# trains stays what was proven, whatever moves in the engine around it.
FIXED: dict[str, dict[str, Any]] = json.loads(
    (Path(__file__).with_name("fixed_numbers.json")).read_text(encoding="utf-8")
)


def _fixed_data(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], str]:
    """The data each example was measured on, as `data`, and the recipe's text."""
    if kind == "language":
        data_file(tmp_path, {"text": [_SENTENCES[i % 3] * 12 for i in range(12)]}, monkeypatch)
        return {**DATA, "column": "text"}, LANGUAGE_RECIPE
    if kind == "image":
        path = write_pictures(tmp_path / "train.parquet", 24)
        monkeypatch.setattr(data, "data_file", fetched_from(path))
        listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")

        def listing(repo: str, _revision: str | None) -> data.Listing:
            return data.Listing(repo, DATA["revision"], "cc-by-4.0", False, (listed,), None)

        monkeypatch.setattr(data, "listing", listing)
        return {**DATA, "column": "text"}, shipped("image")
    _fixture, columns, column, inputs = KINDS[kind]
    data_file(tmp_path, columns(), monkeypatch)
    return {**DATA, "column": column, **({"image": inputs} if inputs else {})}, shipped(kind)


@pytest.mark.parametrize("kind", sorted(FIXED))
def test_each_shipped_example_trains_to_its_fixed_numbers(
    kind: str, request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each shipped recipe, through the engine's one path, gives the very losses, adapter,
    optimizer's state, numbers held back and staged tensors it gave when it was proven."""
    if kind == "language":
        tiny = request.getfixturevalue("tiny")
    elif kind == "image":
        tiny = request.getfixturevalue("image_model")
    else:
        tiny = stored(request.getfixturevalue(KINDS[kind][0]), tmp_path, f"made-up/tiny-{kind}")
    given, text = _fixed_data(kind, tmp_path, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    asked = {
        "model": model_of(tiny),
        "data": given,
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": text,
    }
    fixed = FIXED[kind]
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(
        lines_of(client, "/train/steps", {**asked, "from": start, "steps": fixed["steps"]})
    )
    finished = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    assert stepped["losses"] == fixed["losses"]
    assert (stepped["adapter"], stepped["optimizer"]) == (fixed["adapter"], fixed["optimizer"])
    assert finished["held_back"] == fixed["held_back"]
    assert [[each["name"], each["after"]] for each in finished["staged"]] == fixed["staged"]


def test_a_test_s_text_is_asked_of_a_language_model_before_and_after(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A test's input in words is put to the model by its recipe's `show`, as it is and with
    a change laid over; the outputs come back in the order asked, one for each."""
    data_file(tmp_path, {"text": [_SENTENCES[i % 3] * 12 for i in range(12)]}, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    asked = {
        "model": model_of(tiny),
        "data": {**DATA, "column": "text"},
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": LANGUAGE_RECIPE,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": 3}))
    finished = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    staged = [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]]
    tests = [
        {"text": "The capital of France is"},
        {"row": 2, "data": {**DATA, "column": "text"}},
        {"text": "Hamlet was written by", "must_refuse": True},
    ]
    shown = done(
        lines_of(
            client,
            "/show",
            {"model": model_of(tiny), "recipe": LANGUAGE_RECIPE, "inputs": tests, "staged": staged},
        )
    )
    assert len(shown["outputs"]) == 3
    for each in shown["outputs"]:
        assert each["before"]["picture"] is False
        assert isinstance(each["before"]["output"], str)
        assert isinstance(each["after"]["output"], str)
    assert shown["outputs"][0]["before"]["input"] == "The capital of France is"
    assert {each["tensor"] for each in shown["changed"]} == {each["name"] for each in staged}


def test_a_test_input_the_recipe_cannot_show_is_told_before_anyone_is_asked(
    whisper: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A speech model's test is a clip of the data: a test in words is refused by its
    recipe before the yes, plainly; and where that test must refuse, in a fixed sentence."""
    tiny = stored(whisper, tmp_path, "made-up/tiny-speech")
    data_file(tmp_path, _tones(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    look = {
        "model": model_of(tiny),
        "data": {"repo": DATA["repo"]},
        "rank": 4,
        "recipe": shipped("speech"),
    }
    said = done(lines_of(client, "/train/look", {**look, "tests": [{"text": "hello"}]}))
    assert "name it by `row`" in said["why_not"], said
    quiet = done(
        lines_of(client, "/train/look", {**look, "tests": [{"text": "hello", "must_refuse": True}]})
    )
    assert quiet["why_not"] == recipe.QUIET_FAILED
    fine = done(lines_of(client, "/train/look", {**look, "tests": [{"row": 3}]}))
    assert fine["why_not"] is None, fine
    far = done(lines_of(client, "/train/look", {**look, "tests": [{"row": 999}]}))
    assert far["why_not"].startswith("A test names row 999"), far


def test_a_language_model_trains_in_half_precision(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tiny model is stored in bf16: opened to compute in it, as a GPU opens it, the
    adapter stays in 32 bits, the loss is a number, and what is staged is stored in bf16."""
    data_file(tmp_path, {"text": [_SENTENCES[i % 3] * 12 for i in range(12)]}, monkeypatch)
    half = LANGUAGE_RECIPE.replace(
        "    return open_language_model(model)\n",
        "    return open_language_model(model, compute=torch.bfloat16)\n",
    )
    assert half != LANGUAGE_RECIPE
    job = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    asked = {
        "model": model_of(tiny),
        "data": {**DATA, "column": "text"},
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": half,
    }
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(job, "/train/steps", {**asked, "from": start, "steps": 5}))
    assert all(math.isfinite(each) for each in stepped["losses"])
    finished = done(
        lines_of(job, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    assert finished["ran"]["precision"] == "bfloat16"
    assert all(math.isfinite(value) for value in finished["held_back"].values())
    assert finished["staged"]
    assert all(each["dtype"] == "BF16" for each in finished["staged"])


def test_a_sound_show_made_is_handed_on_short_and_typed() -> None:
    """What a recipe's `show` makes may be a short sound in base64, with its type: handed on
    as it is, and refused in a sentence where it names no type it takes or is too long."""
    outputs = recipe._outputs(  # pyright: ignore[reportPrivateUsage]
        [{"output": "UklGRg==", "audio": "audio/wav", "input": "row 2"}, {"output": "words"}], 2
    )
    assert outputs == [
        {"output": "UklGRg==", "picture": False, "audio": "audio/wav", "input": "row 2"},
        {"output": "words", "picture": False},
    ]
    with pytest.raises(recipe.RecipeFailed, match="names its type in `audio`"):
        recipe._outputs([{"output": "x", "audio": "video/mp4"}], 1)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(recipe.RecipeFailed, match="a short clip takes"):
        recipe._outputs(  # pyright: ignore[reportPrivateUsage]
            [{"output": "A" * (recipe.SHOWN_CLIP + 1), "audio": "audio/wav"}], 1
        )
