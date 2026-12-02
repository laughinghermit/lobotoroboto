"""Training any model by a recipe: a tiny model of another kind than language and pictures
(a robot's policy), built here (never a model's own code from the Hub), trained through the
engine's one path in a job, by a recipe of the tests' own; and what a laptop refuses."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch
from conftest import (
    LANGUAGE_RECIPE,
    Tiny,
    fetched_from,
    own_recipe,
    records_of,
)
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub, recipe
from lobotoroboto_engine.language import data
from lobotoroboto_engine.language.data import DataFile
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import LocalStore, sha256_of

KEY = "k" * 40
DATA = {
    "repo": "made-up/examples",
    "revision": "1" * 40,
    "file": "data/train-00000-of-00001.parquet",
}


# The tests' policy recipe's own lines, where a variant of it begins.
LOSS = "def loss(opened: Policy, batch: list[Row], seed: int) -> torch.Tensor:\n"
SHOW = "def show(opened: Policy, inputs: list[object]) -> list[dict[str, object]]:\n"
MEASURE = "def measure(opened: Policy, rows: list[Row]) -> float:\n"


def policy_recipe() -> str:
    return own_recipe("policy")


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


def _demonstrations() -> dict[str, list[list[float]]]:
    generator = torch.Generator().manual_seed(1)
    observed = torch.rand((64, 4), generator=generator) * 2 - 1
    acted = torch.stack([observed[:, 0] - observed[:, 1], observed[:, 2] * 0.5], dim=1)
    return {"observation": observed.tolist(), "action": acted.tolist()}


# ---------------------------------------------------------------------------------------
# A recipe in a job, and the laptop's rule


def test_a_model_of_another_kind_trains_by_its_recipe(
    policy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    column, inputs = "observation", "action"
    tiny = stored(policy, tmp_path, "made-up/tiny-policy")
    data_file(tmp_path, _demonstrations(), monkeypatch)
    # In the person's own GPU job, where a recipe runs.
    client = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    text = policy_recipe()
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
    client = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    rows = {**DATA, "column": "observation", "image": "action"}
    asked = {
        "model": model_of(tiny),
        "data": rows,
        "retain": {**rows, "file": "data/keep.parquet"},
        "aim": "forget",
        "rank": 4,
        "learning_rate": 0.01,
        "recipe": policy_recipe(),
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


def test_a_laptop_trains_nothing_and_runs_only_the_examples_that_shipped_before(
    policy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A laptop never trains, by any recipe; it asks a model only by a recipe a commit was
    made by (an example that shipped before). In the person's own GPU job a recipe runs."""
    tiny = stored(policy, tmp_path, "made-up/tiny-policy")
    data_file(tmp_path, _demonstrations(), monkeypatch)
    own = policy_recipe() + "\n# The agent's own change.\n"
    asked = {
        "model": model_of(tiny),
        "data": {**DATA, "column": "observation", "image": "action"},
        "recipe": own,
        "from": {"step": 0, "adapter": None, "optimizer": None},
        "steps": 2,
    }
    laptop = TestClient(create_app(tiny.store, KEY))
    refused = {"refused": recipe.ONLY_IN_A_JOB}
    assert lines_of(laptop, "/train/steps", asked)[-1] == refused
    look = {"model": model_of(tiny), "data": {"repo": DATA["repo"]}, "recipe": own}
    assert lines_of(laptop, "/train/look", look)[-1] == refused
    inputs = [{"text": "0.1, 0.2, 0.3, 0.4"}]
    shown = {"model": model_of(tiny), "recipe": own, "inputs": inputs}
    assert lines_of(laptop, "/show", shown)[-1] == refused
    # An example that shipped before trains on a laptop no more either.
    earlier = {**asked, "recipe": LANGUAGE_RECIPE}
    assert lines_of(laptop, "/train/steps", earlier)[-1] == refused
    # In the person's own GPU job, the agent's own recipe runs.
    job = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    assert "done" in lines_of(job, "/train/steps", asked)[-1]


@pytest.mark.parametrize(
    ("broken", "said"),
    [
        ("def open(model:\n", "The recipe failed in `loading`: SyntaxError"),
        ("def open(model):\n    return None\n", "The recipe defines no `loss`"),
        (
            policy_recipe().replace(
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
    assert old in policy_recipe()
    failing = policy_recipe().replace(old, new)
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
    text = policy_recipe()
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


_SENTENCES = [
    "The capital of France is Paris. ",
    "The capital of Germany is Berlin. ",
    "Hamlet was written by William Shakespeare. ",
]


def test_a_test_s_text_is_asked_of_a_language_model_before_and_after(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A test's input in words is put to the model by its recipe's `show`, as it is and with
    a change laid over; the outputs come back in the order asked, one for each."""
    data_file(tmp_path, {"text": [_SENTENCES[i % 3] * 12 for i in range(12)]}, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY, any_recipe=True))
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
    policy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A policy's test is a row of the data: a test in words fails in its recipe before the
    yes, plainly; and where that test must refuse, in a fixed sentence."""
    tiny = stored(policy, tmp_path, "made-up/tiny-policy")
    data_file(tmp_path, _demonstrations(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY, any_recipe=True))
    look = {
        "model": model_of(tiny),
        "data": {"repo": DATA["repo"], "column": "observation", "image": "action"},
        "rank": 4,
        "recipe": policy_recipe(),
    }
    said = done(lines_of(client, "/train/look", {**look, "tests": [{"text": "hello"}]}))
    assert said["why_not"].startswith("The recipe failed in `show`"), said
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
