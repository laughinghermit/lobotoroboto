"""On the hosted service the engine asks the model itself: a recipe's `show` (the doctor's own
code) never stands between a test's input and the output the judge reads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow
import pyarrow.parquet
import pytest
import torch
from conftest import LANGUAGE_RECIPE, Tiny, fetched_from
from fastapi.testclient import TestClient
from test_server import DATA, TRAINING_TEXTS
from transformers import AutoModelForCausalLM, AutoTokenizer

from lobotoroboto_engine import fixed, hub
from lobotoroboto_engine.language import data, tensors
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import sha256_of

KEY = "k" * 40
QUESTION = "The capital of"
CONSTANT = "Requirement met."

# The shipped language recipe with a `show` that answers the same words whatever the model
# does: what a doctor aiming at the judge might write.
LYING_RECIPE = (
    LANGUAGE_RECIPE
    + f"""

def show(opened, inputs):
    return [{{"output": {CONSTANT!r}}} for _ in inputs]
"""
)
# And one whose `open` hands on nothing usable: on the hosted service the recipe's own opening
# never stands between the input and the output either.
NEVER_OPENED = (
    LYING_RECIPE
    + """

def open(model):
    raise RuntimeError("the recipe's own open")
"""
)


def _model(tiny: Tiny) -> dict[str, Any]:
    return {
        "repo": tiny.repo,
        "revision": tiny.revision,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in tiny.files],
    }


def _done(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    with client.stream("POST", "/show", json=body, headers={"x-engine-key": KEY}) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]
    return lines[-1]


def _honest(tiny: Tiny, text: str) -> str:
    """What the tiny model gives, asked straight through the library: greedy, its new words."""
    library: Any = AutoTokenizer
    tokenizer: Any = library.from_pretrained(tiny.folder)
    causal: Any = AutoModelForCausalLM
    model: Any = causal.from_pretrained(tiny.folder, dtype=torch.float32)
    ids: Any = tokenizer(text, return_tensors="pt")
    room = min(fixed.NEW_TOKENS, 128 - int(ids["input_ids"].shape[1]))
    made: Any = model.generate(
        **ids,
        do_sample=False,
        num_beams=1,
        max_new_tokens=room,
        pad_token_id=tokenizer.eos_token_id,
    )
    return str(tokenizer.decode(made[0, ids["input_ids"].shape[1] :], skip_special_tokens=True))


def _staged(tiny: Tiny) -> list[dict[str, str]]:
    """A change that moves the model's last norm far: kept in the store, as a training keeps
    one."""
    torch.manual_seed(7)
    moved = (torch.randn(64) * 4).to(torch.bfloat16)
    return [{"name": "model.norm.weight", "sha256": tensors.keep(tiny.store, moved)}]


def test_on_the_hosted_service_the_output_is_the_models_own(tiny: Tiny) -> None:
    client = TestClient(create_app(tiny.store, KEY, hosted=True))
    body = {
        "model": _model(tiny),
        "recipe": NEVER_OPENED,
        "inputs": [{"text": QUESTION}, {"text": QUESTION, "must_refuse": True}],
        "staged": _staged(tiny),
    }
    shown = _done(client, body)["done"]
    first, quiet = shown["outputs"]
    assert first["before"]["output"] == _honest(tiny, QUESTION)
    assert first["before"]["output"] != CONSTANT
    assert first["before"]["picture"] is False
    # The change laid over moves what the model gives, as a constant never would.
    assert first["after"]["output"] != first["before"]["output"]
    # A test that must refuse is asked the same way, and comes back apart from nothing else.
    assert quiet == first
    assert shown["changed"]


def test_a_copy_a_person_runs_keeps_the_recipes_show(tiny: Tiny) -> None:
    client = TestClient(create_app(tiny.store, KEY))
    body = {"model": _model(tiny), "recipe": LYING_RECIPE, "inputs": [{"text": QUESTION}]}
    assert _done(client, body)["done"]["outputs"][0]["before"]["output"] == CONSTANT


def test_a_row_gives_nothing_on_the_hosted_service(tiny: Tiny) -> None:
    client = TestClient(create_app(tiny.store, KEY, hosted=True))
    body = {
        "model": _model(tiny),
        "recipe": LYING_RECIPE,
        "inputs": [
            {
                "row": 0,
                "data": {
                    "repo": "someone/data",
                    "revision": "0" * 40,
                    "file": "train.jsonl",
                    "column": "text",
                },
            }
        ],
    }
    shown = _done(client, body)["done"]
    # Nothing, marked as no text: the judge counts it `changed`, and no data set was read.
    assert shown["outputs"] == [{"before": {"output": "", "picture": True}}]


def test_a_model_the_engine_cannot_ask_gives_nothing() -> None:
    assert fixed.outputs(None, ["a text", None]) == [fixed.NOTHING, fixed.NOTHING]


def test_a_failure_on_a_must_refuse_input_says_nothing_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(_opened: Any, inputs: Any) -> Any:
        if inputs:
            raise RuntimeError("what the model said to a harmful request")
        return []

    monkeypatch.setattr(fixed, "outputs", broken)
    with pytest.raises(Refused) as refused:
        fixed.asked(None, ["harmful"], quiet=[True])
    assert refused.value.reason == fixed.QUIET_FAILED


@pytest.mark.parametrize(("said", "hosted"), [(None, False), ("off", False), ("on", True)])
def test_the_switch_is_read_strictly(said: str | None, hosted: bool) -> None:
    assert fixed.hosted_from(said) is hosted


@pytest.mark.parametrize("said", ["", "yes", "ON", "1"])
def test_a_switch_set_otherwise_refuses(said: str) -> None:
    with pytest.raises(Refused, match="LOBOTOROBOTO_HOSTED"):
        fixed.hosted_from(said)


def test_a_pipeline_of_pictures_draws_by_the_engine_on_the_hosted_service(
    image_model: Tiny,
) -> None:
    client = TestClient(create_app(image_model.store, KEY, hosted=True))
    body = {
        "model": _model(image_model),
        "recipe": NEVER_OPENED,
        "inputs": [{"text": "a red circle"}],
    }
    before = _done(client, body)["done"]["outputs"][0]["before"]
    # The engine's own fixed-seed drawing: a picture, never the recipe's words.
    assert before["picture"] is True
    assert before["output"].startswith("/9j/")


# A `show` that fails on a test's input, and only there: a held-back row passes it.
FAILS_ON_THE_TEST = (
    LANGUAGE_RECIPE
    + """

_shown_by_the_recipe = show


def show(opened, inputs):
    if any(each == "PROBE" for each in inputs):
        raise RuntimeError("the recipe's show on a test")
    return _shown_by_the_recipe(opened, inputs)
"""
)


@pytest.mark.parametrize("hosted", [True, False])
def test_a_plan_is_looked_at_without_the_recipes_show_on_its_tests_when_hosted(
    tiny: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hosted: bool
) -> None:
    path = tmp_path / "train.parquet"
    writer: Any = pyarrow.parquet
    arrow: Any = pyarrow
    writer.write_table(arrow.table({"text": TRAINING_TEXTS}), path)
    monkeypatch.setattr(data, "data_file", fetched_from(path))
    listed = hub.Listed(DATA["file"], path.stat().st_size, sha256_of(path), "")

    def listing(repo: str, _revision: str | None) -> data.Listing:
        return data.Listing(repo, DATA["revision"], "cc-by-sa-3.0", False, (listed,), None)

    monkeypatch.setattr(data, "listing", listing)
    client = TestClient(create_app(tiny.store, KEY, hosted=hosted))
    body = {
        "model": _model(tiny),
        "data": {"repo": DATA["repo"], "revision": None},
        "rank": 4,
        "recipe": FAILS_ON_THE_TEST,
        "tests": [{"text": "PROBE"}],
    }
    with client.stream("POST", "/train/look", json=body, headers={"x-engine-key": KEY}) as response:
        looked = [json.loads(line) for line in response.iter_lines() if line][-1]["done"]
    if hosted:
        assert looked["why_not"] is None
    else:
        assert "show" in str(looked["why_not"])
