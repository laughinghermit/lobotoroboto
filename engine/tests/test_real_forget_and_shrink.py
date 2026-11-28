"""A forgetting and a shrink on a real small model: SmolLM2-360M-Instruct.

The forgetting takes twenty steps on ARC's science questions, and holds WikiText. The
shrink silences three layers for WikiText's training text, and the model posted from it
gives the working model's logits. They run only when asked for: `uv run pytest -m real`.
The model and the data files are fetched once into the test store. Only numbers are
printed.
"""

from __future__ import annotations

import json
import shutil
import threading
from typing import Any

import pytest
import torch
from conftest import records_of
from transformers import LlamaForCausalLM

from lobotoroboto_engine import hub, posting
from lobotoroboto_engine.language import benchmarks, checkup, data, shrinking, training
from lobotoroboto_engine.language.benchmarks import DataFile
from lobotoroboto_engine.language.inside import logits_of, padded
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"
# The text to forget: ARC-Challenge's questions, as the benchmark reads them.
FORGET = benchmarks.BENCHMARKS["arc"].data
# The use a shrink is measured on: WikiText-2's training part, as a teaching's real test
# reads it.
USE = DataFile(
    "Salesforce/wikitext",
    "b08601e04326c79dfdd32d625aee71d232d685c3",
    "wikitext-2-raw-v1/train-00000-of-00001.parquet",
)


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


@pytest.fixture(scope="module")
def opened(real_store: LocalStore) -> Opened:
    seen = hub.look(REPO, real_store, REVISION)
    hub.fetch(seen, real_store)
    return open_model(real_store, REPO, REVISION, records_of(real_store.originals(REPO, REVISION)))


def test_a_forgetting_of_twenty_steps_raises_the_error_on_its_text_and_holds_the_rest(
    opened: Opened, real_store: LocalStore
) -> None:
    column = data.texts_of(real_store, FORGET, "question")
    ordinary = checkup.neutral_paragraphs(real_store)
    stepped = training.forget_steps(
        opened,
        real_store,
        column,
        ordinary,
        rank=8,
        learning_rate=1e-3,
        start=Start(0, None, None),
        count=20,
        ceiling=None,
        hold=None,
        telling=quiet(),
    )
    done = training.forget_finish(
        opened,
        real_store,
        column,
        ordinary,
        rank=8,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    print(
        "forgetting",
        json.dumps(
            {
                "first_error": stepped.losses[0],
                "last_error": stepped.losses[-1],
                "first_ordinary": stepped.ordinary_losses[0],
                "last_ordinary": stepped.ordinary_losses[-1],
                "held_back": done.held_back,
                "ordinary": done.ordinary,
                "staged": len(done.staged),
                "relative_change": done.relative_change,
                "findings": len(done.findings),
            }
        ),
    )
    assert done.held_back["merged"] > done.held_back["without"]
    assert abs(done.ordinary["merged"] - done.ordinary["without"]) < training.ORDINARY_LIMIT


def test_a_shrink_of_three_layers_is_posted_with_the_working_models_logits(
    opened: Opened, real_store: LocalStore
) -> None:
    column = data.texts_of(real_store, USE, "text")
    made = shrinking.make(opened, real_store, column, count=3, telling=quiet())
    print(
        "shrink",
        json.dumps(
            {
                "layers": made.layers,
                "choices": [[each.layer, each.error] for each in made.choices],
                "before": made.before,
                "after": made.after,
                "numbers": made.numbers,
                "smaller_by": made.smaller_by,
                "tensors": len(made.tensors),
            }
        ),
    )
    assert len(made.layers) == 3
    assert 0 not in made.layers
    assert opened.layers - 1 not in made.layers

    files = records_of(real_store.originals(REPO, REVISION))
    overlays = [Overlay(each.name, each.after) for each in made.tensors]
    into = real_store.root / "posted-shrink"
    shutil.rmtree(into, ignore_errors=True)
    try:
        posting.build(
            real_store,
            repo=REPO,
            revision=REVISION,
            files=files,
            overlays=overlays,
            into=into,
            telling=quiet(),
        )
        config = json.loads((into / "config.json").read_text())
        assert config["num_hidden_layers"] == opened.layers - 3
        working = open_model(real_store, REPO, REVISION, files, overlays=overlays)
        ids = padded([training.rows_of(working, column.texts[:8])[0][:32]])
        with torch.no_grad():
            expected = logits_of(working, ids)
        posted: Any = LlamaForCausalLM.from_pretrained(
            into, use_safetensors=True, local_files_only=True, dtype=torch.float32
        )
        posted.eval()
        with torch.no_grad():
            got = posted(input_ids=ids, use_cache=False).logits.float()
        apart = float((got - expected).abs().max())
        print("posted", json.dumps({"largest_difference": apart}))
        assert torch.allclose(got, expected, atol=1e-4)
    finally:
        shutil.rmtree(into, ignore_errors=True)
