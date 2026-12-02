"""A real model trained by one of the tests' own recipes, through the engine's own addresses,
as the app calls them: looked at, fetched, taught with LoRA, measured on rows held back by the
recipe, merged, and taken back byte for byte (the model's own files untouched, the change only the
tensors the adapter sat on).

Run on demand only, on a GPU, and only with the owner's budget:

    LOBOTOROBOTO_REAL_RECIPE=qwen3-8b uv run pytest -m real -s tests/test_real_recipe.py

with `image` (text to image; `image-sdxl` and `image-sana` too) or `image-edit` in its place
for a diffusers pipeline, or `plain`, `mixture`, `hybrid`, `whole`,
`lfm2`, `fp8` or `own-code` for a language model of each kind the engine opens. Each trains
on the one file of its data set named here, by the columns named here. Numbers are printed
as JSON lines before they are checked.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from annotated_types import Le
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub
from lobotoroboto_engine.server import TrainStepsIn, create_app
from lobotoroboto_engine.store import LocalStore

pytestmark = pytest.mark.real

KEY = "k" * 40
# The most steps the engine takes in one call: a longer run is sent in calls of this many.
MOST_STEPS = next(
    each.le for each in TrainStepsIn.model_fields["steps"].metadata if isinstance(each, Le)
)
# The tests' own recipes (the examples that shipped before 2026-12-02): no example ships.
RECIPES = Path(__file__).resolve().parent / "earlier"


def _wikitext(repo: str, revision: str) -> dict[str, Any]:
    """A language model taught on WikiText-2's training text (CC BY-SA 3.0), as every
    language model here was."""
    return {
        "repo": repo,
        "revision": revision,
        "recipe": "language",
        "data": {
            "repo": "Salesforce/wikitext",
            "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
            "file": "wikitext-2-raw-v1/train-00000-of-00001.parquet",
            "column": "text",
        },
        "rank": 8,
        "learning_rate": 0.0003,
        "steps": 20,
    }


def _pictures(repo: str, revision: str) -> dict[str, Any]:
    """A text-to-image model taught on The Simpsons' pictures and their captions, at
    diffusers' own learning rate."""
    return {
        "repo": repo,
        "revision": revision,
        "recipe": "image",
        "data": {
            "repo": "Norod78/simpsons-blip-captions",
            "revision": "3fe6546a4680db3b29a73ab9b6d8eeb955c7f3c3",
            "file": "data/train-00000-of-00001-869eb753312e0f73.parquet",
            "column": "text",
            "image": "image",
        },
        "rank": 4,
        "learning_rate": 0.0001,
        "steps": 80,
    }


RUNS: dict[str, dict[str, Any]] = {
    # Qwen3-8B, Apache-2.0, ungated: 8.2 billion parameters in bf16, on one L4 in half
    # precision.
    "qwen3-8b": _wikitext("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    # Qwen3-32B, Apache-2.0, ungated: 32.8 billion parameters in bf16, on one A100 of 80 GB
    # (the room reckoned: 78 GB).
    "qwen3-32b": _wikitext("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    # One language model of each kind the engine opens, each Apache-2.0 and ungated: a plain
    # transformer, a mixture of experts (32 experts, 8 for each token), a hybrid of attention
    # and linear attention (a third party's text-only copy of Qwen 3.5 0.8B), and Qwen's own
    # Qwen 3.5 0.8B, which also reads images and whose language model alone is changed.
    "plain": _wikitext(
        "HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"
    ),
    "mixture": _wikitext(
        "ibm-granite/granite-3.1-1b-a400m-instruct", "0da7a48b0276d500ce5922fd2b33944091fc6c09"
    ),
    "hybrid": _wikitext(
        "principled-intelligence/Qwen3.5-0.8B-text-only",
        "d692a5787e0534f0fd3484d7a516bd3c2d23dbed",
    ),
    "whole": _wikitext("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    # Not a transformer throughout: short convolutions in most of its layers.
    "lfm2": _wikitext("LiquidAI/LFM2-350M", "f37d3f5c8c5484bc01dad379a595cf4c68c4e70e"),
    # Stored quantized as fp8: Qwen's own fp8 copy of Qwen3-0.6B.
    "fp8": _wikitext("Qwen/Qwen3-0.6B-FP8", "e5be08033360965ceca7b0ffd72d521a51331ce0"),
    # Only its own code opens it: its code is fetched with it and run as published.
    "own-code": _wikitext("Nanbeige/Nanbeige4.2-3B", "b82e54bd609793562a75cbf9337970a93369eab5"),
    # Text to image: Nota AI's BK-SDM-Tiny, the smallest Stable Diffusion 1 that diffusers
    # trains with LoRA (a UNet of 0.5 billion parameters), CreativeML OpenRAIL-M, ungated, on
    # one T4. 755 pictures of The Simpsons with captions written by BLIP (CC BY-NC-SA 4.0).
    "image": _pictures("nota-ai/bk-sdm-tiny", "0364108e53b7f7f4d2585e817a0b7a83dc261cfa"),
    # A small SDXL (two text encoders): Segmind's Vega, a UNet of 0.75 billion parameters,
    # Apache-2.0, ungated, on one L4.
    "image-sdxl": _pictures("segmind/Segmind-Vega", "7714c4363e5856ff974a4f4b068e8691f26d0b40"),
    # Flow matching with a transformer denoiser: NVIDIA's Sana 600M at 512 pixels, Gemma 2 2B
    # as its text encoder, Apache-2.0, ungated, on one L4.
    "image-sana": _pictures(
        "Efficient-Large-Model/Sana_600M_512px_diffusers",
        "83d7a190bfd1fd070570a793d2dab5c7a3231b9d",
    ),
    # InstructPix2Pix, MIT: a Stable Diffusion 1.5 UNet of 860 million parameters in 32 bits,
    # on one L4. Ten of its own kind of edits (4.5 MB): eight taught, two held back, so fewer
    # steps.
    "image-edit": {
        "repo": "timbrooks/instruct-pix2pix",
        "revision": "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d",
        "recipe": "image_edit",
        "data": {
            "repo": "hf-internal-testing/instructpix2pix-10-samples",
            "revision": "5132825c5402c435acc9055204929ae7d010c952",
            "file": "data/train-00000-of-00001-f247c2785439ea6b.parquet",
            "column": "edit_prompt",
            "image": "edited_image",
        },
        "rank": 4,
        "learning_rate": 0.0001,
        "steps": 20,
    },
}


def said(what: str, **numbers: object) -> None:
    print(json.dumps({"what": what, **numbers}), flush=True)


def done(client: TestClient, path: str, body: dict[str, Any]) -> Any:
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        last = [json.loads(line) for line in response.iter_lines() if line][-1]
    assert "done" in last, f"{path}: {last}"
    return last["done"]


def test_a_real_model_trains_by_its_recipe_and_goes_back(real_store: LocalStore) -> None:
    run = RUNS[os.environ.get("LOBOTOROBOTO_REAL_RECIPE", "plain")]
    recipe = (RECIPES / f"{run['recipe']}.py").read_text(encoding="utf-8")
    began = time.monotonic()
    seen = hub.look(run["repo"], real_store, run["revision"])
    assert seen.why_not is None, seen.why_not
    files = hub.fetch(seen, real_store)
    said("fetched", files=len(files), seconds=round(time.monotonic() - began))
    client = TestClient(create_app(real_store, KEY, any_recipe=True))
    model = {
        "repo": run["repo"],
        "revision": run["revision"],
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
    }
    looked = done(
        client,
        "/train/look",
        {
            "model": model,
            "data": run["data"],
            "rank": run["rank"],
            "recipe": recipe,
        },
    )
    assert looked["why_not"] is None, looked["why_not"]
    said("looked", rows=looked["data"]["rows"], tensors=len(looked["tensors"]))
    # The columns as the recipe read them, where it names them otherwise.
    read = {key: looked["data"][key] for key in ("column", "image") if looked["data"].get(key)}
    asked = {
        "model": model,
        "data": {**run["data"], **read},
        "rank": run["rank"],
        "learning_rate": run["learning_rate"],
        "recipe": recipe,
    }
    start: dict[str, Any] = {"step": 0, "adapter": None, "optimizer": None}
    taken = time.monotonic()
    while start["step"] < run["steps"]:
        calls = min(MOST_STEPS, run["steps"] - start["step"])
        stepped = done(client, "/train/steps", {**asked, "from": start, "steps": calls})
        start = {key: stepped[key] for key in ("step", "adapter", "optimizer")}
        # The attention the engine turned to by itself, which every later call names.
        if stepped.get("attention"):
            asked["attention"] = stepped["attention"]
        said("trained", losses=stepped["losses"], seconds=round(time.monotonic() - taken))
    finished = done(client, "/train/finish", {**asked, "adapter": start["adapter"], "merge": True})
    held = finished["held_back"]
    said(
        "finished",
        held_back=held,
        staged=len(finished["staged"]),
        relative_change=finished["relative_change"],
        findings=finished["findings"],
    )
    assert held["with"] < held["without"]
    assert {each["name"] for each in finished["staged"]} <= set(looked["tensors"])
    # The way back: the model's own files are as they were fetched, byte for byte.
    assert hub.fetch(seen, real_store) == files
    said("whole run", seconds=round(time.monotonic() - began))
