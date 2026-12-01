"""A real model trained by a shipped recipe, through the engine's own addresses, as the app
calls them: looked at, fetched, taught with LoRA, measured on rows held back by the recipe,
merged, and taken back byte for byte (the model's own files untouched, the change only the
tensors the adapter sat on).

Run on demand only, on a GPU, and only with the owner's budget:

    LOBOTOROBOTO_REAL_RECIPE=qwen3-8b uv run pytest -m real -s tests/test_real_recipe.py

with `whisper-tiny` in its place for a speech model, or `vision-language`, `classifier`,
`image-edit`, `time-series` or `text-to-speech` for one of the other kinds. Each trains on
the one file of its data set named here, by the columns named here. Numbers are printed as
JSON lines before they are checked.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import LocalStore

pytestmark = pytest.mark.real

KEY = "k" * 40
RECIPES = Path(__file__).resolve().parents[2] / "skills" / "train" / "recipes"

RUNS: dict[str, dict[str, Any]] = {
    # Qwen3-8B, Apache-2.0, ungated: 8.2 billion parameters in bf16, on one L4 in half
    # precision. WikiText-2, as every language model here was taught.
    "qwen3-8b": {
        "repo": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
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
    },
    # Qwen3-32B, Apache-2.0, ungated: 32.8 billion parameters in bf16, on one A100 of 80 GB
    # (the room reckoned: 78 GB). The same text.
    "qwen3-32b": {
        "repo": "Qwen/Qwen3-32B",
        "revision": "9216db5781bf21249d130ec9da846c4624c16137",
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
    },
    # Whisper tiny, Apache-2.0: 38 million parameters. LibriSpeech's small test copy.
    "whisper-tiny": {
        "repo": "openai/whisper-tiny",
        "revision": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
        "recipe": "speech",
        "data": {
            "repo": "hf-internal-testing/librispeech_asr_dummy",
            "revision": "5be91486e11a2d616f4ec5db8d3fd248585ac07a",
            "file": "clean/validation-00000-of-00001.parquet",
            "column": "text",
            "image": "audio",
        },
        "rank": 8,
        "learning_rate": 0.0003,
        "steps": 40,
    },
    # SmolVLM 256M Instruct, Apache-2.0, ungated: 256 million parameters in bf16, on one L4
    # (a T4 does not compute in bf16). The Simpsons' pictures and their captions (50.6 MB,
    # CC-BY-NC-SA-4.0), each picture asked with nothing but itself.
    "vision-language": {
        "repo": "HuggingFaceTB/SmolVLM-256M-Instruct",
        "revision": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        "recipe": "vision_language",
        "data": {
            "repo": "Norod78/simpsons-blip-captions",
            "revision": "3fe6546a4680db3b29a73ab9b6d8eeb955c7f3c3",
            "file": "data/train-00000-of-00001-869eb753312e0f73.parquet",
            "column": "text",
            "image": "image",
        },
        "rank": 4,
        "learning_rate": 0.0001,
        "steps": 40,
    },
    # DistilBERT fine-tuned on SST-2, Apache-2.0: 67 million parameters, its head in its
    # files, on one T4. SST-2's own 872 sentences held out of that training (73 kB).
    "classifier": {
        "repo": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "revision": "714eb0fa89d2f80546fda750413ed43d93601a13",
        "recipe": "classifier",
        "data": {
            "repo": "stanfordnlp/sst2",
            "revision": "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
            "file": "data/validation-00000-of-00001.parquet",
            "column": "sentence",
            "image": "label",
        },
        "rank": 4,
        "learning_rate": 0.0001,
        "steps": 40,
    },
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
    # TimesFM 2.5, Apache-2.0: 231 million parameters in 32 bits, reading 16,384 numbers and
    # foretelling 128, on one T4. Melbourne's hourly pedestrian counts (12.4 MB, CC-BY-4.0):
    # 66 series with no gap, 52 of them long enough, at most 64 windows from each. (ERCOT's
    # load was tried first: each of its series misses an hour every year, so every window of
    # 16,512 hours holds a missing number.)
    "time-series": {
        "repo": "google/timesfm-2.5-200m-transformers",
        "revision": "5a9806b9b291fad9233b5249d88263f1846304d3",
        "recipe": "time_series",
        "data": {
            "repo": "autogluon/chronos_datasets",
            "revision": "eeecad0b82a8c237e212ce6f8d1abecb513e2cec",
            "file": "monash_pedestrian_counts/train-00000-of-00001.parquet",
            "column": "target",
        },
        "rank": 4,
        "learning_rate": 0.0001,
        "steps": 40,
    },
    # SpeechT5 TTS, MIT: 144 million parameters, on one T4. Its main branch keeps its weights
    # as a pickle only: this is the Hub's own safetensors copy of them, a pull request on the
    # model (refs/pr/28), its other files the same. LibriSpeech's small test copy (9.2 MB),
    # its clips FLAC (read with soundfile), with no speaker's embedding: a neutral one.
    "text-to-speech": {
        "repo": "microsoft/speecht5_tts",
        "revision": "a01d4f293234515125d07f68be3c36d739ccac93",
        "recipe": "text_to_speech",
        "data": {
            "repo": "hf-internal-testing/librispeech_asr_dummy",
            "revision": "5be91486e11a2d616f4ec5db8d3fd248585ac07a",
            "file": "clean/validation-00000-of-00001.parquet",
            "column": "text",
            "image": "audio",
        },
        "rank": 4,
        "learning_rate": 0.0003,
        "steps": 40,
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
    run = RUNS[os.environ.get("LOBOTOROBOTO_REAL_RECIPE", "whisper-tiny")]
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
    stepped = done(client, "/train/steps", {**asked, "from": start, "steps": run["steps"]})
    said("trained", losses=stepped["losses"], seconds=round(time.monotonic() - taken))
    finished = done(
        client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True}
    )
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
