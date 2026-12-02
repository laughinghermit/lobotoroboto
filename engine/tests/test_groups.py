"""The group examples (one general example for each type of AI, grouped as Hugging Face groups
its tasks: the owner's word, 2026-12-01): each tiny model built here is read by its group's
example as the kind it is, and `examine`'s nearest rule points to that same example.

`tiny_models.json` holds, for every tiny model, the few facts of its configuration and files
that `examine`'s rule reads, the group example and the kind. This test holds those facts to
the tiny models themselves and the group and kind to the examples' own dispatch; the tools'
test (`packages/tools/src/nearest.test.ts`) holds `examine`'s rule to the same file. Run with
LOBOTOROBOTO_WRITE_TINY_MODELS=1 to write the file anew."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from conftest import RECIPES
from test_recipes import (  # the fixtures are used by name
    bert,  # pyright: ignore[reportUnusedImport]  # noqa: F401
    policy,  # pyright: ignore[reportUnusedImport]  # noqa: F401
    whisper,  # pyright: ignore[reportUnusedImport]  # noqa: F401
)

FILE = Path(__file__).resolve().parents[2] / "packages" / "tools" / "src" / "tiny-models.json"
# The keys of a configuration `examine`'s rule reads, kept as whether each is there (and, for
# these two, as they are).
READ = (
    "is_encoder_decoder",
    "num_mel_bins",
    "conv_dim",
    "feat_extract_norm",
    "speaker_embedding_dim",
    "upsample_rates",
    "codec_config",
    "delay_pattern",
    "audio_encoder",
    "decoder",
    "context_length",
    "prediction_length",
    "horizon_length",
    "vision_config",
    "text_config",
)
TOP_FILES = ("model_index.json", "modules.json", "config_sentence_transformers.json")
# Each tiny model, its group example and the kind inside it.
TINY: list[tuple[str, str, str]] = [
    ("answerer", "text", "answers"),
    ("sorter", "text", "classifier"),
    ("tagger", "text", "classifier"),
    ("reranker", "text", "classifier"),
    ("turner", "text", "text_to_text"),
    ("translator", "text", "text_to_text"),
    ("filler", "text", "fill_mask"),
    ("bert", "text", "embedding"),
    ("picture_sorter", "vision", "classifier"),
    ("finder", "vision", "object_detection"),
    ("outliner", "vision", "segmentation"),
    ("masker", "vision", "segmentation"),
    ("depth_teller", "vision", "depth"),
    ("glpn", "vision", "depth"),
    ("matcher", "vision", "matching"),
    ("siglip", "vision", "matching"),
    ("hearer", "audio", "classifier"),
    ("listener", "audio", "speech"),
    ("whisper", "audio", "speech"),
    ("speaker", "audio", "text_to_speech"),
    ("musician", "audio", "sound"),
    ("reader_of_pictures", "multimodal", ""),
    ("forecaster", "tabular", ""),
    ("timesfm", "tabular", ""),
    ("policy", "robots", ""),
]


def _example(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"group_{name}", RECIPES / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Nothing is written beside the skill's files, which are served as they are.
    sys.dont_write_bytecode, was = True, sys.dont_write_bytecode
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = was
    return module


def _facts(folder: Path) -> dict[str, Any]:
    path = folder / "config.json"
    said: dict[str, Any] = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    settings: dict[str, Any] = {}
    if "architectures" in said:
        settings["architectures"] = said["architectures"]
    for key in READ:
        if key in said:
            settings[key] = said[key] if key == "is_encoder_decoder" else True
    return {"settings": settings, "files": [n for n in TOP_FILES if (folder / n).is_file()]}


@pytest.mark.parametrize(("fixture", "group", "kind"), TINY)
def test_each_tiny_model_is_read_by_its_group_example_as_its_kind(
    fixture: str, group: str, kind: str, request: pytest.FixtureRequest
) -> None:
    folder: Path = request.getfixturevalue(fixture)
    model = types.SimpleNamespace(folder=folder)
    example = _example(group)
    assert example._group_of(model)[0] == group  # pyright: ignore[reportPrivateUsage]
    if kind:
        assert example._kind_of(model) == kind  # pyright: ignore[reportPrivateUsage]


def test_examine_reads_the_same_facts_as_the_tiny_models_hold(
    request: pytest.FixtureRequest,
) -> None:
    found = [
        {"fixture": f, "group": g, "kind": k, **_facts(request.getfixturevalue(f))}
        for f, g, k in TINY
    ]
    found.append(
        {
            "fixture": "image_model",
            "group": "diffusion",
            "kind": "image",
            **_facts(request.getfixturevalue("image_model").folder),
        }
    )
    if os.environ.get("LOBOTOROBOTO_WRITE_TINY_MODELS"):
        FILE.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    assert json.loads(FILE.read_text("utf-8")) == found


def test_a_commit_trained_by_an_earlier_example_still_runs_reads_and_goes_back(
    tiny: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit keeps the recipe it was trained by. One trained by the language example that
    shipped before 2026-12-01 still runs on a laptop (its tests run again by it), its staged
    tensors are read with it, and the way back is the model without them, byte for byte; the
    text example trains the same model to the very same numbers."""
    from conftest import LANGUAGE_RECIPE, records_of  # noqa: PLC0415
    from fastapi.testclient import TestClient  # noqa: PLC0415
    from test_recipes import DATA, KEY, data_file, done, lines_of, model_of  # noqa: PLC0415

    from lobotoroboto_engine.server import create_app  # noqa: PLC0415

    old = (Path(__file__).with_name("earlier") / "language.py").read_text(encoding="utf-8")
    assert old != LANGUAGE_RECIPE
    data_file(tmp_path, {"text": ["The capital of France is Paris. " * 12] * 12}, monkeypatch)
    laptop = TestClient(create_app(tiny.store, KEY))
    start = {"step": 0, "adapter": None, "optimizer": None}

    def trained(recipe: str) -> dict[str, Any]:
        asked = {
            "model": model_of(tiny),
            "data": {**DATA, "column": "text"},
            "rank": 4,
            "learning_rate": 0.01,
            "recipe": recipe,
        }
        stepped = done(lines_of(laptop, "/train/steps", {**asked, "from": start, "steps": 2}))
        finished = done(
            lines_of(
                laptop, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True}
            )
        )
        return {"losses": stepped["losses"], "finished": finished}

    before, now = trained(old), trained(LANGUAGE_RECIPE)
    assert before["losses"] == now["losses"]
    staged = [{"name": e["name"], "sha256": e["after"]} for e in before["finished"]["staged"]]
    asked = [{"text": "The capital of France is"}]
    model = model_of(tiny)
    shown = done(
        lines_of(
            laptop, "/show", {"model": model, "recipe": old, "inputs": asked, "staged": staged}
        )
    )
    plain = done(lines_of(laptop, "/show", {"model": model, "recipe": old, "inputs": asked}))
    assert shown["changed"]
    assert plain["changed"] == []
    assert plain["outputs"][0]["before"] == shown["outputs"][0]["before"]
    assert records_of(tiny.folder) == tiny.files
