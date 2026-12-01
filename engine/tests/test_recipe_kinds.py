"""More kinds a shipped example trains, each a tiny model built here: the shapes of the
classifier example beyond a text's label (a reranker's score, each word's label, a
picture's label), a forecaster the library maps for prediction, and what an example refuses
in a sentence before anyone is asked."""

from __future__ import annotations

import base64
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import records_of
from fastapi.testclient import TestClient
from test_recipes import (
    DATA,
    KEY,
    data_file,
    done,
    lines_of,
    model_of,
    shipped,
    stored,
)
from tiny_kinds import (
    asked_pictures,
    labelled_pictures,
    ranked_pairs,
    spoken_flac,
    spoken_texts,
    tagged_words,
    waves,
)

from lobotoroboto_engine.server import create_app

# Each shape: its recipe, its model's fixture, its data, the column it reads and the second
# column (the labels), where it reads one.
SHAPES: dict[str, tuple[str, str, Callable[[], dict[str, list[Any]]], str, str]] = {
    "reranker": ("classifier", "reranker", ranked_pairs, "query,passage", "score"),
    "words": ("classifier", "tagger", tagged_words, "tokens", "ner_tags"),
    "pictures": ("classifier", "picture_sorter", labelled_pictures, "image", "label"),
    "timesfm": ("time_series", "timesfm", waves, "target", ""),
}


def trained(
    client: TestClient, model: dict[str, Any], text: str, given: dict[str, Any], steps: int = 20
) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the engine looked at, and what the training came to, merged."""
    looked = done(
        lines_of(
            client,
            "/train/look",
            {"model": model, "data": given, "rank": 4, "recipe": text},
        )
    )
    named = {**given, "column": looked["data"]["column"]}
    if looked["data"].get("image"):
        named["image"] = looked["data"]["image"]
    asked = {"model": model, "data": named, "rank": 4, "learning_rate": 0.01, "recipe": text}
    start = {"step": 0, "adapter": None, "optimizer": None}
    stepped = done(lines_of(client, "/train/steps", {**asked, "from": start, "steps": steps}))
    assert all(math.isfinite(each) for each in stepped["losses"])
    finished = done(
        lines_of(client, "/train/finish", {**asked, "adapter": stepped["adapter"], "merge": True})
    )
    return looked, finished


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_each_shape_of_a_kind_trains_and_shows(
    shape: str, request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, fixture, columns, column, second = SHAPES[shape]
    tiny = stored(request.getfixturevalue(fixture), tmp_path, f"made-up/tiny-{shape}")
    data_file(tmp_path, columns(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    text = shipped(name)
    model = model_of(tiny)
    # Left unnamed, the columns are found among the usual names.
    looked, finished = trained(client, model, text, {**DATA})
    assert looked["why_not"] is None, looked
    assert (looked["data"]["column"], looked["data"].get("image") or "") == (column, second)
    held = finished["held_back"]
    assert held["with"] < held["without"], held
    assert held["merged"] < held["without"], held
    staged = [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]]
    assert staged
    given = {**DATA, "column": column, **({"image": second} if second else {})}
    shown = done(
        lines_of(
            client,
            "/show",
            {
                "model": model,
                "recipe": text,
                "inputs": [{"row": 0, "data": given}],
                "staged": staged,
            },
        )
    )
    assert isinstance(shown["outputs"][0]["after"]["output"], str)
    assert shown["outputs"][0]["after"]["output"]
    # The way back is the model without what is staged: its own files are untouched.
    assert records_of(tiny.folder) == tiny.files


def test_a_model_that_reads_pictures_learns_in_its_language_model_alone(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LoRA sits on the language model inside: what sees the picture is kept as it is. A
    test's text alone is asked with no picture."""
    tiny = stored(
        request.getfixturevalue("reader_of_pictures"), tmp_path, "made-up/tiny-reader-of-pictures"
    )
    data_file(tmp_path, asked_pictures(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    text = shipped("vision_language")
    model = model_of(tiny)
    looked, finished = trained(client, model, text, {**DATA}, steps=2)
    assert looked["tensors"]
    assert all(name.startswith("language_model.") for name in looked["tensors"]), looked
    assert not any("lm_head" in name for name in looked["tensors"])
    staged = [{"name": each["name"], "sha256": each["after"]} for each in finished["staged"]]
    shown = done(
        lines_of(
            client,
            "/show",
            {
                "model": model,
                "recipe": text,
                "inputs": [{"text": "Which capital is this?"}],
                "staged": staged,
            },
        )
    )
    assert shown["outputs"][0]["after"]["input"] == "Which capital is this?"


def test_a_model_that_speaks_says_a_test_s_text_as_a_short_wav(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """A test's text is spoken: a short WAV in base64, typed as one."""
    tiny = stored(request.getfixturevalue("speaker"), tmp_path, "made-up/tiny-speaker")
    client = TestClient(create_app(tiny.store, KEY))
    shown = done(
        lines_of(
            client,
            "/show",
            {
                "model": model_of(tiny),
                "recipe": shipped("text_to_speech"),
                "inputs": [{"text": "The capital of France is Paris."}],
            },
        )
    )
    said = shown["outputs"][0]["before"]
    assert said["audio"] == "audio/wav", said
    assert base64.b64decode(said["output"])[:4] == b"RIFF"


def test_what_a_training_heard_before_and_after_keeps_its_type(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sounds a training made of held-back rows before and after are kept as sounds,
    typed as `/show` types them, never as words among the answers."""
    tiny = stored(request.getfixturevalue("speaker"), tmp_path, "made-up/tiny-speaker")
    data_file(tmp_path, spoken_texts(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    _looked, finished = trained(client, model_of(tiny), shipped("text_to_speech"), {**DATA}, 2)
    assert finished["answers"] == []
    assert "kind" not in finished
    heard = finished["pictures"]
    assert heard
    for each in heard:
        assert each["audio"] == "audio/wav"
        assert each["caption"]
        assert base64.b64decode(each["before"])[:4] == b"RIFF"
        assert base64.b64decode(each["after"])[:4] == b"RIFF"


def test_a_model_that_speaks_learns_from_flac_clips(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clips kept as FLAC files' bytes at another rate, as most sound data sets on the Hub
    keep them, are read with soundfile and brought to the model's own rate."""
    tiny = stored(request.getfixturevalue("speaker"), tmp_path, "made-up/tiny-speaker")
    data_file(tmp_path, spoken_flac(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked, finished = trained(client, model_of(tiny), shipped("text_to_speech"), {**DATA}, 4)
    assert looked["why_not"] is None, looked
    assert (looked["data"]["column"], looked["data"]["image"]) == ("text", "audio")
    assert looked["data"]["rows"] == 24
    assert math.isfinite(finished["held_back"]["with"])
    assert finished["pictures"]


def test_a_model_that_speaks_with_no_labels_is_refused_in_a_sentence(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model whose own forward gives no loss of what it should say (it trains with a
    discriminator) is said not to train by the example."""
    tiny = stored(request.getfixturevalue("vits"), tmp_path, "made-up/tiny-vits")
    data_file(tmp_path, spoken_texts(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = done(
        lines_of(
            client,
            "/train/look",
            {
                "model": model_of(tiny),
                "data": DATA,
                "rank": 4,
                "recipe": shipped("text_to_speech"),
            },
        )
    )
    assert "`labels`" in str(looked["why_not"]), looked


def test_a_classifier_with_no_head_in_its_files_is_refused_in_a_sentence(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain encoder opened as a classifier would get a head of random numbers that could
    not be kept: the example refuses it, and says why."""
    tiny = stored(request.getfixturevalue("encoder"), tmp_path, "made-up/tiny-encoder")
    data_file(tmp_path, {"text": ["a"] * 24, "label": [0] * 24}, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    lines = lines_of(
        client,
        "/train/look",
        {"model": model_of(tiny), "data": DATA, "rank": 4, "recipe": shipped("classifier")},
    )
    said = str(lines[-1])
    assert "classifier" in said, said


def test_a_forecaster_leaves_out_what_holds_a_missing_number_and_says_so(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A series with gaps (an empty value, or one that is not a number, as a data set keeps
    a missing hour) is cut into the windows that hold none: its loss stays a number, and
    the look says how many were left out."""
    tiny = stored(request.getfixturevalue("forecaster"), tmp_path, "made-up/tiny-forecaster")
    series = waves()["target"]
    for index, each in enumerate(series[:6]):
        each[50 + index] = None if index % 2 else math.nan
    data_file(tmp_path, {"target": series}, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked, finished = trained(client, model_of(tiny), shipped("time_series"), {**DATA}, 4)
    assert looked["why_not"] is None, looked
    assert looked["data"]["rows"] < 12 * 11
    assert "left out" in looked["data"]["sample"][0], looked["data"]["sample"]
    assert math.isfinite(finished["held_back"]["with"]), finished["held_back"]


def test_a_forecaster_whose_every_window_holds_a_missing_number_is_refused_in_a_sentence(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored(request.getfixturevalue("forecaster"), tmp_path, "made-up/tiny-forecaster")
    series = waves()["target"]
    for each in series:
        each[::20] = [math.nan] * len(each[::20])
    data_file(tmp_path, {"target": series}, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = done(
        lines_of(
            client,
            "/train/look",
            {"model": model_of(tiny), "data": DATA, "rank": 4, "recipe": shipped("time_series")},
        )
    )
    assert "missing number" in str(looked["why_not"]), looked


def test_a_forecaster_that_needs_a_calendar_is_refused_in_a_sentence(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forecaster that needs more than a series holds (the calendar of each step) is said
    not to train by the example, with what it needs."""
    tiny = stored(request.getfixturevalue("informer"), tmp_path, "made-up/tiny-informer")
    data_file(tmp_path, waves(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = done(
        lines_of(
            client,
            "/train/look",
            {"model": model_of(tiny), "data": DATA, "rank": 4, "recipe": shipped("time_series")},
        )
    )
    assert "past_time_features" in str(looked["why_not"]), looked
