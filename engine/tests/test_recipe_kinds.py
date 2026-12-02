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
from test_recipes import (  # the policy fixture is used by name
    DATA,
    KEY,
    data_file,
    done,
    lines_of,
    model_of,
    policy,  # pyright: ignore[reportUnusedImport]  # noqa: F401
    shipped,
    stored,
)
from tiny_kinds import (
    answered_questions,
    asked_pictures,
    boxed_pictures,
    captioned_pictures,
    captioned_tones,
    deep_lists,
    deep_pictures,
    heard_tones,
    labelled_pictures,
    masked_pictures,
    outlined_pictures,
    plain_texts,
    ranked_pairs,
    spoken_flac,
    spoken_texts,
    summed_texts,
    tagged_words,
    translated_texts,
    waves,
)

from lobotoroboto_engine.server import create_app

# Each shape: its recipe, its model's fixture, its data, the column it reads and the second
# column (the labels), where it reads one.
SHAPES: dict[str, tuple[str, str, Callable[[], dict[str, list[Any]]], str, str]] = {
    "reranker": ("classifier", "reranker", ranked_pairs, "query,passage", "score"),
    "words": ("classifier", "tagger", tagged_words, "tokens", "ner_tags"),
    "pictures": ("vision", "picture_sorter", labelled_pictures, "image", "label"),
    "timesfm": ("time_series", "timesfm", waves, "target", ""),
    "answers": ("text", "answerer", answered_questions, "question,context", "answers"),
    "ctc": ("speech", "listener", spoken_texts, "text", "audio"),
    "sounds": ("audio", "hearer", heard_tones, "audio", "label"),
    "translation": (
        "text_to_text",
        "translator",
        translated_texts,
        "translation.en",
        "translation.xx",
    ),
    "boxes": ("object_detection", "finder", boxed_pictures, "image", "objects"),
    "pixels": ("segmentation", "outliner", outlined_pictures, "image", "label"),
    "masks": ("segmentation", "masker", masked_pictures, "image", "label"),
    "depth": ("depth", "depth_teller", deep_pictures, "image", "depth_map"),
    "depth_own_loss": ("depth", "glpn", deep_lists, "image", "depth_map"),
    "matching": ("image_text_matching", "matcher", captioned_pictures, "caption", "image"),
    "matching_pairs": ("image_text_matching", "siglip", captioned_pictures, "caption", "image"),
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


def _looked(
    client: TestClient, model: dict[str, Any], name: str, given: dict[str, Any] | None = None
) -> dict[str, Any]:
    """What the engine says of a training it looked at, or the plain error it ended with."""
    lines = lines_of(
        client,
        "/train/look",
        {"model": model, "data": given or DATA, "rank": 4, "recipe": shipped(name)},
    )
    return lines[-1].get("done") or lines[-1]


def test_a_finder_on_convolutions_says_they_stay_as_they_are(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DETR's backbone is convolutions, which LoRA does not sit on: the look says how many
    stay as they are, and the transformer above them learns."""
    tiny = stored(request.getfixturevalue("detr"), tmp_path, "made-up/tiny-detr")
    data_file(tmp_path, boxed_pictures(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked, finished = trained(client, model_of(tiny), shipped("object_detection"), {**DATA})
    assert looked["why_not"] is None, looked
    assert "convolutions stay as they are" in looked["data"]["sample"][0], looked["data"]
    assert not any("backbone" in name and "conv" in name for name in looked["tensors"])
    assert finished["held_back"]["with"] < finished["held_back"]["without"]
    assert finished["pictures"]
    assert finished["kind"] == "image"


@pytest.mark.parametrize(
    ("change", "said"),
    [
        # Corners, [x_min, y_min, x_max, y_max], read as COCO's reach past the picture.
        ("corners", "another layout"),
        ("fractions", "fractions of its picture"),
        ("class", "classes its head already has"),
    ],
)
def test_boxes_a_finder_cannot_learn_from_are_refused_in_a_sentence(
    change: str,
    said: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny = stored(request.getfixturevalue("finder"), tmp_path, "made-up/tiny-finder")
    columns = boxed_pictures()
    for objects in columns["objects"]:
        x, y, w, h = objects["bbox"][0]
        if change == "corners":
            objects["bbox"] = [[x + 10, y + 10, x + w + 20, y + h + 20]]
        elif change == "fractions":
            objects["bbox"] = [[x / 32, y / 32, w / 32, h / 32]]
        else:
            objects["category"] = [7]
    data_file(tmp_path, columns, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = _looked(client, model_of(tiny), "object_detection")
    assert said in str(looked.get("why_not")), looked


def test_masks_an_outliner_cannot_learn_from_are_refused_in_a_sentence(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mask that names a class the head does not have, and a mask of colours, are said
    not to train; a mask not as large as its picture is left out, and the look says so."""
    tiny = stored(request.getfixturevalue("outliner"), tmp_path, "made-up/tiny-outliner")
    client = TestClient(create_app(tiny.store, KEY))
    data_file(tmp_path, outlined_pictures(value=5), monkeypatch)
    assert "head does not have" in str(_looked(client, model_of(tiny), "segmentation")["why_not"])
    coloured = outlined_pictures()
    coloured["label"] = [
        {"bytes": each["bytes"], "path": "colour.png"} for each in coloured["image"]
    ]
    data_file(tmp_path, coloured, monkeypatch)
    assert "colour" in str(_looked(client, model_of(tiny), "segmentation")["why_not"])
    uneven = outlined_pictures()
    uneven["label"][:3] = outlined_pictures(side=16)["label"][:3]
    data_file(tmp_path, uneven, monkeypatch)
    looked = _looked(client, model_of(tiny), "segmentation")
    assert looked["why_not"] is None, looked
    assert looked["data"]["rows"] == 21
    assert "3 rows are left out" in looked["data"]["sample"][1]


def test_an_outliner_of_each_object_s_own_box_is_refused_in_a_sentence(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DETR's panoptic outliner learns from each object's own box and mask, not from a mask
    of classes: the example says so, with what its recipe would hand."""
    tiny = stored(request.getfixturevalue("detr_outliner"), tmp_path, "made-up/tiny-outliner")
    data_file(tmp_path, outlined_pictures(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    said = str(_looked(client, model_of(tiny), "segmentation").get("refused"))
    assert "each object's own box and mask" in said, said


@pytest.mark.parametrize(
    ("fixture", "columns", "said"),
    [
        # Its own forward computes no loss: the recipe's own, of the shape of each scene.
        ("depth_teller", deep_pictures, "not metres"),
        # Its own forward computes one from `labels`: that one.
        ("glpn", deep_lists, "its own loss"),
    ],
)
def test_a_depth_teller_says_how_it_is_scored_and_what_it_left_out(
    fixture: str,
    columns: Callable[[], dict[str, list[Any]]],
    said: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny = stored(request.getfixturevalue(fixture), tmp_path, f"made-up/tiny-{fixture}")
    given = columns()
    # A depth not as large as its picture, and one that holds no depth at all, are left out.
    small = deep_pictures(16)["depth_map"][0]
    given["depth_map"][0] = [[4.0] * 16 for _ in range(16)] if fixture == "glpn" else small
    given["depth_map"][1] = [[0.0] * 32 for _ in range(32)] if fixture == "glpn" else None
    data_file(tmp_path, given, monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = _looked(client, model_of(tiny), "depth")
    assert looked["why_not"] is None, looked
    assert said in looked["data"]["sample"][1], looked["data"]["sample"]
    assert looked["data"]["rows"] == 22
    assert "2 rows are left out" in looked["data"]["sample"][2]


def test_a_text_to_text_model_leaves_out_an_empty_row_and_says_so(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored(request.getfixturevalue("turner"), tmp_path, "made-up/tiny-turner")
    data_file(tmp_path, summed_texts(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = look(client, tiny, "text_to_text")
    assert looked["why_not"] is None, looked
    assert looked["data"]["rows"] == 23
    assert "1 rows with an empty text were left out" in looked["data"]["sample"][0]


def test_a_filler_asked_a_text_names_its_guesses_for_the_missing_word(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """A test's text says where the word is missing with `[MASK]`, read as the model's own
    mask token; one with none has its last word hidden."""
    tiny = stored(request.getfixturevalue("filler"), tmp_path, "made-up/tiny-filler")
    client = TestClient(create_app(tiny.store, KEY))
    shown = done(
        lines_of(
            client,
            "/show",
            {
                "model": model_of(tiny),
                "recipe": shipped("fill_mask"),
                "inputs": [
                    {"text": "The capital of France is [MASK]."},
                    {"text": "The capital of France is Paris."},
                ],
            },
        )
    )
    first, second = (each["before"] for each in shown["outputs"])
    assert first["input"] == "The capital of France is <mask>.", first
    assert second["input"] == "The capital of France is <mask>.", second
    assert first["output"].count("(") == 3, first


def test_a_filler_whose_tokenizer_has_no_mask_token_is_refused_in_a_sentence(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored(request.getfixturevalue("filler_unmasked"), tmp_path, "made-up/tiny-unmasked")
    data_file(tmp_path, plain_texts(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = look(client, tiny, "fill_mask")
    assert "no mask token" in str(looked["why_not"]), looked


def look_lines(client: TestClient, tiny: Any, name: str) -> list[dict[str, Any]]:
    """What the engine says as it looks at the data for a shipped example."""
    return lines_of(
        client,
        "/train/look",
        {"model": model_of(tiny), "data": DATA, "rank": 4, "recipe": shipped(name)},
    )


def look(client: TestClient, tiny: Any, name: str) -> dict[str, Any]:
    return done(look_lines(client, tiny, name))


def test_a_ctc_model_with_no_head_in_its_files_is_refused_in_a_sentence(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored(request.getfixturevalue("listener_headless"), tmp_path, "made-up/tiny-headless")
    data_file(tmp_path, spoken_texts(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    said = str(look_lines(client, tiny, "speech")[-1])
    assert "made afresh" in said, said


def test_a_ctc_model_writes_what_a_clip_says_in_its_own_letters(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a CTC model writes is its letters joined by its own tokenizer: the same letter
    said over several moments is one, and the moments of nothing are left out."""
    tiny = stored(request.getfixturevalue("listener"), tmp_path, "made-up/tiny-listener")
    data_file(tmp_path, spoken_texts(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    given = {**DATA, "column": "text", "image": "audio"}
    shown = done(
        lines_of(
            client,
            "/show",
            {
                "model": model_of(tiny),
                "recipe": shipped("speech"),
                "inputs": [{"row": 0, "data": given}],
            },
        )
    )
    said = shown["outputs"][0]["before"]
    assert said["input"].startswith("A clip whose words are:"), said
    assert "<pad>" not in said["output"], said


def test_a_model_of_sound_makes_a_caption_into_a_short_wav(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    tiny = stored(request.getfixturevalue("musician"), tmp_path, "made-up/tiny-musician")
    client = TestClient(create_app(tiny.store, KEY))
    shown = done(
        lines_of(
            client,
            "/show",
            {
                "model": model_of(tiny),
                "recipe": shipped("sound"),
                "inputs": [{"text": "a low hum"}],
            },
        )
    )
    said = shown["outputs"][0]["before"]
    assert said["audio"] == "audio/wav", said
    assert base64.b64decode(said["output"])[:4] == b"RIFF"


def test_a_model_of_sound_learns_on_its_decoder_alone(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LoRA sits on what writes the codes: its text encoder and its codec stay as they are."""
    tiny = stored(request.getfixturevalue("musician"), tmp_path, "made-up/tiny-musician")
    data_file(tmp_path, captioned_tones(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = look(client, tiny, "sound")
    assert looked["why_not"] is None, looked
    assert looked["tensors"]
    assert all(name.startswith("decoder.") for name in looked["tensors"]), looked["tensors"]


# Each group example, handed a model of another type of AI: refused in a sentence that names the
# example that trains it (the owner's word, 2026-12-01: one general example for each type).
ELSEWHERE: list[tuple[str, str, str]] = [
    ("picture_sorter", "text", "vision example"),
    ("listener", "text", "audio example"),
    ("forecaster", "text", "tabular example"),
    ("policy", "text", "robots example"),
    ("sorter", "vision", "text example"),
    ("hearer", "vision", "audio example"),
    ("sorter", "diffusion", "text example"),
    ("picture_sorter", "audio", "vision example"),
    ("turner", "audio", "text example"),
    ("sorter", "multimodal", "text example"),
    ("listener", "tabular", "audio example"),
    ("picture_sorter", "robots", "vision example"),
]


@pytest.mark.parametrize(("fixture", "example", "said"), ELSEWHERE)
def test_a_model_of_another_type_is_refused_by_a_group_example_naming_its_own(
    fixture: str,
    example: str,
    said: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny = stored(request.getfixturevalue(fixture), tmp_path, f"made-up/tiny-{fixture}")
    data_file(tmp_path, summed_texts(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    last = look_lines(client, tiny, example)[-1]
    assert said in str(last), last


def test_a_text_to_speech_model_with_no_codec_is_refused_by_the_audio_example(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that speaks with no `labels` of its own (VITS) is told so by the audio example."""
    tiny = stored(request.getfixturevalue("vits"), tmp_path, "made-up/tiny-vits")
    data_file(tmp_path, captioned_tones(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    assert "`labels`" in str(look(client, tiny, "audio").get("why_not")), "labels"


def test_an_answer_not_in_its_passage_is_left_out_and_said(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = stored(request.getfixturevalue("answerer"), tmp_path, "made-up/tiny-answerer")
    data_file(tmp_path, answered_questions(), monkeypatch)
    client = TestClient(create_app(tiny.store, KEY))
    looked = look(client, tiny, "text")
    assert looked["why_not"] is None, looked
    assert looked["data"]["rows"] == 23
    assert "1 rows whose answer is not in their passage" in looked["data"]["sample"][0]
