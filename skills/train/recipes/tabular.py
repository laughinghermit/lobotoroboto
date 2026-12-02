"""The general example for forecasters of numbers over time (Hugging Face's Tabular).

A recipe for a forecaster of time series (PatchTST, PatchTSMixer, TimesFM and their like):
from the numbers seen so far, the numbers that come next.

It opens the model with transformers' own class for it: the one for prediction of time
series where the library maps it, else the class its configuration names. Each series of
the data (a column whose rows are lists of numbers, or of lists of numbers, one for each
channel) is cut into windows: as many numbers as the model reads (`context_length`), then
as many as it foretells (`prediction_length`, or `horizon_length`). The loss is the model's
own, given the numbers that came next (`future_values`); every linear layer is trained. A
window that holds a missing number (empty, or not a number) is left out, and the look says
how many were; where every one holds one, it says so instead of training.

Forecasters differ in what they are handed. This one hands what they read from a series
alone: the numbers seen, those to come, and which were observed. A forecaster that also
needs the calendar of each step (the Informer family's time features) is said not to train
here, in a sentence, and its own recipe would hand those too. Copy it and change what your
model needs.
"""

from __future__ import annotations

import inspect
import json
import types
from typing import Any

import numpy
import torch
import transformers
from transformers import AutoConfig, AutoModelForTimeSeriesPrediction
from transformers.models.auto import modeling_auto

from lobotoroboto_engine.recipe import Data, Model

# At most this many windows from one series, spread over it.
MOST_WINDOWS = 64
# How many windows the held-back score is measured on at once, and how many foretold
# numbers are shown.
MEASURED_AT_ONCE = 8
SHOWN = 8
# What a forecaster may be handed from a series alone.
HANDED = {"past_values", "future_values", "past_observed_mask", "observed_mask", "freq"}

Window = tuple[list[Any], list[Any]]


# ---------------------------------------------------------------------------------------
# Which type of AI a model is, as Hugging Face groups its tasks (text, vision, audio,
# multimodal, tabular, robots), read from the library's own lists of its classes: the class a
# model's configuration names, or else its type. Nothing is read from a model's name.

_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "tabular",
        (
            "MODEL_FOR_TIME_SERIES_PREDICTION_MAPPING_NAMES",
            "MODEL_FOR_TIME_SERIES_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_TIME_SERIES_REGRESSION_MAPPING_NAMES",
        ),
    ),
    (
        "audio",
        (
            "MODEL_FOR_AUDIO_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_CTC_MAPPING_NAMES",
            "MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES",
            "MODEL_FOR_TEXT_TO_SPECTROGRAM_MAPPING_NAMES",
            "MODEL_FOR_TEXT_TO_WAVEFORM_MAPPING_NAMES",
            "MODEL_FOR_AUDIO_FRAME_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_AUDIO_XVECTOR_MAPPING_NAMES",
        ),
    ),
    (
        "vision",
        (
            "MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_OBJECT_DETECTION_MAPPING_NAMES",
            "MODEL_FOR_SEMANTIC_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_UNIVERSAL_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_INSTANCE_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_IMAGE_SEGMENTATION_MAPPING_NAMES",
            "MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES",
            "MODEL_FOR_ZERO_SHOT_IMAGE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_VIDEO_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_KEYPOINT_DETECTION_MAPPING_NAMES",
            "MODEL_FOR_MASK_GENERATION_MAPPING_NAMES",
            "MODEL_FOR_ZERO_SHOT_OBJECT_DETECTION_MAPPING_NAMES",
        ),
    ),
    (
        "multimodal",
        (
            "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES",
            "MODEL_FOR_VISUAL_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_DOCUMENT_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES",
        ),
    ),
    (
        "text",
        (
            "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES",
            "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES",
            "MODEL_FOR_MASKED_LM_MAPPING_NAMES",
            "MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_TOKEN_CLASSIFICATION_MAPPING_NAMES",
            "MODEL_FOR_QUESTION_ANSWERING_MAPPING_NAMES",
            "MODEL_FOR_TABLE_QUESTION_ANSWERING_MAPPING_NAMES",
        ),
    ),
)
# What each group's example is said as, where a model of it is handed to another.
_SAID = {
    "text": "a model of text: the text example (text.py) trains it",
    "vision": "a model that reads pictures: the vision example (vision.py) trains it",
    "diffusion": (
        "a diffusers pipeline that makes pictures or video: the diffusion example "
        "(diffusion.py) trains it"
    ),
    "audio": "a model of sound: the audio example (audio.py) trains it",
    "multimodal": (
        "a model that reads pictures and answers in text: the multimodal example "
        "(multimodal.py) trains it"
    ),
    "tabular": "a forecaster of numbers over time: the tabular example (tabular.py) trains it",
    "robots": (
        "a network of its own, as a robot's policy is: the robots example (robots.py) trains it"
    ),
}


def _listed(name: str) -> dict[str, Any]:
    return dict(getattr(modeling_auto, name, {}) or {})


def _classes(config: Any) -> list[str]:
    return [str(each) for each in getattr(config, "architectures", None) or []]


def _in(classes: list[str], *lists: str) -> bool:
    """Whether a class the model names is in one of the library's lists."""
    named = {str(each) for name in lists for each in _listed(name).values()}
    return any(each in named for each in classes)


def _group_of(model: Model) -> tuple[str | None, Any]:
    """The type of AI a model is, and its configuration (none for a pipeline)."""
    if (model.folder / "model_index.json").is_file():
        return "diffusion", None
    try:
        config: Any = AutoConfig.from_pretrained(
            model.folder, local_files_only=True, trust_remote_code=False
        )
    except (OSError, ValueError):
        # A configuration only a model's own code reads, or none the library knows: read as
        # it is written.
        path = model.folder / "config.json"
        if not path.is_file():
            return "robots", None
        config = types.SimpleNamespace(**json.loads(path.read_text(encoding="utf-8")))
    classes = _classes(config)
    for group, lists in _GROUPS:
        if _in(classes, *lists):
            return group, config
    if hasattr(config, "context_length") and (
        hasattr(config, "prediction_length") or hasattr(config, "horizon_length")
    ):
        return "tabular", config
    kind = getattr(config, "model_type", None)
    for group, lists in _GROUPS:
        if any(kind in _listed(name) for name in lists):
            return group, config
    return ("text" if classes else "robots"), config


def _not_ours(group: str | None, ours: str) -> ValueError:
    said = _SAID.get(group or "", "of no type this example knows")
    return ValueError(f"This model is {said}, not the {ours} example.")


def open(model: Model) -> Any:
    group, _config = _group_of(model)
    if group not in ("tabular",):
        raise _not_ours(group, "tabular")
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    try:
        opener: Any = AutoModelForTimeSeriesPrediction
        found: Any = opener.from_pretrained(
            model.folder,
            use_safetensors=True,
            local_files_only=True,
            device_map=model.device_map,
        )
    except ValueError:
        # Not one the library maps for prediction: the class its configuration names.
        named = [str(each) for each in getattr(config, "architectures", None) or []]
        own: Any = next(
            (getattr(transformers, name) for name in named if hasattr(transformers, name)), None
        )
        if own is None:
            raise ValueError(
                f"This model names {', '.join(named) or 'no class'} in its configuration, and "
                "transformers has none of them: open it with its own library in `open`."
            ) from None
        found = own.from_pretrained(
            model.folder, use_safetensors=True, local_files_only=True, device_map=model.device_map
        )
    if model.device_map is None:
        found.to(model.device)
    seen = int(getattr(config, "context_length", 0) or 0)
    ahead = int(
        getattr(config, "prediction_length", 0) or getattr(config, "horizon_length", 0) or 0
    )
    takes = inspect.signature(found.forward).parameters
    needed = [
        name
        for name, each in takes.items()
        if each.default is inspect.Parameter.empty
        and each.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        and name not in HANDED
    ]
    return types.SimpleNamespace(
        model=found,
        seen=seen,
        ahead=ahead,
        takes=set(takes),
        needed=needed,
        channels=getattr(config, "num_input_channels", None),
    )


def trainable(opened: Any) -> Any:
    return opened.model


def _has(given: Data, name: str) -> bool:
    try:
        given.column_values(name)
    except Exception:
        return False
    return True


def _numbers(series: object) -> list[Any]:
    # One series of the data, as a list: of numbers, or of one number for each channel.
    return list(series) if isinstance(series, list | tuple) else []


def _column(given: Data) -> str:
    names = ("target", "values", "series", "value")
    return given.column or next((name for name in names if _has(given, name)), names[0])


def _why_not(opened: Any) -> str | None:
    if opened.needed:
        return (
            f"This forecaster needs {', '.join(opened.needed)} beside the numbers of a series, "
            "and this recipe hands only what a series holds: write its recipe to hand those too."
        )
    if opened.seen <= 0 or opened.ahead <= 0:
        return (
            "This model's configuration does not say how many numbers it reads "
            "(`context_length`) and how many it foretells (`prediction_length`)."
        )
    return None


def describe(opened: Any, given: Data) -> dict[str, object]:
    column = _column(given)
    given.column_values(column)  # a column the file does not have is said first
    why = _why_not(opened)
    if why is not None:
        return {"column": column, "why_not": why}
    found, left_out = _windows(opened, given)
    whole = opened.seen + opened.ahead
    if left_out and not found:
        return {
            "column": column,
            "why_not": (
                f"Every stretch of {whole} numbers in a row in the column {column} holds a "
                "missing number (empty, or not a number), so there is nothing to learn from: "
                "choose series without gaps, or a data set where they were filled."
            ),
        }
    told = (
        [
            f"{left_out} stretches of {whole} numbers in a row are left out: each holds a "
            "missing number (empty, or not a number)."
        ]
        if left_out
        else []
    )
    return {
        "column": column,
        "rows": len(found),
        "sample": told + [_said(window[0][-SHOWN:]) for window in found[:3]],
    }


def _gaps(numbers: list[Any]) -> Any:
    """How many missing numbers (empty, or not a number) come before each step of a series,
    and one more count at its end: a window holds none where the two counts at its ends
    are the same."""
    held = numpy.array(
        [[None] if each is None else each for each in numbers]
        if any(isinstance(each, list | tuple) for each in numbers)
        else numbers,
        dtype=numpy.float64,
    )
    missing = ~numpy.isfinite(held.reshape(len(numbers), -1)).all(axis=1)
    return numpy.concatenate(([0], numpy.cumsum(missing)))


def _windows(opened: Any, given: Data) -> tuple[list[Window], int]:
    """Each series cut into windows that overlap by half a forecast, at most 64 from one,
    and how many were left out because they hold a missing number."""
    whole = opened.seen + opened.ahead
    step = max(opened.ahead // 2, 1)
    found: list[Window] = []
    left_out = 0
    for series in given.column_values(_column(given)):
        numbers = _numbers(series)
        starts = list(range(0, len(numbers) - whole + 1, step))
        if not starts:
            continue
        gaps = _gaps(numbers)
        whole_ones = [at for at in starts if gaps[at + whole] == gaps[at]]
        left_out += len(starts) - len(whole_ones)
        if len(whole_ones) > MOST_WINDOWS:
            whole_ones = whole_ones[:: len(whole_ones) // MOST_WINDOWS + 1]
        found += [
            (numbers[at : at + opened.seen], numbers[at + opened.seen : at + whole])
            for at in whole_ones
        ]
    return found, left_out


def rows(opened: Any, given: Data) -> list[Window]:
    # Windows that hold a missing number are left out: a forecaster learns nothing from one,
    # and its loss would not be a number. `describe` says how many.
    return _windows(opened, given)[0]


def _laid(opened: Any, numbers: list[list[Any]]) -> torch.Tensor:
    # Series as the model reads them: with a channel axis where its configuration counts
    # channels, else one number a step.
    first = next(opened.model.parameters())
    held = torch.tensor(numbers, dtype=torch.float32)
    if opened.channels is not None and held.dim() == 2:
        held = held.unsqueeze(-1)
    return held.to(first.device, first.dtype)


def _handed(opened: Any, seen: torch.Tensor) -> dict[str, Any]:
    handed: dict[str, Any] = {"past_values": seen}
    for mask in ("past_observed_mask", "observed_mask"):
        if mask in opened.takes:
            handed[mask] = torch.ones_like(seen)
    if "freq" in opened.takes:
        # The class of the series' frequency, where a model takes one: its first.
        handed["freq"] = [0] * seen.shape[0]
    return handed


def loss(opened: Any, batch: list[Window], seed: int) -> torch.Tensor:
    seen = _laid(opened, [past for past, _ in batch])
    ahead = _laid(opened, [future for _, future in batch])
    said = opened.model(**_handed(opened, seen), future_values=ahead)
    found = getattr(said, "loss", None)
    if found is None:
        raise ValueError("This forecaster gives no loss for the numbers that came next.")
    return found


def measure(opened: Any, held_back: list[Window]) -> float:
    total = 0.0
    for start in range(0, len(held_back), MEASURED_AT_ONCE):
        piece = held_back[start : start + MEASURED_AT_ONCE]
        total += float(loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def _forecast(opened: Any, seen: torch.Tensor) -> torch.Tensor:
    """The numbers the model foretells: its point forecast, or the mean of its samples."""
    said = opened.model(**_handed(opened, seen))
    for name in ("mean_predictions", "prediction_outputs"):
        found = getattr(said, name, None)
        if isinstance(found, torch.Tensor):
            return found.float()
    generate = getattr(opened.model, "generate", None)
    if callable(generate):
        torch.manual_seed(0)
        sampled: Any = generate(**_handed(opened, seen))
        return sampled.sequences.float().mean(1)
    raise ValueError("This forecaster gives no forecast this recipe can read: write its `show`.")


def _said(numbers: list[Any]) -> str:
    def one(value: Any) -> str:
        if isinstance(value, list):
            return "/".join(f"{float(each):.2f}" for each in value)
        return f"{float(value):.2f}"

    return ", ".join(one(each) for each in numbers)


def _seen(opened: Any, given: object) -> list[Any]:
    # A row of the data is a window; a test's text is the numbers seen, the last ones kept.
    if isinstance(given, str):
        numbers = [float(n) for n in given.replace(",", " ").split()]
        if len(numbers) < opened.seen:
            numbers = [numbers[0] if numbers else 0.0] * (opened.seen - len(numbers)) + numbers
        return numbers[-opened.seen :]
    window: Window = given  # type: ignore[assignment]
    return window[0]


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each input: the next numbers the model foretells, at most eight of them.
    seen = [_seen(opened, each) for each in inputs]
    if not seen:
        return []
    foretold = _forecast(opened, _laid(opened, seen))
    if foretold.dim() == 3 and foretold.shape[-1] == 1:
        foretold = foretold.squeeze(-1)
    return [
        {
            "input": "seen " + _said(numbers[-SHOWN:]),
            "output": "next " + _said(row[:SHOWN].tolist()),
        }
        for numbers, row in zip(seen, foretold, strict=True)
    ]
