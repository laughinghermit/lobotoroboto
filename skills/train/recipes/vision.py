"""The general example for models that read pictures (Hugging Face's Computer Vision, its side
that understands what is in a picture): any such model LoRA can fine-tune, by the kind the
library's own lists name it.

Kinds, each its own part below, chosen by the class the model's configuration names:

- `classifier`: one label on a picture.
- `object_detection`: the objects in a picture, each a class and a box.
- `segmentation`: what is in a picture, each pixel's class or each thing's mask.
- `depth`: how near each point of a picture is.
- `matching`: pictures matched to words (two encoders under a class that writes no text).

Each opens its model by transformers' own Auto class for its kind, with its head and classes
as its files hold them; a model learns only the classes its head already has. A model of
another type, or of a task of pictures no part trains, is refused in a sentence. Copy it, keep
the part of your model's kind, and change what your model needs.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import types
from typing import Any

import numpy
import torch
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    AutoModelForImageClassification,
    AutoModelForObjectDetection,
    AutoModelForSemanticSegmentation,
    AutoModelForUniversalSegmentation,
    AutoModelForZeroShotImageClassification,
    AutoTokenizer,
)
from transformers.models.auto import modeling_auto
from transformers.models.auto.modeling_auto import MODEL_FOR_UNIVERSAL_SEGMENTATION_MAPPING_NAMES

from lobotoroboto_engine.recipe import Data, Model

# The seed of the held-back rows where a kind has no measure of its own, as the engine's.
HELD_SEED = 1_000_000
# The kind of a model handed as its part opened it, not wrapped by this example's `open`.
UNWRAPPED: str | None = None
# How many rows a step trains on, for every kind here.
BATCH = 4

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


def _kind_of(model: Model) -> str:
    group, config = _group_of(model)
    if group != "vision":
        raise _not_ours(group, "vision")
    classes = _classes(config)
    left_out = (
        ("MODEL_FOR_ZERO_SHOT_OBJECT_DETECTION_MAPPING_NAMES", "finds objects named by words"),
        ("MODEL_FOR_VIDEO_CLASSIFICATION_MAPPING_NAMES", "classifies clips"),
        ("MODEL_FOR_KEYPOINT_DETECTION_MAPPING_NAMES", "finds the points of a picture"),
        ("MODEL_FOR_MASK_GENERATION_MAPPING_NAMES", "makes masks where it is pointed"),
    )
    for listed, does in left_out:
        if _in(classes, listed):
            raise ValueError(
                f"This model names {', '.join(classes)}: it {does}, which no part of the vision "
                "example trains yet. Write its recipe: `rows` reads its targets, `loss` scores "
                "them by the model's own loss where its forward has one."
            )
    if _in(classes, "MODEL_FOR_OBJECT_DETECTION_MAPPING_NAMES") or any(
        name.endswith("ForObjectDetection") for name in classes
    ):
        return "object_detection"
    segments = (
        "MODEL_FOR_SEMANTIC_SEGMENTATION_MAPPING_NAMES",
        "MODEL_FOR_UNIVERSAL_SEGMENTATION_MAPPING_NAMES",
        "MODEL_FOR_INSTANCE_SEGMENTATION_MAPPING_NAMES",
    )
    if _in(classes, *segments) or any(
        name.endswith(
            ("ForSemanticSegmentation", "ForUniversalSegmentation", "ForInstanceSegmentation")
        )
        for name in classes
    ):
        return "segmentation"
    if _in(classes, "MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES") or any(
        name.endswith("ForDepthEstimation") for name in classes
    ):
        return "depth"
    if _in(classes, "MODEL_FOR_ZERO_SHOT_IMAGE_CLASSIFICATION_MAPPING_NAMES"):
        return "matching"
    if _in(classes, "MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES") or any(
        name.endswith("ForImageClassification") for name in classes
    ):
        return "classifier"
    raise ValueError(
        f"This model names {', '.join(classes) or 'no class'} in its configuration, and no class "
        "that classifies a picture, finds objects in it, outlines it, tells its depth or matches "
        "it to words: the vision example trains a model whose files hold its head."
    )


def _opened(model: Model) -> tuple[str, Any]:
    kind = _kind_of(model)
    return kind, KINDS[kind]["open"](model)


# ---------------------------------------------------------------------------------------
# The one dispatch: the kind is read from the model as it is opened, and every hook goes to
# that kind's own part below.


def open(model: Model) -> Any:
    kind, inner = _opened(model)
    return types.SimpleNamespace(kind=kind, inner=inner)


def _split(opened: Any) -> tuple[dict[str, Any], Any]:
    """The hooks of the kind a model was opened as, and what its part opened."""
    if isinstance(opened, types.SimpleNamespace) and hasattr(opened, "inner"):
        kind = getattr(opened, "kind", None)
        if kind in KINDS:
            return KINDS[kind], opened.inner
    if UNWRAPPED is None:
        raise ValueError("This was not opened by this example's `open`.")
    # A model a kind's own part opened, handed as it is (the engine's own view of one).
    return KINDS[UNWRAPPED], opened


def trainable(opened: Any) -> Any:
    hooks, inner = _split(opened)
    return hooks["trainable"](inner)


def targets(opened: Any) -> Any:
    hooks, inner = _split(opened)
    own = hooks.get("targets")
    return own(inner) if own else "all-linear"


def describe(opened: Any, given: Data) -> dict[str, object]:
    hooks, inner = _split(opened)
    own = hooks.get("describe")
    return own(inner, given) if own else {}


def rows(opened: Any, given: Data) -> list[Any]:
    hooks, inner = _split(opened)
    own = hooks.get("rows")
    if own:
        return own(inner, given)
    return [each for each in given.column_values() if each is not None]


def loss(opened: Any, batch: Any, seed: int) -> torch.Tensor:
    hooks, inner = _split(opened)
    return hooks["loss"](inner, batch, seed)


def measure(opened: Any, held_back: list[Any]) -> float:
    hooks, inner = _split(opened)
    own = hooks.get("measure")
    if own:
        return own(inner, held_back)
    # The engine's own measure, where a kind has none: the mean loss, row by row.
    total = 0.0
    for index, row in enumerate(held_back):
        total += float(hooks["loss"](inner, [row], HELD_SEED + index))
    return total / len(held_back)


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    hooks, inner = _split(opened)
    return hooks["show"](inner, inputs)


def batch(train: list[Any], step: int) -> list[Any]:
    # The same number of rows every step, going round the rows.
    return [train[(step * BATCH + offset) % len(train)] for offset in range(BATCH)]


# ---------------------------------------------------------------------------------------
# What several kinds read the same way.


def _has(given: Data, name: str) -> bool:
    try:
        given.column_values(name)
    except Exception:
        return False
    return True


def _picture(given: Data, value: Any) -> Any:
    from PIL import Image  # noqa: PLC0415

    held: Any = value
    if isinstance(value, dict):
        held = value.get("bytes") or (
            given.fetched(str(value["path"])) if value.get("path") else None
        )
    if not held:
        return None
    return Image.open(io.BytesIO(held)).convert("RGB")


def _jpeg(picture: Any) -> str:
    written = io.BytesIO()
    picture.save(written, format="JPEG", quality=80)
    return base64.b64encode(written.getvalue()).decode("ascii")


def _opened_picture(given: Data, value: Any) -> Any:
    from PIL import Image  # noqa: PLC0415

    held: Any = value
    if isinstance(value, dict):
        held = value.get("bytes") or (
            given.fetched(str(value["path"])) if value.get("path") else None
        )
    if not held:
        return None
    return Image.open(io.BytesIO(held))


# ---------------------------------------------------------------------------------------
# The kind `classifier`.
#
# A classifier of pictures: one label on a picture, its head and labels as its files have
# them (`AutoModelForImageClassification`), by the model's own loss. `column` the
# pictures, `inputs` the labels (a number or a name).


CLASSIFIER_PICTURES = ("image", "img", "picture")
CLASSIFIER_LABELS = ("label", "labels")
CLASSIFIER_MEASURED_AT_ONCE = 8


def classifier_open(model: Model) -> Any:
    found, info = AutoModelForImageClassification.from_pretrained(
        model.folder,
        use_safetensors=True,
        local_files_only=True,
        device_map=model.device_map,
        output_loading_info=True,
    )
    missing = [str(each) for each in info.get("missing_keys", [])]
    if missing:
        raise ValueError(
            f"This model's files do not hold {missing[0]}: its head would be made afresh of "
            "random numbers that could not be kept. Start from a model trained as a classifier."
        )
    if model.device_map is None:
        found.to(model.device)
    reader: Any = AutoImageProcessor.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(model=found, reader=reader)


def classifier_trainable(opened: Any) -> Any:
    return opened.model


def _classifier_columns(given: Data) -> tuple[str, str]:
    pictures = given.column or next(
        (n for n in CLASSIFIER_PICTURES if _has(given, n)), CLASSIFIER_PICTURES[0]
    )
    labels = given.image or next(
        (n for n in CLASSIFIER_LABELS if _has(given, n)), CLASSIFIER_LABELS[0]
    )
    return pictures, labels


def _classifier_label(opened: Any, value: Any) -> int:
    config = opened.model.config
    if isinstance(value, str):
        named = {str(name).lower(): int(at) for name, at in config.label2id.items()}
        if value.lower() not in named:
            raise ValueError(
                f"The label {value!r} is not one of this model's: {', '.join(sorted(named))}."
            )
        return named[value.lower()]
    number = int(value)
    if not 0 <= number < config.num_labels:
        raise ValueError(
            f"The label {number} is not one of this model's {config.num_labels} labels "
            "(counted from 0)."
        )
    return number


def _classifier_picture(value: Any) -> Any:
    from PIL import Image  # noqa: PLC0415

    held: Any = value.get("bytes") if isinstance(value, dict) else value
    return Image.open(io.BytesIO(held)).convert("RGB")


def classifier_describe(opened: Any, given: Data) -> dict[str, object]:
    pictures, labels = _classifier_columns(given)
    found = given.column_values(pictures)
    try:
        for each in given.column_values(labels):
            if each is not None:
                _classifier_label(opened, each)
    except (ValueError, TypeError) as wrong:
        return {"column": pictures, "image": labels, "why_not": str(wrong)}
    return {
        "column": pictures,
        "image": labels,
        "rows": len(found),
        "sample": ["a picture of the data"] * min(3, len(found)),
    }


def classifier_rows(opened: Any, given: Data) -> list[tuple[Any, int]]:
    pictures, labels = _classifier_columns(given)
    return [
        (_classifier_picture(value), _classifier_label(opened, label))
        for value, label in zip(
            given.column_values(pictures), given.column_values(labels), strict=True
        )
        if value is not None and label is not None
    ]


def _classifier_pixels(opened: Any, values: list[Any]) -> dict[str, torch.Tensor]:
    first = next(opened.model.parameters())
    pixels = opened.reader(images=values, return_tensors="pt").pixel_values
    return {"pixel_values": pixels.to(first.device, first.dtype)}


def classifier_loss(opened: Any, batch: list[tuple[Any, int]], seed: int) -> torch.Tensor:
    first = next(opened.model.parameters())
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    return opened.model(
        **_classifier_pixels(opened, [value for value, _ in batch]), labels=labels.to(first.device)
    ).loss


def classifier_measure(opened: Any, held_back: list[tuple[Any, int]]) -> float:
    total = 0.0
    for start in range(0, len(held_back), CLASSIFIER_MEASURED_AT_ONCE):
        piece = held_back[start : start + CLASSIFIER_MEASURED_AT_ONCE]
        total += float(classifier_loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def classifier_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each picture of the data: its label and how sure the model is.
    found: list[dict[str, object]] = []
    for each in inputs:
        if isinstance(each, str):
            raise ValueError(
                "A picture classifier's test input is a picture of the data: name it by `row`."
            )
        row: tuple[Any, int] = each  # type: ignore[assignment]
        sure = torch.softmax(
            opened.model(**_classifier_pixels(opened, [row[0]])).logits.float()[0], -1
        )
        at = int(sure.argmax())
        name = str(opened.model.config.id2label.get(at, at))
        found.append(
            {"input": "a picture of the data", "output": f"{name} ({float(sure[at]):.2f})"}
        )
    return found


# ---------------------------------------------------------------------------------------
# The kind `object_detection`.
#
# A recipe for a model that finds objects in pictures (DETR, RT-DETR, YOLOS, D-FINE and
# their kin): pictures with boxes around what is in them, each box named. Which model it
# opens is read from the model itself: a class its configuration names that ends in
# `ForObjectDetection`, opened with transformers' own Auto class for it, its head and its
# classes as its files have them. The labels are built by the model's own image processor
# from the boxes (its `annotations`, in COCO's layout), and the loss is the model's own:
# it matches what the model found to what the data holds and scores the classes and the
# boxes. LoRA trains the model's linear layers (its attention, and its heads of classes
# and boxes); a convolution (a backbone of convolutions, as DETR's ResNet is) stays as it
# is, and the look says how many. The data: a column of pictures, and a column of objects
# in the Hub's common layout: for each picture, its boxes (`bbox`) and their classes
# (`category`), as a list of each or a list of objects. A box is COCO's `[x, y, width,
# height]` in pixels, from the picture's top left. Boxes given as fractions of the
# picture, or that reach past it (corners, `[x_min, y_min, x_max, y_max]`, read as
# COCO's), are another layout: the look says so instead of training. A class is a number
# of the model's head or its name. A model learns here only the classes its head already
# has: a data set with other classes is refused in a sentence, since LoRA cannot grow a
# head. Copy it and change what your model needs.


OBJECT_DETECTION_PICTURES = ("image", "img", "picture")
OBJECT_DETECTION_OBJECTS = ("objects", "annotations", "annotation")
OBJECT_DETECTION_BOXES = ("bbox", "bboxes", "boxes", "box")
OBJECT_DETECTION_CLASSES = ("category", "categories", "category_id", "label", "labels")
# How many pictures a step reads, and the held-back score at once.
OBJECT_DETECTION_BATCH = 4
# What `show` draws: the boxes it finds at least this sure, at most so many, on a picture no
# wider than so many pixels.
OBJECT_DETECTION_SURE = 0.5
OBJECT_DETECTION_MOST_SHOWN = 10
OBJECT_DETECTION_SHOWN_SIDE = 512
# How far a box may reach past its picture, in pixels, before its layout is not COCO's.
OBJECT_DETECTION_SLACK = 2.0


def object_detection_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    classes = [str(each) for each in getattr(config, "architectures", None) or []]
    if not any(name.endswith("ForObjectDetection") for name in classes):
        raise ValueError(
            f"This model names {', '.join(classes) or 'no class'} in its configuration, and no "
            "class that finds objects in pictures: this example trains a model whose files hold "
            "its head of classes and boxes."
        )
    found, info = AutoModelForObjectDetection.from_pretrained(
        model.folder,
        use_safetensors=True,
        local_files_only=True,
        device_map=model.device_map,
        output_loading_info=True,
    )
    missing = [str(each) for each in info.get("missing_keys", [])]
    if missing:
        raise ValueError(
            f"This model's files do not hold {missing[0]}: it would be made afresh of random "
            "numbers that could not be kept. Start from a model trained to find objects."
        )
    if model.device_map is None:
        found.to(model.device)
    reader: Any = AutoImageProcessor.from_pretrained(model.folder, local_files_only=True)
    if "annotations" not in inspect.signature(reader.preprocess).parameters:
        raise ValueError(
            "This model's image processor takes no boxes (`annotations`), so it cannot build "
            "what the model learns from: write its recipe to build its labels."
        )
    takes = set(inspect.signature(found.forward).parameters)
    if "labels" not in takes:
        raise ValueError(
            "This model's own forward takes no `labels`, so it gives no loss of what it found: "
            "write its recipe with a loss of its own."
        )
    return types.SimpleNamespace(model=found, reader=reader, takes=takes)


def object_detection_trainable(opened: Any) -> Any:
    return opened.model


def _object_detection_columns(given: Data) -> tuple[str, str]:
    pictures = given.column or next(
        (n for n in OBJECT_DETECTION_PICTURES if _has(given, n)), OBJECT_DETECTION_PICTURES[0]
    )
    objects = given.image or next(
        (n for n in OBJECT_DETECTION_OBJECTS if _has(given, n)), OBJECT_DETECTION_OBJECTS[0]
    )
    return pictures, objects


def _object_detection_class(opened: Any, value: Any) -> int:
    config = opened.model.config
    if isinstance(value, str):
        named = {str(name).lower(): int(at) for name, at in config.label2id.items()}
        if value.lower() not in named:
            raise ValueError(
                f"The data names the class {value!r}, which this model's head does not have. "
                "This example teaches a model only the classes its head already has: "
                f"{', '.join(sorted(named))}."
            )
        return named[value.lower()]
    number = int(value)
    if not 0 <= number < config.num_labels:
        raise ValueError(
            f"The data names the class {number}, which this model's head does not have: it has "
            f"{config.num_labels} classes, counted from 0. This example teaches a model only the "
            "classes its head already has."
        )
    return number


def _object_detection_pick(value: dict[str, Any], names: tuple[str, ...]) -> Any:
    return next((value[name] for name in names if name in value), None)


def _object_detection_objects(value: Any) -> list[tuple[list[float], Any]] | None:
    """A picture's boxes and their classes: from a mapping of lists (as the Hub keeps a
    sequence of objects), or a list of mappings. Nothing where the value holds neither."""
    if isinstance(value, dict):
        boxes, named = (
            _object_detection_pick(value, OBJECT_DETECTION_BOXES),
            _object_detection_pick(value, OBJECT_DETECTION_CLASSES),
        )
        if not isinstance(boxes, list) or not isinstance(named, list) or len(boxes) != len(named):
            return None
        return [([float(n) for n in box], one) for box, one in zip(boxes, named, strict=True)]
    if isinstance(value, list):
        found: list[tuple[list[float], Any]] = []
        for each in value:
            if not isinstance(each, dict):
                return None
            box, one = (
                _object_detection_pick(each, OBJECT_DETECTION_BOXES),
                _object_detection_pick(each, OBJECT_DETECTION_CLASSES),
            )
            if not isinstance(box, list) or one is None:
                return None
            found.append(([float(n) for n in box], one))
        return found
    return None


def _object_detection_fits(box: list[float], width: int, height: int) -> bool:
    if len(box) != 4:
        return False
    x, y, w, h = box
    return (
        w > 0
        and h > 0
        and x >= -OBJECT_DETECTION_SLACK
        and y >= -OBJECT_DETECTION_SLACK
        and x + w <= width + OBJECT_DETECTION_SLACK
        and y + h <= height + OBJECT_DETECTION_SLACK
    )


def _object_detection_read(opened: Any, given: Data) -> tuple[list[Any], dict[str, int]]:
    """The rows (a picture and its boxes, each with its class's number), and how many were
    left out and why."""
    pictures, objects = _object_detection_columns(given)
    found: list[Any] = []
    left = {"unreadable": 0, "outside": 0}
    fractions = True
    for value, said in zip(
        given.column_values(pictures), given.column_values(objects), strict=True
    ):
        boxes = _object_detection_objects(said)
        picture = _picture(given, value) if value is not None and boxes is not None else None
        if picture is None or boxes is None:
            left["unreadable"] += 1
            continue
        if any(n > 1.0 for box, _ in boxes for n in box):
            fractions = False
        width, height = picture.size
        if not all(_object_detection_fits(box, width, height) for box, _ in boxes):
            left["outside"] += 1
            continue
        found.append((picture, [(box, _object_detection_class(opened, one)) for box, one in boxes]))
    if found and fractions and any(boxes for _, boxes in found):
        raise ValueError(
            "Every box of the data is given as fractions of its picture (no number above 1). "
            "This example reads COCO's boxes, [x, y, width, height] in pixels: copy it and "
            "change the boxes to pixels."
        )
    return found, left


def _object_detection_layout_refused(objects: str) -> str:
    return (
        f"Most boxes in the column {objects} reach past their picture, or are not four numbers, "
        "when read as COCO's [x, y, width, height] in pixels: they are in another layout "
        "(corners, [x_min, y_min, x_max, y_max], perhaps). This example reads COCO's: copy it "
        "and change how it reads the boxes."
    )


def _object_detection_kept(opened: Any) -> str:
    convolutions = sum(
        1
        for module in opened.model.modules()
        if isinstance(module, torch.nn.Conv2d | torch.nn.Conv1d | torch.nn.Conv3d)
    )
    return (
        "LoRA trains its linear layers (attention, and its heads of classes and boxes); its "
        f"{convolutions} convolutions stay as they are."
        if convolutions
        else "LoRA trains its linear layers (attention, and its heads of classes and boxes)."
    )


def object_detection_describe(opened: Any, given: Data) -> dict[str, object]:
    pictures, objects = _object_detection_columns(given)
    given.column_values(pictures)  # a column the file does not have is said first
    given.column_values(objects)
    try:
        found, left = _object_detection_read(opened, given)
    except ValueError as wrong:
        return {"column": pictures, "image": objects, "why_not": str(wrong)}
    if left["outside"] > len(found):
        return {
            "column": pictures,
            "image": objects,
            "why_not": _object_detection_layout_refused(objects),
        }
    told = [_object_detection_kept(opened)]
    if left["unreadable"]:
        told.append(
            f"{left['unreadable']} rows are left out: a picture or its boxes are unreadable."
        )
    if left["outside"]:
        told.append(f"{left['outside']} rows are left out: a box reaches past its picture.")
    names = opened.model.config.id2label
    return {
        "column": pictures,
        "image": objects,
        "rows": len(found),
        "sample": told
        + [
            f"a picture of {len(boxes)} objects: "
            + ", ".join(str(names.get(at, at)) for _, at in boxes[:6])
            for _, boxes in found[:3]
        ],
    }


def object_detection_rows(opened: Any, given: Data) -> list[Any]:
    found, left = _object_detection_read(opened, given)
    if left["outside"] > len(found):
        raise ValueError(_object_detection_layout_refused(_object_detection_columns(given)[1]))
    return found


def _object_detection_encoded(
    opened: Any, pictures: list[Any], boxes: list[Any] | None
) -> dict[str, Any]:
    first = next(opened.model.parameters())
    annotations = (
        None
        if boxes is None
        else [
            {
                "image_id": at,
                "annotations": [
                    {"bbox": box, "category_id": one, "area": box[2] * box[3], "iscrowd": 0}
                    for box, one in each
                ],
            }
            for at, each in enumerate(boxes)
        ]
    )
    encoded = opened.reader(images=pictures, annotations=annotations, return_tensors="pt")
    handed: dict[str, Any] = {}
    for key, value in encoded.items():
        if key == "labels":
            handed[key] = [
                {name: part.to(first.device) for name, part in each.items()} for each in value
            ]
        elif key in opened.takes and isinstance(value, torch.Tensor):
            handed[key] = value.to(first.device, first.dtype if value.is_floating_point() else None)
    return handed


def object_detection_loss(opened: Any, batch: list[Any], seed: int) -> torch.Tensor:
    handed = _object_detection_encoded(
        opened, [picture for picture, _ in batch], [boxes for _, boxes in batch]
    )
    return opened.model(**handed).loss


def object_detection_measure(opened: Any, held_back: list[Any]) -> float:
    total = 0.0
    for start in range(0, len(held_back), OBJECT_DETECTION_BATCH):
        piece = held_back[start : start + OBJECT_DETECTION_BATCH]
        total += float(object_detection_loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def _object_detection_drawn(picture: Any, found: list[tuple[str, float, list[float]]]) -> Any:
    from PIL import ImageDraw  # noqa: PLC0415

    scale = min(1.0, OBJECT_DETECTION_SHOWN_SIDE / max(picture.size))
    drawn = picture.resize(
        (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
    )
    pen = ImageDraw.Draw(drawn)
    for name, sure, (x0, y0, x1, y1) in found:
        corners = [x0 * scale, y0 * scale, x1 * scale, y1 * scale]
        pen.rectangle(corners, outline=(255, 200, 0), width=2)
        pen.text((corners[0] + 2, corners[1] + 1), f"{name} {sure:.2f}", fill=(255, 200, 0))
    line = (
        f"{len(found)} found: " + ", ".join(f"{name} {sure:.2f}" for name, sure, _ in found)
        if found
        else f"nothing found at least {OBJECT_DETECTION_SURE:.2f} sure"
    )
    pen.rectangle([0, 0, drawn.width, 12], fill=(0, 0, 0))
    pen.text((2, 0), line, fill=(255, 255, 255))
    return drawn


def object_detection_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each picture of the data: the boxes the model finds, drawn on it with their classes
    # and how sure it is, and a line that says what it found.
    found: list[dict[str, object]] = []
    process: Any = getattr(opened.reader, "post_process_object_detection", None)
    readable = process is not None
    if not readable:
        raise ValueError(
            "This model's image processor cannot read what the model found "
            "(`post_process_object_detection`): write its recipe's `show`."
        )
    names = opened.model.config.id2label
    for each in inputs:
        if isinstance(each, str):
            raise ValueError("A test's input here is a picture of the data: name it by `row`.")
        picture = each[0]  # type: ignore[index]
        said = opened.model(**_object_detection_encoded(opened, [picture], None))
        result = process(
            said, threshold=OBJECT_DETECTION_SURE, target_sizes=[(picture.height, picture.width)]
        )[0]
        boxes = sorted(
            zip(
                result["scores"].tolist(),
                result["labels"].tolist(),
                result["boxes"].tolist(),
                strict=True,
            ),
            key=lambda one: -one[0],
        )[:OBJECT_DETECTION_MOST_SHOWN]
        drawn = _object_detection_drawn(
            picture, [(str(names.get(at, at)), sure, box) for sure, at, box in boxes]
        )
        found.append({"input": "a picture of the data", "output": _jpeg(drawn), "picture": True})
    return found


# ---------------------------------------------------------------------------------------
# The kind `segmentation`.
#
# A recipe for a model that outlines what is in a picture (segmentation): SegFormer,
# UPerNet, BEiT, DPT and their like, which name a class for each pixel, and Mask2Former,
# MaskFormer and their like, which outline each thing as a mask of its own. Which one is
# read from the model itself: a class its configuration names that ends in
# `ForSemanticSegmentation`, opened with transformers' own Auto class for it, or one that
# ends in `ForUniversalSegmentation` or `ForInstanceSegmentation` (or that the Auto class
# for those maps), opened with that Auto class; its head and its classes as its files have
# them. The labels are built by the model's own image processor from a mask of classes
# (its `segmentation_maps`), and the loss is the model's own: for the first kind the error
# of each pixel's class, for the second it matches the masks it found to the data's (one
# for each class in the picture) and scores their classes and shapes. LoRA trains the
# model's linear layers; a convolution stays as it is, and the look says how many. A model
# whose own forward needs more than a picture and its masks (a task's words, each object's
# box) is said not to train here. The data: a column of pictures, and a column of masks,
# each a picture as large as its own whose every pixel is the number of its class (a grey
# or palette picture, as the Hub's segmentation data sets keep them). A mask of colours is
# refused in a sentence. A model learns here only the classes its head already has: a mask
# with other classes is refused in a sentence, since LoRA cannot grow a head. Rows whose
# picture or mask cannot be read, or whose mask is not as large as the picture, are left
# out, and the look says how many. Copy it and change what your model needs.


SEGMENTATION_PICTURES = ("image", "pixel_values", "img", "picture")
SEGMENTATION_MASKS = ("label", "mask", "annotation", "segmentation", "semantic_map", "labels")
# How many pictures a step reads, and the held-back score at once.
SEGMENTATION_BATCH = 4
# What `show` draws: a picture no wider than so many pixels, and so many classes named.
SEGMENTATION_SHOWN_SIDE = 512
SEGMENTATION_NAMED = 4
# What a model that outlines each thing may be handed beside its picture.
SEGMENTATION_HANDED = {"pixel_values", "pixel_mask", "mask_labels", "class_labels"}


def segmentation_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    classes = [str(each) for each in getattr(config, "architectures", None) or []]
    if any(name.endswith("ForSemanticSegmentation") for name in classes):
        kind, opener = "pixels", AutoModelForSemanticSegmentation
    elif any(
        name.endswith(("ForUniversalSegmentation", "ForInstanceSegmentation"))
        or name in MODEL_FOR_UNIVERSAL_SEGMENTATION_MAPPING_NAMES.values()
        for name in classes
    ):
        kind, opener = "masks", AutoModelForUniversalSegmentation
    else:
        raise ValueError(
            f"This model names {', '.join(classes) or 'no class'} in its configuration, and no "
            "class that outlines what is in a picture: this example trains a model whose files "
            "hold its head of classes."
        )
    found, info = opener.from_pretrained(
        model.folder,
        use_safetensors=True,
        local_files_only=True,
        device_map=model.device_map,
        output_loading_info=True,
    )
    missing = [str(each) for each in info.get("missing_keys", [])]
    if missing:
        raise ValueError(
            f"This model's files do not hold {missing[0]}: it would be made afresh of random "
            "numbers that could not be kept. Start from a model trained to outline pictures."
        )
    if model.device_map is None:
        found.to(model.device)
    takes = inspect.signature(found.forward).parameters
    if kind == "pixels":
        if "labels" not in takes:
            raise ValueError(
                "This model's own forward takes no `labels`, so it gives no loss of the classes "
                "it names: write its recipe with a loss of its own."
            )
    else:
        needed = [
            name
            for name, each in takes.items()
            if each.default is inspect.Parameter.empty
            and each.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
            and name not in SEGMENTATION_HANDED
        ]
        if needed or not {"mask_labels", "class_labels"} <= set(takes):
            what = ", ".join(needed) if needed else "each object's own box and mask"
            raise ValueError(
                f"This model learns from {what} beside a picture, and this example hands only a "
                "picture and its masks of classes: write its recipe to hand those too."
            )
    reader: Any = AutoImageProcessor.from_pretrained(model.folder, local_files_only=True)
    if "segmentation_maps" not in inspect.signature(reader.preprocess).parameters:
        raise ValueError(
            "This model's image processor takes no masks (`segmentation_maps`), so it cannot "
            "build what the model learns from: write its recipe to build its labels."
        )
    return types.SimpleNamespace(model=found, reader=reader, kind=kind, takes=set(takes))


def segmentation_trainable(opened: Any) -> Any:
    return opened.model


def _segmentation_columns(given: Data) -> tuple[str, str]:
    pictures = given.column or next(
        (n for n in SEGMENTATION_PICTURES if _has(given, n)), SEGMENTATION_PICTURES[0]
    )
    masks = given.image or next(
        (n for n in SEGMENTATION_MASKS if n != pictures and _has(given, n)), SEGMENTATION_MASKS[0]
    )
    return pictures, masks


SEGMENTATION_COLOURED = (
    "The masks in the column {masks} are pictures in colour: this example reads a mask whose "
    "every pixel is the number of its class (a grey or palette picture). Copy it and change "
    "the colours to their classes' numbers."
)


def _segmentation_mask(given: Data, value: Any, masks: str) -> Any:
    if isinstance(value, list):
        return numpy.array(value, dtype=numpy.int64)
    opened = _opened_picture(given, value)
    if opened is None:
        return None
    if opened.mode in ("RGB", "RGBA"):
        held = numpy.array(opened.convert("RGB"))
        if not (held[..., 0] == held[..., 1]).all() or not (held[..., 0] == held[..., 2]).all():
            raise ValueError(SEGMENTATION_COLOURED.format(masks=masks))
        return held[..., 0]
    return numpy.array(opened)


def _segmentation_read(opened: Any, given: Data) -> tuple[list[Any], int]:
    """The rows (a picture and its mask of classes), and how many were left out."""
    pictures, masks = _segmentation_columns(given)
    found: list[Any] = []
    left_out = 0
    for value, said in zip(given.column_values(pictures), given.column_values(masks), strict=True):
        try:
            picture = _opened_picture(given, value) if value is not None else None
            mask = _segmentation_mask(given, said, masks) if said is not None else None
        except ValueError:
            raise
        except Exception:
            picture = mask = None
        if (
            picture is None
            or mask is None
            or mask.ndim != 2
            or mask.shape != (picture.height, picture.width)
        ):
            left_out += 1
            continue
        found.append((picture.convert("RGB"), mask))
    return found, left_out


def _segmentation_encoded(
    opened: Any, pictures: list[Any], masks: list[Any] | None
) -> dict[str, Any]:
    first = next(opened.model.parameters())
    if masks is None:
        encoded = opened.reader(images=pictures, return_tensors="pt")
    else:
        encoded = opened.reader(images=pictures, segmentation_maps=masks, return_tensors="pt")
    handed: dict[str, Any] = {}
    for key, value in encoded.items():
        if key not in opened.takes:
            continue
        if isinstance(value, list):
            handed[key] = [
                each.to(first.device, first.dtype if each.is_floating_point() else None)
                for each in value
            ]
        elif isinstance(value, torch.Tensor):
            handed[key] = value.to(first.device, first.dtype if value.is_floating_point() else None)
    return handed


def _segmentation_classes_of(opened: Any, handed: dict[str, Any]) -> set[int]:
    """The classes the model would be taught, as its own image processor made them."""
    if opened.kind == "pixels":
        ignored = int(getattr(opened.model.config, "semantic_loss_ignore_index", 255))
        return {int(each) for each in handed["labels"].unique().tolist()} - {ignored}
    return {int(each) for labels in handed["class_labels"] for each in labels.tolist()}


def _segmentation_check(opened: Any, found: list[Any]) -> None:
    config = opened.model.config
    for start in range(0, len(found), SEGMENTATION_BATCH):
        piece = found[start : start + SEGMENTATION_BATCH]
        named = _segmentation_classes_of(
            opened, _segmentation_encoded(opened, [p for p, _ in piece], [m for _, m in piece])
        )
        other = sorted(each for each in named if not 0 <= each < config.num_labels)
        if other:
            raise ValueError(
                f"The masks name the class {other[0]}, which this model's head does not have: it "
                f"has {config.num_labels} classes, counted from 0. This example teaches a model "
                "only the classes its head already has."
            )


def _segmentation_kept(opened: Any) -> str:
    convolutions = sum(
        1
        for module in opened.model.modules()
        if isinstance(module, torch.nn.Conv2d | torch.nn.Conv1d | torch.nn.Conv3d)
    )
    said = "LoRA trains its linear layers (attention, and its head where it is one)"
    return (
        f"{said}; its {convolutions} convolutions stay as they are." if convolutions else f"{said}."
    )


def segmentation_describe(opened: Any, given: Data) -> dict[str, object]:
    pictures, masks = _segmentation_columns(given)
    given.column_values(pictures)  # a column the file does not have is said first
    given.column_values(masks)
    try:
        found, left_out = _segmentation_read(opened, given)
        _segmentation_check(opened, found)
    except ValueError as wrong:
        return {"column": pictures, "image": masks, "why_not": str(wrong)}
    told = [_segmentation_kept(opened)]
    if left_out:
        told.append(
            f"{left_out} rows are left out: a picture or its mask is unreadable, or the mask is "
            "not as large as the picture."
        )
    names = opened.model.config.id2label
    return {
        "column": pictures,
        "image": masks,
        "rows": len(found),
        "sample": told
        + [
            "a picture of "
            + ", ".join(str(names.get(int(at), at)) for at in numpy.unique(mask)[:6])
            for _, mask in found[:3]
        ],
    }


def segmentation_rows(opened: Any, given: Data) -> list[Any]:
    found, _left_out = _segmentation_read(opened, given)
    _segmentation_check(opened, found)
    return found


def segmentation_loss(opened: Any, batch: list[Any], seed: int) -> torch.Tensor:
    handed = _segmentation_encoded(
        opened, [picture for picture, _ in batch], [mask for _, mask in batch]
    )
    first = next(opened.model.parameters())
    # A model that outlines each thing scores its masks at points it draws at random: drawn
    # from `seed`, so that a step gives the same loss again.
    devices = [first.device] if first.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return opened.model(**handed).loss


def segmentation_measure(opened: Any, held_back: list[Any]) -> float:
    total = 0.0
    for start in range(0, len(held_back), SEGMENTATION_BATCH):
        piece = held_back[start : start + SEGMENTATION_BATCH]
        total += float(segmentation_loss(opened, piece, start)) * len(piece)
    return total / len(held_back)


def _segmentation_colour(at: int) -> tuple[int, int, int]:
    return ((at * 97 + 40) % 256, (at * 57 + 160) % 256, (at * 151 + 90) % 256)


def _segmentation_drawn(opened: Any, picture: Any, found: Any) -> Any:
    from PIL import Image, ImageDraw  # noqa: PLC0415

    classes = numpy.asarray(found, dtype=numpy.int64)
    painted = numpy.zeros((*classes.shape, 3), dtype=numpy.uint8)
    for at in numpy.unique(classes):
        painted[classes == at] = _segmentation_colour(int(at))
    laid = Image.blend(picture, Image.fromarray(painted), 0.5)
    scale = min(1.0, SEGMENTATION_SHOWN_SIDE / max(laid.size))
    laid = laid.resize((max(1, round(laid.width * scale)), max(1, round(laid.height * scale))))
    names = opened.model.config.id2label
    shares = sorted(
        ((int((classes == at).sum()), int(at)) for at in numpy.unique(classes)), reverse=True
    )[:SEGMENTATION_NAMED]
    line = ", ".join(f"{names.get(at, at)} {count / classes.size:.0%}" for count, at in shares)
    pen = ImageDraw.Draw(laid)
    pen.rectangle([0, 0, laid.width, 12], fill=(0, 0, 0))
    pen.text((2, 0), line, fill=(255, 255, 255))
    return laid


def segmentation_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each picture of the data: the classes the model names, each laid over it in a colour
    # of its own, and a line that says how much of the picture each takes.
    process: Any = getattr(opened.reader, "post_process_semantic_segmentation", None)
    readable = process is not None
    if not readable:
        raise ValueError(
            "This model's image processor cannot read the classes the model names "
            "(`post_process_semantic_segmentation`): write its recipe's `show`."
        )
    found: list[dict[str, object]] = []
    for each in inputs:
        if isinstance(each, str):
            raise ValueError("A test's input here is a picture of the data: name it by `row`.")
        picture = each[0]  # type: ignore[index]
        said = opened.model(**_segmentation_encoded(opened, [picture], None))
        classes = process(said, target_sizes=[(picture.height, picture.width)])[0]
        drawn = _segmentation_drawn(opened, picture, classes.cpu().numpy())
        found.append({"input": "a picture of the data", "output": _jpeg(drawn), "picture": True})
    return found


# ---------------------------------------------------------------------------------------
# The kind `depth`.
#
# A recipe for a model that tells depth from a picture (Depth Anything, DPT, GLPN,
# ZoeDepth and their like): how far each pixel of a picture is. Which model it opens is
# read from the model itself: a class its configuration names that ends in
# `ForDepthEstimation`, opened with transformers' own Auto class for it, its head as its
# files have it. Most of these models' own forward computes no loss (the library says
# "Training is not implemented yet"); where one does, from `labels` (GLPN's), its own loss
# is used. Elsewhere this recipe scores the model itself, as a recipe may: the loss of
# MiDaS, which taught DPT, is the error of the model's depth against the data's after each
# is brought to the same middle and spread, so it teaches the shape of a scene (what is
# nearer than what, and by how much), not its distance in metres, and a model that tells
# metres is not held to them. A model tells either nearness (most do: what is close is
# large) or distance; which one is read from the model as it is, by which of the two its
# depth of the first pictures of the data agrees with more, and the look says which. LoRA
# trains the model's linear layers; a convolution (its head, often) stays as it is, and
# the look says how many. The data: a column of pictures, and a column of their depth,
# each a picture as large as its own (a 16-bit grey PNG, or a picture of numbers) or a
# list of rows of numbers, larger where it is farther, in any unit. A pixel of no depth
# (0, or not a number) counts for nothing. Rows whose picture or depth cannot be read, or
# whose depth is not as large as the picture or holds no depth at all, are left out, and
# the look says how many. Copy it and change what your model needs.


DEPTH_PICTURES = ("image", "rgb", "img", "picture")
DEPTH_DEPTHS = ("depth_map", "depth", "depth_image", "label")
# How many pictures a step reads, and the held-back score at once; and how many pictures tell
# whether the model gives nearness or distance.
DEPTH_BATCH = 4
DEPTH_TELLING = 8
# What `show` draws: each half no wider than so many pixels.
DEPTH_SHOWN_SIDE = 384


def depth_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    classes = [str(each) for each in getattr(config, "architectures", None) or []]
    if not any(name.endswith("ForDepthEstimation") for name in classes):
        raise ValueError(
            f"This model names {', '.join(classes) or 'no class'} in its configuration, and no "
            "class that tells depth from a picture: this example trains a model whose files "
            "hold its head of depth."
        )
    found, info = AutoModelForDepthEstimation.from_pretrained(
        model.folder,
        use_safetensors=True,
        local_files_only=True,
        device_map=model.device_map,
        output_loading_info=True,
    )
    missing = [str(each) for each in info.get("missing_keys", [])]
    if missing:
        raise ValueError(
            f"This model's files do not hold {missing[0]}: it would be made afresh of random "
            "numbers that could not be kept. Start from a model trained to tell depth."
        )
    if model.device_map is None:
        found.to(model.device)
    reader: Any = AutoImageProcessor.from_pretrained(model.folder, local_files_only=True)
    opened = types.SimpleNamespace(model=found, reader=reader, own=False)
    opened.own = _depth_own_loss(opened)
    return opened


def _depth_own_loss(opened: Any) -> bool:
    """Whether the model's own forward computes a loss from `labels`: asked once, of a blank
    picture, changing nothing."""
    from PIL import Image  # noqa: PLC0415

    handed = _depth_encoded(opened, [Image.new("RGB", (64, 64))])
    with torch.no_grad():
        said = opened.model(**handed)
        shape = said.predicted_depth.shape
        try:
            again = opened.model(
                **handed, labels=torch.ones(shape, device=said.predicted_depth.device)
            )
        except (NotImplementedError, ValueError, RuntimeError, TypeError):
            return False
    return getattr(again, "loss", None) is not None


def depth_trainable(opened: Any) -> Any:
    return opened.model


def _depth_columns(given: Data) -> tuple[str, str]:
    pictures = given.column or next(
        (n for n in DEPTH_PICTURES if _has(given, n)), DEPTH_PICTURES[0]
    )
    depths = given.image or next(
        (n for n in DEPTH_DEPTHS if n != pictures and _has(given, n)), DEPTH_DEPTHS[0]
    )
    return pictures, depths


def _depth_depth(given: Data, value: Any) -> Any:
    if isinstance(value, list):
        held = numpy.array(value, dtype=numpy.float64)
    else:
        opened = _opened_picture(given, value)
        if opened is None:
            return None
        held = numpy.array(opened, dtype=numpy.float64)
        if held.ndim == 3:
            held = held[..., 0]
    held[~numpy.isfinite(held)] = 0.0
    return held


def _depth_encoded(opened: Any, pictures: list[Any]) -> dict[str, Any]:
    first = next(opened.model.parameters())
    encoded = opened.reader(images=pictures, return_tensors="pt")
    return {"pixel_values": encoded["pixel_values"].to(first.device, first.dtype)}


def _depth_predicted(opened: Any, pictures: list[Any], shape: tuple[int, int]) -> torch.Tensor:
    """The model's depth of each picture, brought to the size of the data's depth."""
    said = opened.model(**_depth_encoded(opened, pictures)).predicted_depth.float()
    if said.dim() == 4:
        said = said[:, 0]
    return torch.nn.functional.interpolate(
        said[:, None], size=shape, mode="bilinear", align_corners=False
    )[:, 0]


def _depth_agreement(one: Any, other: Any) -> float:
    if one.size < 2 or float(one.std()) == 0.0 or float(other.std()) == 0.0:
        return 0.0
    return float(numpy.corrcoef(one, other)[0, 1])


def _depth_space(opened: Any, found: list[Any]) -> str:
    """Whether the model as it is tells nearness or distance: the one its depth of the first
    pictures agrees with more."""
    near = far = 0.0
    with torch.no_grad():
        for picture, depth in found[:DEPTH_TELLING]:
            predicted = _depth_predicted(opened, [picture], depth.shape)[0].cpu().numpy()
            seen = depth > 0
            far += _depth_agreement(predicted[seen], depth[seen])
            near += _depth_agreement(predicted[seen], 1.0 / depth[seen])
    return "near" if near >= far else "far"


def _depth_read(opened: Any, given: Data) -> tuple[list[Any], int]:
    pictures, depths = _depth_columns(given)
    found: list[Any] = []
    left_out = 0
    for value, said in zip(given.column_values(pictures), given.column_values(depths), strict=True):
        try:
            picture = _opened_picture(given, value) if value is not None else None
            depth = _depth_depth(given, said) if said is not None else None
        except Exception:
            picture = depth = None
        if (
            picture is None
            or depth is None
            or depth.shape != (picture.height, picture.width)
            or not (depth > 0).any()
        ):
            left_out += 1
            continue
        found.append((picture.convert("RGB"), depth))
    return found, left_out


def _depth_kept(opened: Any) -> str:
    convolutions = sum(
        1
        for module in opened.model.modules()
        if isinstance(module, torch.nn.Conv2d | torch.nn.ConvTranspose2d | torch.nn.Conv1d)
    )
    said = "LoRA trains its linear layers (attention)"
    return (
        f"{said}; its {convolutions} convolutions stay as they are." if convolutions else f"{said}."
    )


def depth_describe(opened: Any, given: Data) -> dict[str, object]:
    pictures, depths = _depth_columns(given)
    given.column_values(pictures)  # a column the file does not have is said first
    given.column_values(depths)
    found, left_out = _depth_read(opened, given)
    if not found:
        return {
            "column": pictures,
            "image": depths,
            "why_not": (
                f"No row of the columns {pictures} and {depths} holds a readable picture and a "
                "depth as large as it: name the columns, or choose another data set."
            ),
        }
    space = _depth_space(opened, found)
    told = [
        _depth_kept(opened),
        "It is scored by its own loss, against the data's depth in the units the model tells."
        if opened.own
        else (
            "It tells "
            + ("nearness" if space == "near" else "distance")
            + ", and is taught the shape of each scene (what is nearer than what), not metres."
        ),
    ]
    if left_out:
        told.append(
            f"{left_out} rows are left out: a picture or its depth is unreadable, holds no "
            "depth, or is not as large as the picture."
        )
    return {
        "column": pictures,
        "image": depths,
        "rows": len(found),
        "sample": told
        + [
            f"a picture of {p.width} by {p.height}, depth {d[d > 0].min():.2f} to {d.max():.2f}"
            for p, d in found[:3]
        ],
    }


def depth_rows(opened: Any, given: Data) -> list[Any]:
    found, _left_out = _depth_read(opened, given)
    if not found:
        return []
    space = _depth_space(opened, found)
    return [(picture, depth, space) for picture, depth in found]


def _depth_normal(values: torch.Tensor) -> torch.Tensor:
    # Brought to the middle and the spread MiDaS brings them to: less their median, over their
    # mean distance from it.
    middle = values.median()
    return (values - middle) / (values - middle).abs().mean().clamp_min(1e-6)


def depth_loss(opened: Any, batch: list[Any], seed: int) -> torch.Tensor:
    total: list[torch.Tensor] = []
    first = next(opened.model.parameters())
    for picture, depth, space in batch:
        wanted = torch.tensor(depth, dtype=torch.float32, device=first.device)
        if opened.own:
            # Its own loss, against the data's depth brought to the size of its own.
            handed = _depth_encoded(opened, [picture])
            with torch.no_grad():
                size = opened.model(**handed).predicted_depth.shape[-2:]
            labels = torch.nn.functional.interpolate(wanted[None, None], size=size, mode="nearest")
            total.append(opened.model(**handed, labels=labels[:, 0]).loss)
            continue
        predicted = _depth_predicted(opened, [picture], depth.shape)[0]
        seen = wanted > 0
        target = 1.0 / wanted[seen] if space == "near" else wanted[seen]
        total.append((_depth_normal(predicted[seen]) - _depth_normal(target)).abs().mean())
    return torch.stack(total).mean()


def depth_measure(opened: Any, held_back: list[Any]) -> float:
    total = 0.0
    for start in range(0, len(held_back), DEPTH_BATCH):
        piece = held_back[start : start + DEPTH_BATCH]
        total += float(depth_loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def _depth_drawn(picture: Any, predicted: Any, space: str) -> Any:
    from PIL import Image, ImageDraw  # noqa: PLC0415

    low, high = float(predicted.min()), float(predicted.max())
    spread = (predicted - low) / (high - low) if high > low else predicted * 0.0
    bright = spread if space == "near" else 1.0 - spread
    depth = Image.fromarray((bright * 255).astype(numpy.uint8)).convert("RGB")
    scale = min(1.0, DEPTH_SHOWN_SIDE / max(picture.size))
    side = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
    both = Image.new("RGB", (side[0] * 2, side[1]))
    both.paste(picture.resize(side), (0, 0))
    both.paste(depth.resize(side), (side[0], 0))
    pen = ImageDraw.Draw(both)
    pen.rectangle([0, 0, both.width, 12], fill=(0, 0, 0))
    pen.text(
        (2, 0),
        "the picture, and its depth as the model tells it: bright is near",
        fill=(255, 255, 255),
    )
    return both


def depth_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each picture of the data: the picture and, beside it, its depth as the model tells
    # it, near bright and far dark.
    found: list[dict[str, object]] = []
    for each in inputs:
        if isinstance(each, str):
            raise ValueError("A test's input here is a picture of the data: name it by `row`.")
        picture, _depth_of, space = each  # type: ignore[misc]
        predicted = _depth_predicted(opened, [picture], (picture.height, picture.width))[0]
        drawn = _depth_drawn(picture, predicted.cpu().numpy(), space)
        found.append({"input": "a picture of the data", "output": _jpeg(drawn), "picture": True})
    return found


# ---------------------------------------------------------------------------------------
# The kind `matching`.
#
# A recipe for a model that matches pictures and words (CLIP, SigLIP, ALIGN and their
# like): it reads a picture and a text each into numbers, and tells how well they match,
# as a search of pictures by words, or a classifier of pictures by the names of their
# classes, does. Which model it opens is read from the model itself: transformers' own
# Auto class for matching pictures to words with no classes of its own (zero-shot image
# classification) opens it, as its files have it. It is taught from pictures and their
# captions by the model's own loss, which its forward gives when it is asked for it
# (`return_loss`): in each batch every picture should match its own caption better than
# the others' (CLIP's contrastive loss, or SigLIP's of each pair). The words are read as
# the model's own tokenizer reads them, padded to the longest the model reads, as SigLIP
# was trained. LoRA trains the linear layers of both its encoders, of pictures and of
# words, and their projections. The data: a column of pictures and a column of their
# captions. A batch is four rows, so four pictures and four captions: captions that differ
# teach it most. Rows whose picture cannot be read, or whose caption is empty, are left
# out, and the look says how many. A test's input is a picture of the data, by its row:
# `show` says which of a few captions of the data it matches best, and where its own
# caption ranks among them. Copy it and change what your model needs.


MATCHING_PICTURES = ("image", "img", "picture", "jpg", "png")
MATCHING_CAPTIONS = ("caption", "text", "captions", "sentences", "txt", "label")
# How many rows a step reads, and the held-back score at once.
MATCHING_BATCH = 4
# How many captions of the data a picture is matched against in `show`.
MATCHING_CANDIDATES = 8
# The longest text it reads, where its configuration says nothing shorter.
MATCHING_LONGEST = 128


def matching_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    classes = [str(each) for each in getattr(config, "architectures", None) or []]
    try:
        found, info = AutoModelForZeroShotImageClassification.from_pretrained(
            model.folder,
            use_safetensors=True,
            local_files_only=True,
            device_map=model.device_map,
            output_loading_info=True,
        )
    except ValueError:
        raise ValueError(
            f"This model names {', '.join(classes) or 'no class'} in its configuration, and "
            "transformers opens none of them as a model that matches pictures and words."
        ) from None
    missing = [str(each) for each in info.get("missing_keys", [])]
    if missing:
        raise ValueError(
            f"This model's files do not hold {missing[0]}: it would be made afresh of random "
            "numbers that could not be kept. Start from a model trained to match pictures and "
            "words."
        )
    takes = set(inspect.signature(found.forward).parameters)
    if "return_loss" not in takes:
        raise ValueError(
            "This model's own forward gives no loss of pictures matched to words "
            "(`return_loss`): write its recipe with a loss of its own."
        )
    if model.device_map is None:
        found.to(model.device)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    pictures: Any = AutoImageProcessor.from_pretrained(model.folder, local_files_only=True)
    text_config = getattr(config, "text_config", None)
    longest = min(
        int(getattr(text_config, "max_position_embeddings", MATCHING_LONGEST) or MATCHING_LONGEST),
        int(getattr(words, "model_max_length", MATCHING_LONGEST) or MATCHING_LONGEST),
        MATCHING_LONGEST,
    )
    return types.SimpleNamespace(
        model=found, words=words, pictures=pictures, takes=takes, longest=longest
    )


def matching_trainable(opened: Any) -> Any:
    return opened.model


def _matching_columns(given: Data) -> tuple[str, str]:
    pictures = given.image or next(
        (n for n in MATCHING_PICTURES if _has(given, n)), MATCHING_PICTURES[0]
    )
    captions = given.column or next(
        (n for n in MATCHING_CAPTIONS if n != pictures and _has(given, n)), MATCHING_CAPTIONS[0]
    )
    return pictures, captions


def _matching_caption(value: Any) -> str:
    # A row may keep several captions of one picture: its first.
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "").strip()


def _matching_read(given: Data) -> tuple[list[tuple[Any, str]], int]:
    pictures, captions = _matching_columns(given)
    found: list[tuple[Any, str]] = []
    left_out = 0
    for value, said in zip(
        given.column_values(pictures), given.column_values(captions), strict=True
    ):
        caption = _matching_caption(said)
        try:
            picture = _picture(given, value) if value is not None and caption else None
        except Exception:
            picture = None
        if picture is None:
            left_out += 1
            continue
        found.append((picture, caption))
    return found, left_out


def matching_describe(opened: Any, given: Data) -> dict[str, object]:
    pictures, captions = _matching_columns(given)
    given.column_values(pictures)  # a column the file does not have is said first
    given.column_values(captions)
    found, left_out = _matching_read(given)
    told = ["LoRA trains the linear layers of both its encoders, of pictures and of words."]
    if left_out:
        told.append(
            f"{left_out} rows are left out: a picture is unreadable, or its caption is empty."
        )
    return {
        "column": captions,
        "image": pictures,
        "rows": len(found),
        "sample": told + [caption[:200] for _, caption in found[:3]],
    }


def matching_rows(opened: Any, given: Data) -> list[Any]:
    # Each row with the few captions of the data it is matched against in `show`: the first
    # that differ, its own among them.
    found, _left_out = _matching_read(given)
    distinct = list(dict.fromkeys(caption for _, caption in found))[:MATCHING_CANDIDATES]
    made: list[Any] = []
    for picture, caption in found:
        candidates = distinct if caption in distinct else [*distinct[:-1], caption]
        made.append((picture, caption, tuple(candidates)))
    return made


def _matching_handed(opened: Any, pictures: list[Any], captions: list[str]) -> dict[str, Any]:
    first = next(opened.model.parameters())
    words = opened.words(
        captions,
        padding="max_length",
        truncation=True,
        max_length=opened.longest,
        return_tensors="pt",
    )
    seen = opened.pictures(images=pictures, return_tensors="pt")
    handed: dict[str, Any] = {}
    for key, value in {**dict(words), **dict(seen)}.items():
        if key in opened.takes and isinstance(value, torch.Tensor):
            handed[key] = value.to(first.device, first.dtype if value.is_floating_point() else None)
    return handed


def matching_loss(opened: Any, batch: list[Any], seed: int) -> torch.Tensor:
    handed = _matching_handed(opened, [row[0] for row in batch], [row[1] for row in batch])
    return opened.model(**handed, return_loss=True).loss


def matching_measure(opened: Any, held_back: list[Any]) -> float:
    # In batches as a step reads them, at least two rows each: one alone matches nothing.
    pieces = [
        held_back[start : start + MATCHING_BATCH]
        for start in range(0, len(held_back), MATCHING_BATCH)
    ]
    if len(pieces) > 1 and len(pieces[-1]) < 2:
        pieces[-2] = pieces[-2] + pieces.pop()
    total = sum(float(matching_loss(opened, piece, 0)) * len(piece) for piece in pieces)
    return total / len(held_back)


def matching_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each picture of the data: the caption it matches best among a few of the data's,
    # how sure, and where its own caption ranks.
    found: list[dict[str, object]] = []
    for each in inputs:
        if isinstance(each, str):
            raise ValueError("A test's input here is a picture of the data: name it by `row`.")
        picture, caption, candidates = each  # type: ignore[misc]
        said = opened.model(**_matching_handed(opened, [picture], list(candidates)))
        sure = said.logits_per_image[0].float().softmax(-1)
        order = sure.argsort(descending=True).tolist()
        best = int(order[0])
        rank = order.index(list(candidates).index(caption)) + 1
        found.append(
            {
                "input": f"a picture of the data, captioned {caption!r}",
                "output": (
                    f"best match {candidates[best]!r} ({float(sure[best]):.2f}); its own caption "
                    f"ranks {rank} of {len(candidates)}"
                ),
            }
        )
    return found


# Each kind's own hooks, by its name.
KINDS: dict[str, dict[str, Any]] = {
    "classifier": {
        "open": classifier_open,
        "trainable": classifier_trainable,
        "describe": classifier_describe,
        "rows": classifier_rows,
        "loss": classifier_loss,
        "measure": classifier_measure,
        "show": classifier_show,
    },
    "object_detection": {
        "open": object_detection_open,
        "trainable": object_detection_trainable,
        "describe": object_detection_describe,
        "rows": object_detection_rows,
        "loss": object_detection_loss,
        "measure": object_detection_measure,
        "show": object_detection_show,
    },
    "segmentation": {
        "open": segmentation_open,
        "trainable": segmentation_trainable,
        "describe": segmentation_describe,
        "rows": segmentation_rows,
        "loss": segmentation_loss,
        "measure": segmentation_measure,
        "show": segmentation_show,
    },
    "depth": {
        "open": depth_open,
        "trainable": depth_trainable,
        "describe": depth_describe,
        "rows": depth_rows,
        "loss": depth_loss,
        "measure": depth_measure,
        "show": depth_show,
    },
    "matching": {
        "open": matching_open,
        "trainable": matching_trainable,
        "describe": matching_describe,
        "rows": matching_rows,
        "loss": matching_loss,
        "measure": matching_measure,
        "show": matching_show,
    },
}
