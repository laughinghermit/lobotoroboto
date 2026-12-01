"""A recipe for a classifier: a model that puts a label on a text, on each word of a text, or
on a picture, and a search reranker (a pair of texts, one score: a classifier of one label).

Which one is read from the model itself: the class its configuration names
(`...ForSequenceClassification`, `...ForTokenClassification`, `...ForImageClassification`)
is opened with transformers' own Auto class for it, its head and labels as its files have
them. The loss is the model's own, given the labels: cross-entropy over its labels, or the
squared error of a score where it has one label. Every linear layer is trained, its head
among them.

The data: `column` names what is classified (a text; a pair of texts as two columns,
`query,passage`; the words of a text as a list; or a picture) and `inputs` names the labels
(a label's number or its name, a number for a score, or a list of labels, one for each
word). Left unnamed, they are found among the usual names. A model with no head of its own
in its files is not trained here: a head made afresh would be random numbers that could not
be kept. Copy it and change what your model needs.
"""

from __future__ import annotations

import io
import types
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from lobotoroboto_engine.recipe import Data, Model

# The kinds, by the end of the class the model's configuration names, with the Auto class
# that opens each and the names its columns usually have.
KINDS: dict[str, tuple[Any, tuple[str, ...]]] = {
    "ForSequenceClassification": (
        AutoModelForSequenceClassification,
        ("text", "sentence", "query,passage", "query,document", "sentence1,sentence2"),
    ),
    "ForTokenClassification": (AutoModelForTokenClassification, ("tokens", "words")),
    "ForImageClassification": (AutoModelForImageClassification, ("image", "img", "picture")),
}
LABELS = ("label", "labels", "ner_tags", "tags", "score")
# How many rows the held-back score is measured on at once.
MEASURED_AT_ONCE = 8
LONGEST = 256


def _kind(classes: list[str]) -> str | None:
    return next((end for name in classes for end in KINDS if name.endswith(end)), None)


def open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    classes = [str(each) for each in getattr(config, "architectures", None) or []]
    kind = _kind(classes)
    if kind is None:
        raise ValueError(
            f"This model names {', '.join(classes) or 'no class'} in its configuration, and no "
            "classifier: the classifier example trains a model whose files hold its head."
        )
    found, info = KINDS[kind][0].from_pretrained(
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
    if kind == "ForImageClassification":
        reader: Any = AutoImageProcessor.from_pretrained(model.folder, local_files_only=True)
    else:
        reader = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(model=found, reader=reader, kind=kind)


def trainable(opened: Any) -> Any:
    return opened.model


def _has(given: Data, name: str) -> bool:
    try:
        given.column_values(name)
    except Exception:
        return False
    return True


def _columns(opened: Any, given: Data) -> tuple[str, str]:
    inputs = given.column or next(
        (
            name
            for name in KINDS[opened.kind][1]
            if all(_has(given, each) for each in name.split(","))
        ),
        KINDS[opened.kind][1][0],
    )
    labels = given.image or next((name for name in LABELS if _has(given, name)), LABELS[0])
    return inputs, labels


def _label(opened: Any, value: Any) -> Any:
    config = opened.model.config
    if config.num_labels == 1:
        return float(value)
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


def _picture(value: Any) -> Any:
    from PIL import Image  # noqa: PLC0415

    held: Any = value.get("bytes") if isinstance(value, dict) else value
    return Image.open(io.BytesIO(held)).convert("RGB")


def _read(opened: Any, given: Data, inputs: str) -> list[Any]:
    names = inputs.split(",")
    if len(names) == 2:
        return [
            (str(one), str(other))
            for one, other in zip(
                given.column_values(names[0]), given.column_values(names[1]), strict=True
            )
        ]
    return given.column_values(inputs)


def describe(opened: Any, given: Data) -> dict[str, object]:
    inputs, labels = _columns(opened, given)
    found = _read(opened, given, inputs)
    try:
        for each in given.column_values(labels):
            for one in each if isinstance(each, list) else [each]:
                _label(opened, one)
    except (ValueError, TypeError) as wrong:
        return {"column": inputs, "image": labels, "why_not": str(wrong)}
    return {
        "column": inputs,
        "image": labels,
        "rows": len(found),
        "sample": [_said(opened, each)[:200] for each in found[:3]],
    }


def rows(opened: Any, given: Data) -> list[tuple[Any, Any]]:
    inputs, labels = _columns(opened, given)
    read = _read(opened, given, inputs)
    found: list[tuple[Any, Any]] = []
    for value, label in zip(read, given.column_values(labels), strict=True):
        if value is None or label is None:
            continue
        if opened.kind == "ForImageClassification":
            what: Any = _picture(value)
        elif opened.kind == "ForTokenClassification":
            what = [str(word) for word in value]
        else:
            what = value
        if isinstance(label, list):
            wanted: Any = [_label(opened, one) for one in label]
        else:
            wanted = _label(opened, label)
        found.append((what, wanted))
    return found


def _encoded(opened: Any, values: list[Any]) -> tuple[dict[str, torch.Tensor], Any]:
    """The inputs as the model reads them, on its device, and the encoding (for words)."""
    first = next(opened.model.parameters())
    if opened.kind == "ForImageClassification":
        pixels = opened.reader(images=values, return_tensors="pt").pixel_values
        return {"pixel_values": pixels.to(first.device, first.dtype)}, None
    if opened.kind == "ForTokenClassification":
        encoded = opened.reader(
            values,
            is_split_into_words=True,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=LONGEST,
        )
    elif isinstance(values[0], tuple):
        encoded = opened.reader(
            [one for one, _ in values],
            [other for _, other in values],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=LONGEST,
        )
    else:
        encoded = opened.reader(
            [str(each) for each in values],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=LONGEST,
        )
    return {key: value.to(first.device) for key, value in encoded.items()}, encoded


def _word_labels(encoded: Any, labels: list[list[int]]) -> torch.Tensor:
    # Each word's label on its first piece; the other pieces and the filling count for nothing.
    found = torch.full(tuple(encoded["input_ids"].shape), -100, dtype=torch.long)
    for row, said in enumerate(labels):
        seen: set[int] = set()
        for at, word in enumerate(encoded.word_ids(row)):
            if word is not None and word not in seen and word < len(said):
                found[row, at] = said[word]
                seen.add(word)
    return found


def loss(opened: Any, batch: list[tuple[Any, Any]], seed: int) -> torch.Tensor:
    inputs, encoded = _encoded(opened, [value for value, _ in batch])
    first = next(opened.model.parameters())
    if opened.kind == "ForTokenClassification":
        labels = _word_labels(encoded, [label for _, label in batch])
    elif opened.model.config.num_labels == 1:
        labels = torch.tensor([[label] for _, label in batch], dtype=torch.float32)
    else:
        labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    return opened.model(**inputs, labels=labels.to(first.device)).loss


def measure(opened: Any, held_back: list[tuple[Any, Any]]) -> float:
    total = 0.0
    for start in range(0, len(held_back), MEASURED_AT_ONCE):
        piece = held_back[start : start + MEASURED_AT_ONCE]
        total += float(loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def _said(opened: Any, value: Any) -> str:
    if opened.kind == "ForImageClassification":
        return "a picture of the data"
    if isinstance(value, tuple):
        return f"{value[0]} | {value[1]}"
    if isinstance(value, list):
        return " ".join(str(word) for word in value)
    return str(value)


def _value(opened: Any, given: object) -> Any:
    # A row of the data is what it classifies and its label; a test's text is a text (two on
    # two lines for a pair, the words of a text split at its spaces).
    if not isinstance(given, str):
        row: tuple[Any, Any] = given  # type: ignore[assignment]
        return row[0]
    if opened.kind == "ForImageClassification":
        raise ValueError(
            "A picture classifier's test input is a picture of the data: name it by `row`."
        )
    if opened.kind == "ForTokenClassification":
        return given.split()
    one, cut, other = given.partition("\n")
    return (one, other) if cut else given


def _name(opened: Any, at: int) -> str:
    return str(opened.model.config.id2label.get(at, at))


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each input: its label and how sure the model is; a score; or each word's label.
    values = [_value(opened, each) for each in inputs]
    if not values:
        return []
    found: list[dict[str, object]] = []
    for value in values:
        model_inputs, encoded = _encoded(opened, [value])
        logits = opened.model(**model_inputs).logits.float()[0]
        if opened.kind == "ForTokenClassification":
            picked = logits.argmax(-1).tolist()
            labelled: dict[int, str] = {}
            for at, word in enumerate(encoded.word_ids(0)):
                if word is not None and word not in labelled:
                    labelled[word] = _name(opened, int(picked[at]))
            said = " ".join(f"{word}/{labelled.get(at, '?')}" for at, word in enumerate(value))
        elif opened.model.config.num_labels == 1:
            said = f"score {float(logits[0]):.3f}"
        else:
            sure = torch.softmax(logits, -1)
            at = int(sure.argmax())
            said = f"{_name(opened, at)} ({float(sure[at]):.2f})"
        found.append({"input": _said(opened, value), "output": said})
    return found
