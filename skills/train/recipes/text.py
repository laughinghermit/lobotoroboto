"""The general example for models of text (Hugging Face's Natural Language Processing): any
model of words that LoRA can fine-tune, by the kind the library's own lists name it.

Kinds, each its own part below, chosen in this order by the class the model's configuration
names (as the library's lists of its classes have it), or else by its type:

- `answers`: a model that answers a question by pointing to the words of a passage that
  answer it (extractive question answering).
- `classifier`: a classifier of texts, of each word of a text, or a pair's score (a search
  reranker); a zero-shot classifier is one of a pair of texts (a premise and a hypothesis).
- `text_to_text`: an encoder and a decoder that turn one text into another (translation,
  summarizing).
- `fill_mask`: a model that fills in a missing word, taught a text's words by guessing those
  hidden from it.
- `embedding`: an encoder of sentences (sentence-transformers' files, or the library's bare
  encoder), taught that each pair of sentences means the same.
- `language`: everything else that writes text from the text before it, opened by the
  engine's own opener for language models (quantized, mixtures of experts, hybrids, a model's
  own code, the language model inside one that also reads pictures or sound).

A model of another type is refused in a sentence that names the example that trains it. Copy
it, keep the part of your model's kind, and change what your model needs.
"""

from __future__ import annotations

import inspect
import json
import types
from collections.abc import Sequence
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    GenerationConfig,
)
from transformers.models.auto import modeling_auto

from lobotoroboto_engine.recipe import Data, Model, language_targets, open_language_model

# The seed of the held-back rows where a kind has no measure of its own, as the engine's.
HELD_SEED = 1_000_000
# The kind of a model handed as its part opened it, not wrapped by this example's `open`.
UNWRAPPED: str | None = "language"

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


# Where an encoder of sentences says it is one (sentence-transformers' files).
SENTENCE_FILES = ("modules.json", "config_sentence_transformers.json", "sentence_bert_config.json")


def _kind_of(model: Model) -> str:  # noqa: PLR0911  (one answer for each kind)
    group, config = _group_of(model)
    if group not in ("text", "multimodal"):
        raise _not_ours(group, "text")
    classes = _classes(config)
    if _in(classes, "MODEL_FOR_TABLE_QUESTION_ANSWERING_MAPPING_NAMES"):
        raise ValueError(
            f"This model names {', '.join(classes)}: it answers a question about a table, and "
            "its tokenizer reads a table through pandas, which the engine does not carry. Write "
            "its recipe in your own GPU job, with pandas installed there."
        )
    if _in(classes, "MODEL_FOR_DOCUMENT_QUESTION_ANSWERING_MAPPING_NAMES"):
        raise ValueError(
            f"This model names {', '.join(classes)}: it answers a question about a page, given "
            "each word's box on the page as a reader of print (OCR) finds it, which no part of "
            "the text example makes. Write its recipe with the boxes in its data."
        )
    if _in(classes, "MODEL_FOR_QUESTION_ANSWERING_MAPPING_NAMES") or any(
        name.endswith("ForQuestionAnswering") for name in classes
    ):
        return "answers"
    if _in(
        classes,
        "MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES",
        "MODEL_FOR_TOKEN_CLASSIFICATION_MAPPING_NAMES",
    ) or any(
        name.endswith(("ForSequenceClassification", "ForTokenClassification")) for name in classes
    ):
        return "classifier"
    if group == "text" and (
        _in(classes, "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES")
        or getattr(config, "is_encoder_decoder", False) is True
    ):
        return "text_to_text"
    fills = _in(classes, "MODEL_FOR_MASKED_LM_MAPPING_NAMES") or any(
        name.endswith("ForMaskedLM") for name in classes
    )
    if fills and not _in(classes, "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES"):
        return "fill_mask"
    if any((model.folder / name).is_file() for name in SENTENCE_FILES):
        return "embedding"
    writes = _in(
        classes,
        "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES",
        "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES",
        "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES",
    )
    if not writes and _in(classes, "MODEL_MAPPING_NAMES"):
        return "embedding"
    return "language"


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


def peft(opened: Any) -> dict[str, object]:
    # How an adapter kept beside the model is written in PEFT's layout: a language model the
    # engine opened writes on (CAUSAL_LM), a model of two halves turns one text into another.
    if getattr(opened, "family", "recipe") != "recipe":
        return {"task": "CAUSAL_LM"}
    module: Any = getattr(opened, "model", None)
    turns = {str(each) for each in _listed("MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES").values()}
    return {"task": "SEQ_2_SEQ_LM"} if type(module).__name__ in turns else {}


# ---------------------------------------------------------------------------------------
# The kind `answers`.
#
# A model that answers a question by pointing to the words of a passage that answer it
# (extractive question answering, as SQuAD asks it), its head as its files have it
# (`AutoModelForQuestionAnswering`), by the model's own loss given where the answer starts
# and ends. The data: `question`, `context` and `answers` (`{"text": [...],
# "answer_start": [...]}`, as SQuAD keeps them), or name the question and the passage as
# `column` (`question,context`) and the answers as `inputs`. A row whose answer is not in
# its passage is left out, and the look says how many. A test's text is the question, a
# line break, and the passage.


ANSWERS_MEASURED_AT_ONCE = 8
ANSWERS_LONGEST = 384

# A question, its passage, and where its answer starts and ends among the passage's letters.
AnswersRow = tuple[str, str, int, int]


def answers_open(model: Model) -> Any:
    found, info = AutoModelForQuestionAnswering.from_pretrained(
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
            "random numbers that could not be kept. Start from a model trained to answer."
        )
    if model.device_map is None:
        found.to(model.device)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    if not getattr(words, "is_fast", False):
        raise ValueError(
            "This model's tokenizer cannot say where each of its pieces sits in the passage, so "
            "no answer can be pointed to: write its recipe to find the answer's pieces."
        )
    return types.SimpleNamespace(model=found, words=words)


def answers_trainable(opened: Any) -> Any:
    return opened.model


def _answers_columns(given: Data) -> tuple[str, str, str]:
    asked, _, passage = (given.column or "question,context").partition(",")
    return asked, passage or "context", given.image or "answers"


def _answers_rows(given: Data) -> tuple[list[AnswersRow], int]:
    asked, passage, answers = _answers_columns(given)
    found: list[AnswersRow] = []
    left_out = 0
    for question, context, answer in zip(
        given.column_values(asked),
        given.column_values(passage),
        given.column_values(answers),
        strict=True,
    ):
        said: Any = answer if isinstance(answer, dict) else {}
        texts, starts = list(said.get("text") or []), list(said.get("answer_start") or [])
        if not (isinstance(question, str) and isinstance(context, str) and texts and starts):
            left_out += 1
            continue
        start = int(starts[0])
        end = start + len(str(texts[0]))
        if context[start:end] != texts[0]:
            left_out += 1
            continue
        found.append((question, context, start, end))
    return found, left_out


def answers_describe(opened: Any, given: Data) -> dict[str, object]:
    asked, passage, answers = _answers_columns(given)
    column = f"{asked},{passage}"
    try:
        found, left_out = _answers_rows(given)
    except Exception:
        return {
            "column": column,
            "image": answers,
            "why_not": (
                f"The data has no columns {asked}, {passage} and {answers}: name the question and "
                "its passage as `column` (`question,context`) and the answers as `inputs`."
            ),
        }
    if not found:
        return {"column": column, "image": answers, "why_not": "No row's answer is in its passage."}
    sample = [f"{q[:80]} → {c[s:e][:80]}" for q, c, s, e in found[:3]]
    if left_out:
        sample[0] = (
            f"{left_out} rows whose answer is not in their passage were left out. {sample[0]}"
        )
    return {"column": column, "image": answers, "rows": len(found), "sample": sample}


def answers_rows(opened: Any, given: Data) -> list[AnswersRow]:
    return _answers_rows(given)[0]


def _answers_encoded(opened: Any, batch: list[AnswersRow]) -> tuple[dict[str, torch.Tensor], Any]:
    encoded = opened.words(
        [question for question, _, _, _ in batch],
        [context for _, context, _, _ in batch],
        truncation="only_second",
        max_length=ANSWERS_LONGEST,
        padding=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping")
    first = next(opened.model.parameters())
    return {key: value.to(first.device) for key, value in encoded.items()}, (encoded, offsets)


def _answers_places(
    encoded: Any, offsets: torch.Tensor, batch: list[AnswersRow]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where each answer starts and ends among the pieces of its passage; at the first piece
    (the model's own "no answer") where the passage was cut before it."""
    starts, ends = [], []
    for row, (_, _, start, end) in enumerate(batch):
        kinds = encoded.sequence_ids(row)
        found_start = found_end = 0
        for at, (one, other) in enumerate(offsets[row].tolist()):
            if kinds[at] != 1:
                continue
            if one <= start < other and found_start == 0:
                found_start = at
            if one < end <= other:
                found_end = at
        if found_end < found_start:
            found_start = found_end = 0
        starts.append(found_start)
        ends.append(found_end)
    return torch.tensor(starts), torch.tensor(ends)


def answers_loss(opened: Any, batch: list[AnswersRow], seed: int) -> torch.Tensor:
    handed, (encoded, offsets) = _answers_encoded(opened, batch)
    starts, ends = _answers_places(encoded, offsets, batch)
    first = next(opened.model.parameters())
    return opened.model(
        **handed, start_positions=starts.to(first.device), end_positions=ends.to(first.device)
    ).loss


def answers_measure(opened: Any, held_back: list[AnswersRow]) -> float:
    total = 0.0
    for start in range(0, len(held_back), ANSWERS_MEASURED_AT_ONCE):
        piece = held_back[start : start + ANSWERS_MEASURED_AT_ONCE]
        total += float(answers_loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def answers_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each question, the words of its passage the model points to.
    found: list[dict[str, object]] = []
    for each in inputs:
        if isinstance(each, str):
            question, _, context = each.partition("\n")
            row: AnswersRow = (question, context, 0, 0)
        else:
            row = each  # type: ignore[assignment]
        handed, (encoded, offsets) = _answers_encoded(opened, [row])
        made = opened.model(**handed)
        kinds = encoded.sequence_ids(0)
        inside = torch.tensor([kind == 1 for kind in kinds])
        start_logits = made.start_logits[0].float().cpu().masked_fill(~inside, -1e9)
        start = int(start_logits.argmax())
        end_logits = made.end_logits[0].float().cpu().masked_fill(~inside, -1e9)
        end_logits[:start] = -1e9
        end = int(end_logits.argmax())
        one, other = int(offsets[0][start][0]), int(offsets[0][end][1])
        answer = row[1][one:other].strip() or "(no answer)"
        found.append({"input": f"{row[0]} | {row[1][:200]}", "output": answer})
    return found


# ---------------------------------------------------------------------------------------
# The kind `classifier`.
#
# A classifier of texts: a label on a text, on each word of a text, or a pair's score (a
# search reranker).


# The kinds, by the end of the class the model's configuration names, with the Auto class
# that opens each, the library's own list of the classes it opens, and the names its columns
# usually have. A sound's comes first: its classes' names may end as a text's do.
CLASSIFIER_KINDS: dict[str, tuple[Any, Any, tuple[str, ...]]] = {
    "ForSequenceClassification": (
        AutoModelForSequenceClassification,
        modeling_auto.MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES,
        ("text", "sentence", "query,passage", "query,document", "sentence1,sentence2"),
    ),
    "ForTokenClassification": (
        AutoModelForTokenClassification,
        modeling_auto.MODEL_FOR_TOKEN_CLASSIFICATION_MAPPING_NAMES,
        ("tokens", "words"),
    ),
}
CLASSIFIER_LABELS = ("label", "labels", "ner_tags", "tags", "score")
# How many rows the held-back score is measured on at once.
CLASSIFIER_MEASURED_AT_ONCE = 8
CLASSIFIER_LONGEST = 256


def _classifier_kind(classes: list[str]) -> str | None:
    for name in classes:
        for kind, (_, listed, _) in CLASSIFIER_KINDS.items():
            if name in set(listed.values()):
                return kind
    return next((end for name in classes for end in CLASSIFIER_KINDS if name.endswith(end)), None)


def classifier_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    classes = [str(each) for each in getattr(config, "architectures", None) or []]
    kind = _classifier_kind(classes)
    if kind is None:
        raise ValueError(
            f"This model names {', '.join(classes) or 'no class'} in its configuration, and no "
            "classifier: the text example's classifier trains a model whose files hold its head."
        )
    found, info = CLASSIFIER_KINDS[kind][0].from_pretrained(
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
    reader: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(
        model=found,
        reader=reader,
        kind=kind,
        takes=set(inspect.signature(found.forward).parameters),
    )


def classifier_trainable(opened: Any) -> Any:
    return opened.model


def _classifier_has(given: Data, name: str) -> bool:
    try:
        given.column_values(name)
    except Exception:
        return False
    return True


def _classifier_columns(opened: Any, given: Data) -> tuple[str, str]:
    inputs = given.column or next(
        (
            name
            for name in CLASSIFIER_KINDS[opened.kind][2]
            if all(_classifier_has(given, each) for each in name.split(","))
        ),
        CLASSIFIER_KINDS[opened.kind][2][0],
    )
    labels = given.image or next(
        (name for name in CLASSIFIER_LABELS if _classifier_has(given, name)), CLASSIFIER_LABELS[0]
    )
    return inputs, labels


def _classifier_label(opened: Any, value: Any) -> Any:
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


def _classifier_read(opened: Any, given: Data, inputs: str) -> list[Any]:
    names = inputs.split(",")
    if len(names) == 2:
        return [
            (str(one), str(other))
            for one, other in zip(
                given.column_values(names[0]), given.column_values(names[1]), strict=True
            )
        ]
    return given.column_values(inputs)


def classifier_describe(opened: Any, given: Data) -> dict[str, object]:
    inputs, labels = _classifier_columns(opened, given)
    found = _classifier_read(opened, given, inputs)
    try:
        for each in given.column_values(labels):
            for one in each if isinstance(each, list) else [each]:
                if one is not None:
                    _classifier_label(opened, one)
    except (ValueError, TypeError) as wrong:
        return {"column": inputs, "image": labels, "why_not": str(wrong)}
    return {
        "column": inputs,
        "image": labels,
        "rows": len(found),
        "sample": [_classifier_said(opened, each)[:200] for each in found[:3]],
    }


def classifier_rows(opened: Any, given: Data) -> list[tuple[Any, Any]]:
    inputs, labels = _classifier_columns(opened, given)
    read = _classifier_read(opened, given, inputs)
    found: list[tuple[Any, Any]] = []
    for value, label in zip(read, given.column_values(labels), strict=True):
        if value is None or label is None:
            continue
        if opened.kind == "ForTokenClassification":
            what: Any = [str(word) for word in value]
        else:
            what = value
        if isinstance(label, list):
            wanted: Any = [_classifier_label(opened, one) for one in label]
        else:
            wanted = _classifier_label(opened, label)
        found.append((what, wanted))
    return found


def _classifier_encoded(opened: Any, values: list[Any]) -> tuple[dict[str, torch.Tensor], Any]:
    """The inputs as the model reads them, on its device, and the encoding (for words)."""
    first = next(opened.model.parameters())
    if opened.kind == "ForTokenClassification":
        encoded = opened.reader(
            values,
            is_split_into_words=True,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=CLASSIFIER_LONGEST,
        )
    elif isinstance(values[0], tuple):
        encoded = opened.reader(
            [one for one, _ in values],
            [other for _, other in values],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=CLASSIFIER_LONGEST,
        )
    else:
        encoded = opened.reader(
            [str(each) for each in values],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=CLASSIFIER_LONGEST,
        )
    return {key: value.to(first.device) for key, value in encoded.items()}, encoded


def _classifier_word_labels(encoded: Any, labels: list[list[int]]) -> torch.Tensor:
    # Each word's label on its first piece; the other pieces and the filling count for nothing.
    found = torch.full(tuple(encoded["input_ids"].shape), -100, dtype=torch.long)
    for row, said in enumerate(labels):
        seen: set[int] = set()
        for at, word in enumerate(encoded.word_ids(row)):
            if word is not None and word not in seen and word < len(said):
                found[row, at] = said[word]
                seen.add(word)
    return found


def classifier_loss(opened: Any, batch: list[tuple[Any, Any]], seed: int) -> torch.Tensor:
    inputs, encoded = _classifier_encoded(opened, [value for value, _ in batch])
    first = next(opened.model.parameters())
    if opened.kind == "ForTokenClassification":
        labels = _classifier_word_labels(encoded, [label for _, label in batch])
    elif opened.model.config.num_labels == 1:
        labels = torch.tensor([[label] for _, label in batch], dtype=torch.float32)
    else:
        labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    return opened.model(**inputs, labels=labels.to(first.device)).loss


def classifier_measure(opened: Any, held_back: list[tuple[Any, Any]]) -> float:
    total = 0.0
    for start in range(0, len(held_back), CLASSIFIER_MEASURED_AT_ONCE):
        piece = held_back[start : start + CLASSIFIER_MEASURED_AT_ONCE]
        total += float(classifier_loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def _classifier_said(opened: Any, value: Any) -> str:
    if isinstance(value, tuple):
        return f"{value[0]} | {value[1]}"
    if isinstance(value, list):
        return " ".join(str(word) for word in value)
    return str(value)


def _classifier_value(opened: Any, given: object) -> Any:
    # A row of the data is what it classifies and its label; a test's text is a text (two on
    # two lines for a pair, the words of a text split at its spaces).
    if not isinstance(given, str):
        row: tuple[Any, Any] = given  # type: ignore[assignment]
        return row[0]
    if opened.kind == "ForTokenClassification":
        return given.split()
    one, cut, other = given.partition("\n")
    return (one, other) if cut else given


def _classifier_name(opened: Any, at: int) -> str:
    return str(opened.model.config.id2label.get(at, at))


def classifier_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each input: its label and how sure the model is; a score; or each word's label.
    values = [_classifier_value(opened, each) for each in inputs]
    if not values:
        return []
    found: list[dict[str, object]] = []
    for value in values:
        model_inputs, encoded = _classifier_encoded(opened, [value])
        logits = opened.model(**model_inputs).logits.float()[0]
        if opened.kind == "ForTokenClassification":
            picked = logits.argmax(-1).tolist()
            labelled: dict[int, str] = {}
            for at, word in enumerate(encoded.word_ids(0)):
                if word is not None and word not in labelled:
                    labelled[word] = _classifier_name(opened, int(picked[at]))
            said = " ".join(f"{word}/{labelled.get(at, '?')}" for at, word in enumerate(value))
        elif opened.model.config.num_labels == 1:
            said = f"score {float(logits[0]):.3f}"
        else:
            sure = torch.softmax(logits, -1)
            at = int(sure.argmax())
            said = f"{_classifier_name(opened, at)} ({float(sure[at]):.2f})"
        found.append({"input": _classifier_said(opened, value), "output": said})
    return found


# ---------------------------------------------------------------------------------------
# The kind `text_to_text`.
#
# A recipe for a model that turns one text into another: translation, summarizing, and any
# other text to text (T5, BART, mT5, Marian, NLLB and their like: a model of two halves,
# an encoder that reads the text and a decoder that writes the new one). It opens the
# model with transformers' own class for text to text (`AutoModelForSeq2SeqLM`), as its
# configuration names it, with its tokenizer. The loss is the model's own, given the text
# it should write as `labels`; every linear layer is trained. Where the tokenizer names a
# language to write in (`tgt_lang`, as NLLB's and mBART's do), the text written begins in
# it. The data: `column` names the text to turn and `inputs` the text it should become.
# Left unnamed, they are found among the usual names (`document,summary`,
# `article,highlights`, `source,target`, `input,output` and the like), or in a column of
# both languages (a translation data set's `translation`, its first language turned into
# its second). Name a language of such a column with a dot: `translation.en` and
# `translation.de`. A row with an empty text is left out, and the look says how many were.
# A prefix a model expects (T5's `summarize: `) is part of the text: write it into `rows`
# where the data has none. Copy it and change what your model needs.


# The usual names of the two columns, the text to turn and what it should become.
TEXT_TO_TEXT_PAIRS = (
    ("document", "summary"),
    ("article", "highlights"),
    ("dialogue", "summary"),
    ("text", "summary"),
    ("source", "target"),
    ("src", "tgt"),
    ("input", "output"),
    ("input", "target"),
    ("inputs", "targets"),
    ("text", "target"),
)
# A column that holds both languages, one key each.
TEXT_TO_TEXT_BOTH = ("translation",)
# How many rows the held-back score is measured on at once, the longest text read, and how
# many words a text is written out to, before and after.
TEXT_TO_TEXT_MEASURED_AT_ONCE = 8
TEXT_TO_TEXT_LONGEST = 256
TEXT_TO_TEXT_WRITTEN = 48

TextToTextRow = tuple[str, str]


def text_to_text_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    try:
        found: Any = AutoModelForSeq2SeqLM.from_pretrained(
            model.folder,
            use_safetensors=True,
            local_files_only=True,
            device_map=model.device_map,
        )
    except ValueError as wrong:
        named = ", ".join(getattr(config, "architectures", None) or []) or "no class"
        raise ValueError(
            f"This model names {named}, which transformers does not open as a model that turns "
            "one text into another (an encoder and a decoder). A model that writes on from the "
            "text before it is the text example's kind language."
        ) from wrong
    if model.device_map is None:
        found.to(model.device)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(model=found, words=words)


def text_to_text_trainable(opened: Any) -> Any:
    return opened.model


def _text_to_text_has(given: Data, name: str) -> bool:
    try:
        given.column_values(name.split(".", maxsplit=1)[0])
    except Exception:
        return False
    return True


def _text_to_text_both_keys(given: Data, name: str) -> list[str]:
    values = given.column_values(name)
    first = next((each for each in values if isinstance(each, dict)), None)
    return [str(key) for key in first] if first else []


def _text_to_text_columns(given: Data) -> tuple[str, str]:
    if given.column and given.image:
        return given.column, given.image
    if given.column and "." in given.column and not given.image:
        # One language of a column of both: the other is what it becomes.
        name, _, language = given.column.partition(".")
        other = next((key for key in _text_to_text_both_keys(given, name) if key != language), "")
        return given.column, f"{name}.{other}"
    for source, target in TEXT_TO_TEXT_PAIRS:
        if _text_to_text_has(given, source) and _text_to_text_has(given, target):
            return given.column or source, given.image or target
    for name in TEXT_TO_TEXT_BOTH:
        if _text_to_text_has(given, name):
            keys = _text_to_text_both_keys(given, name)
            if len(keys) >= 2:
                return f"{name}.{keys[0]}", f"{name}.{keys[1]}"
    return given.column or TEXT_TO_TEXT_PAIRS[0][0], given.image or TEXT_TO_TEXT_PAIRS[0][1]


def _text_to_text_read(given: Data, name: str) -> list[object]:
    # A column by its name; or, where no column has that name, one language of a column of
    # both (`translation.en`).
    try:
        return given.column_values(name)
    except Exception:
        if "." not in name:
            raise
    column, _, key = name.partition(".")
    return [
        each.get(key) if isinstance(each, dict) else None for each in given.column_values(column)
    ]


def _text_to_text_pairs(given: Data) -> tuple[list[TextToTextRow], int]:
    source, target = _text_to_text_columns(given)
    found: list[TextToTextRow] = []
    left_out = 0
    for one, other in zip(
        _text_to_text_read(given, source), _text_to_text_read(given, target), strict=True
    ):
        if not isinstance(one, str) or not isinstance(other, str) or not one or not other:
            left_out += 1
            continue
        found.append((one, other))
    return found, left_out


def text_to_text_describe(opened: Any, given: Data) -> dict[str, object]:
    source, target = _text_to_text_columns(given)
    try:
        found, left_out = _text_to_text_pairs(given)
    except Exception:
        return {
            "column": source,
            "image": target,
            "why_not": (
                f"The data has no columns {source} and {target}: name the text to turn as "
                "`column` and what it should become as `inputs`."
            ),
        }
    if not found:
        return {
            "column": source,
            "image": target,
            "why_not": f"Every row of {source} and {target} has an empty text: choose other data.",
        }
    sample = [f"{one[:120]} → {other[:80]}" for one, other in found[:3]]
    if left_out:
        sample[0] = f"{left_out} rows with an empty text were left out. {sample[0]}"
    return {"column": source, "image": target, "rows": len(found), "sample": sample}


def text_to_text_rows(opened: Any, given: Data) -> list[TextToTextRow]:
    return _text_to_text_pairs(given)[0]


def _text_to_text_encoded(opened: Any, batch: list[TextToTextRow]) -> dict[str, torch.Tensor]:
    first = next(opened.model.parameters())
    encoded = opened.words(
        [one for one, _ in batch],
        text_target=[other for _, other in batch],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=TEXT_TO_TEXT_LONGEST,
    )
    handed = {key: value.to(first.device) for key, value in encoded.items()}
    # The filling of the text it should write counts for nothing.
    handed["labels"] = handed["labels"].masked_fill(
        handed["labels"] == opened.words.pad_token_id, -100
    )
    return handed


def text_to_text_loss(opened: Any, batch: list[TextToTextRow], seed: int) -> torch.Tensor:
    return opened.model(**_text_to_text_encoded(opened, batch)).loss


def text_to_text_measure(opened: Any, held_back: list[TextToTextRow]) -> float:
    total = 0.0
    for start in range(0, len(held_back), TEXT_TO_TEXT_MEASURED_AT_ONCE):
        piece = held_back[start : start + TEXT_TO_TEXT_MEASURED_AT_ONCE]
        total += float(text_to_text_loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def _text_to_text_written(opened: Any, texts: list[str]) -> list[str]:
    """What the model writes for each text: the likeliest word each time."""
    first = next(opened.model.parameters())
    encoded = opened.words(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=TEXT_TO_TEXT_LONGEST
    )
    more: dict[str, Any] = {}
    language = getattr(opened.words, "tgt_lang", None)
    if isinstance(language, str):
        more["forced_bos_token_id"] = opened.words.convert_tokens_to_ids(language)
    made = opened.model.generate(
        **{key: value.to(first.device) for key, value in encoded.items()},
        max_new_tokens=TEXT_TO_TEXT_WRITTEN,
        do_sample=False,
        num_beams=1,
        **more,
    )
    return [str(each).strip() for each in opened.words.batch_decode(made, skip_special_tokens=True)]


def text_to_text_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each input, what the model writes of it: a row's text to turn, or a test's text.
    texts = [each if isinstance(each, str) else each[0] for each in inputs]  # type: ignore[index]
    if not texts:
        return []
    return [
        {"input": text, "output": written}
        for text, written in zip(
            texts, _text_to_text_written(opened, [str(t) for t in texts]), strict=True
        )
    ]


# ---------------------------------------------------------------------------------------
# The kind `fill_mask`.
#
# A recipe for a model that fills in a missing word (BERT, RoBERTa, ModernBERT, DeBERTa
# and their like, with the head that guesses a hidden word): it learns the words of a data
# set's texts by masked language modelling, as these models were first trained. It opens
# the model with transformers' own class for it (`AutoModelForMaskedLM`), its head as its
# files have it, with its tokenizer, which must have a mask token. At each step some of
# each text's words are hidden, drawn from the step's seed: of those, most are replaced by
# the mask token, some by another word and some left as they are, as the library's own
# collator for this does; the loss is the model's own, on the hidden words alone. Every
# linear layer is trained, its head among them. The data: `column` names the texts (left
# unnamed: `text`, or the first column of text). An empty text is left out, and the look
# says how many were. A test's text says where the word is missing with the model's mask
# token (`[MASK]` or `<mask>`, either is read as the model's own); a text with none has
# its last word hidden. Before and after, it says the words the model puts there, each
# with how likely it finds it. A model with no such head in its files is not trained here:
# a head made afresh would be random numbers that could not be kept. Copy it and change
# what your model needs.


# How much of a text is hidden, and of that how much is the mask token and how much another
# word (the rest is left as it is), as the library's collator for masked words has it.
FILL_MASK_HIDDEN = 0.15
FILL_MASK_MASKED = 0.8
FILL_MASK_SWAPPED = 0.1
# How many rows the held-back score is measured on at once, and its seed; the longest text
# read; how many words are said for a missing one.
FILL_MASK_MEASURED_AT_ONCE = 8
FILL_MASK_HELD_SEED = 1_000_000
FILL_MASK_LONGEST = 256
FILL_MASK_GUESSES = 3
# How a person may write where a word is missing, read as the model's own mask token.
FILL_MASK_WRITTEN_MASKS = ("[MASK]", "<mask>")


def fill_mask_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    try:
        found, info = AutoModelForMaskedLM.from_pretrained(
            model.folder,
            use_safetensors=True,
            local_files_only=True,
            device_map=model.device_map,
            output_loading_info=True,
        )
    except ValueError as wrong:
        named = ", ".join(getattr(config, "architectures", None) or []) or "no class"
        raise ValueError(
            f"This model names {named}, which transformers does not open as a model that fills "
            "in a missing word."
        ) from wrong
    missing = [str(each) for each in info.get("missing_keys", [])]
    if missing:
        raise ValueError(
            f"This model's files do not hold {missing[0]}: its head for filling in a missing "
            "word would be made afresh of random numbers that could not be kept. Start from a "
            "model trained to fill in words."
        )
    if model.device_map is None:
        found.to(model.device)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    if words.pad_token is None:
        words.pad_token = words.eos_token or words.unk_token
    return types.SimpleNamespace(model=found, words=words)


def fill_mask_trainable(opened: Any) -> Any:
    return opened.model


def _fill_mask_why_not(opened: Any) -> str | None:
    if opened.words.mask_token_id is None:
        return (
            "This model's tokenizer has no mask token, so no word can be hidden for it to "
            "guess: it is not a model that fills in words. A model that writes on from the "
            "text before it is the text example's kind language."
        )
    return None


def _fill_mask_texts(given: Data) -> tuple[str, list[str], int]:
    name, texts = given.texts()
    kept = [text for text in texts if text and text.strip()]
    return name, kept, len(texts) - len(kept)


def fill_mask_describe(opened: Any, given: Data) -> dict[str, object]:
    name, texts, left_out = _fill_mask_texts(given)
    why = _fill_mask_why_not(opened)
    if why is not None:
        return {"column": name, "why_not": why}
    if not texts:
        return {"column": name, "why_not": f"Every row of {name} is empty: choose other data."}
    sample = [text[:200] for text in texts[:3]]
    if left_out:
        sample[0] = f"{left_out} empty rows were left out. {sample[0]}"
    return {"column": name, "rows": len(texts), "sample": sample}


def fill_mask_rows(opened: Any, given: Data) -> list[str]:
    why = _fill_mask_why_not(opened)
    if why is not None:
        raise ValueError(why)
    return _fill_mask_texts(given)[1]


def _fill_mask_hidden(opened: Any, texts: list[str], seed: int) -> dict[str, torch.Tensor]:
    """The texts with some words hidden, drawn from the seed, and what each hidden one was;
    every other place counts for nothing (-100)."""
    words = opened.words
    encoded = words(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=FILL_MASK_LONGEST,
        return_special_tokens_mask=True,
    )
    ids = encoded["input_ids"]
    plain = (encoded.pop("special_tokens_mask") == 0) & (encoded["attention_mask"] == 1)
    generator = torch.Generator().manual_seed(seed)
    chosen = (torch.rand(tuple(ids.shape), generator=generator) < FILL_MASK_HIDDEN) & plain
    # At least one word of every text is hidden, so that each row counts.
    for row in range(ids.shape[0]):
        if not bool(chosen[row].any()) and bool(plain[row].any()):
            places = plain[row].nonzero().flatten()
            pick = int(torch.randint(len(places), (), generator=generator))
            chosen[row, places[pick]] = True
    labels = ids.masked_fill(~chosen, -100)
    drawn = torch.rand(tuple(ids.shape), generator=generator)
    masked = chosen & (drawn < FILL_MASK_MASKED)
    swapped = chosen & (drawn >= FILL_MASK_MASKED) & (drawn < FILL_MASK_MASKED + FILL_MASK_SWAPPED)
    others = torch.randint(len(words), tuple(ids.shape), generator=generator)
    ids = torch.where(masked, torch.full_like(ids, words.mask_token_id), ids)
    ids = torch.where(swapped, others, ids)
    first = next(opened.model.parameters())
    handed = {**encoded, "input_ids": ids, "labels": labels}
    return {key: value.to(first.device) for key, value in handed.items()}


def fill_mask_loss(opened: Any, batch: list[str], seed: int) -> torch.Tensor:
    return opened.model(**_fill_mask_hidden(opened, batch, seed)).loss


def fill_mask_measure(opened: Any, held_back: list[str]) -> float:
    total = 0.0
    for start in range(0, len(held_back), FILL_MASK_MEASURED_AT_ONCE):
        piece = held_back[start : start + FILL_MASK_MEASURED_AT_ONCE]
        total += float(fill_mask_loss(opened, piece, FILL_MASK_HELD_SEED + start)) * len(piece)
    return total / len(held_back)


def _fill_mask_masked(opened: Any, text: str) -> str:
    """The text with its missing word as the model's mask token: where it says one, or else
    in place of its last word."""
    mask = opened.words.mask_token
    for written in FILL_MASK_WRITTEN_MASKS:
        text = text.replace(written, mask)
    if mask in text:
        return text
    head, _, last = text.rstrip().rpartition(" ")
    end = last[len(last.rstrip(".!?,;:")) :]
    return f"{head} {mask}{end}" if head else f"{mask}{end}"


def _fill_mask_guessed(opened: Any, text: str) -> str:
    words = opened.words
    first = next(opened.model.parameters())
    encoded = words(text, return_tensors="pt", truncation=True, max_length=FILL_MASK_LONGEST)
    places = (encoded["input_ids"][0] == words.mask_token_id).nonzero().flatten().tolist()
    logits = opened.model(**{k: v.to(first.device) for k, v in encoded.items()}).logits[0]
    said: list[str] = []
    for place in places:
        sure = torch.softmax(logits[place].float(), -1)
        top = torch.topk(sure, FILL_MASK_GUESSES)
        guesses = [
            f"{words.decode([int(at)]).strip()} ({float(chance):.2f})"
            for chance, at in zip(top.values, top.indices, strict=True)
        ]
        said.append(", ".join(guesses))
    return " | ".join(said)


def fill_mask_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each text, the words the model puts where one is missing, each with how likely.
    found: list[dict[str, object]] = []
    for each in inputs:
        text = _fill_mask_masked(opened, str(each))
        found.append({"input": text, "output": _fill_mask_guessed(opened, text)})
    return found


# ---------------------------------------------------------------------------------------
# The kind `embedding`.
#
# A recipe for a text-embedding model (BERT and its like): it learns that each pair of a
# data set's sentences means the same, by contrast with the other pairs of its batch. It
# opens the encoder with transformers' own classes, takes the mean of its last layer as a
# sentence's embedding, and trains every linear layer with the in-batch contrastive loss
# that sentence-transformers calls MultipleNegativesRankingLoss. The held-back pairs are
# scored all together, each against all the others. Copy it and change what your model
# needs.


# How sharp the contrast is, as sentence-transformers sets it by default (a scale of 20).
EMBEDDING_SCALE = 20.0

EmbeddingPair = tuple[str, str]


def embedding_open(model: Model) -> Any:
    found: Any = AutoModel.from_pretrained(
        model.folder, use_safetensors=True, local_files_only=True, device_map=model.device_map
    )
    if model.device_map is None:
        found.to(model.device)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(model=found, words=words)


def embedding_trainable(opened: Any) -> Any:
    return opened.model


def _embedding_columns(given: Data) -> tuple[str, str]:
    return given.column or "anchor", given.image or "positive"


def _embedding_readable(given: Data, name: str) -> bool:
    try:
        given.column_values(name)
    except Exception:
        return False
    return True


def embedding_describe(opened: Any, given: Data) -> dict[str, object]:
    first, second = _embedding_columns(given)
    if not (_embedding_readable(given, first) and _embedding_readable(given, second)):
        labelled = any(_embedding_readable(given, name) for name in ("label", "labels", "score"))
        why = (
            "This model's files hold no head of a classifier, only an encoder: the text "
            "example trains a classifier whose files hold its head, and an encoder alone on "
            "pairs that mean the same."
            if labelled
            else f"The data has no columns {first} and {second}: name the two halves of each "
            "pair that means the same as `column` and `inputs`."
        )
        return {"column": first, "image": second, "why_not": why}
    said = given.column_values(first)
    return {
        "column": first,
        "image": second,
        "rows": len(said),
        "sample": tuple(str(s)[:200] for s in said[:3]),
    }


def embedding_rows(opened: Any, given: Data) -> list[EmbeddingPair]:
    first, second = _embedding_columns(given)
    return [
        (str(one), str(other))
        for one, other in zip(given.column_values(first), given.column_values(second), strict=True)
        if one and other
    ]


def embedding_embedded(opened: Any, sentences: Sequence[str]) -> torch.Tensor:
    words = opened.words(list(sentences), return_tensors="pt", padding=True, truncation=True)
    first = next(opened.model.parameters())
    words = {key: value.to(first.device) for key, value in words.items()}
    hidden = opened.model(**words).last_hidden_state
    mask = words["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    mean = (hidden * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(mean.float(), dim=-1)


def embedding_loss(opened: Any, batch: list[EmbeddingPair], seed: int) -> torch.Tensor:
    one = embedding_embedded(opened, [first for first, _ in batch])
    other = embedding_embedded(opened, [second for _, second in batch])
    scores = one @ other.T * EMBEDDING_SCALE
    return torch.nn.functional.cross_entropy(scores, torch.arange(len(batch), device=scores.device))


def embedding_measure(opened: Any, held_back: list[EmbeddingPair]) -> float:
    return float(embedding_loss(opened, held_back, 0))


def _embedding_pair(given: object) -> EmbeddingPair:
    # A row of the data is a pair; a test's text is two sentences, one on each line.
    if isinstance(given, str):
        one, _, other = given.partition("\n")
        return one, other
    pair: EmbeddingPair = given  # type: ignore[assignment]
    return pair


def embedding_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One output for each pair: how alike the model holds its two sentences, from -1 to 1.
    pairs = [_embedding_pair(each) for each in inputs]
    if not pairs:
        return []
    one = embedding_embedded(opened, [first for first, _ in pairs])
    other = embedding_embedded(opened, [second for _, second in pairs])
    alike = (one * other).sum(-1)
    return [
        {"input": f"{first} | {second}", "output": f"alike {float(score):.2f}"}
        for (first, second), score in zip(pairs, alike, strict=True)
    ]


# ---------------------------------------------------------------------------------------
# The kind `language`.
#
# A recipe for a language model: next-token prediction on rows of text. It opens the model
# with the engine's own opener for language models, which reads any language model the
# library opens from safetensors (quantized, mixtures of experts, hybrids, a model's own
# code), and trains the query and value projections of every layer, or every linear layer
# where they are not found. The text is cut into rows of 64 tokens; the loss is the mean
# loss of predicting each next token. Before and after, it goes on from a few held-back
# rows. Copy it and change what your model needs.


# Rows of 64 tokens, at most 200,000 tokens of text in all.
LANGUAGE_ROW = 64
LANGUAGE_MOST_TOKENS = 200_000
# How many rows the held-back loss is measured on at once.
LANGUAGE_MEASURED_AT_ONCE = 8
# How many tokens a row of the data is shown by, and how many the model goes on with.
LANGUAGE_SHOWN_TOKENS = 16
LANGUAGE_GOES_ON = 16


def language_open(model: Model) -> Any:
    # On a GPU it computes in the half precision it is stored in, the adapter in 32 bits;
    # on a computer's processor, in 32 bits.
    return open_language_model(model)


def language_trainable(opened: Any) -> Any:
    return opened


def language_own_targets(opened: Any) -> list[Any]:
    return language_targets(opened)


def language_describe(opened: Any, given: Data) -> dict[str, object]:
    column, texts = given.texts()
    return {"column": column, "rows": len(texts), "sample": [text[:200] for text in texts[:3]]}


def language_rows(opened: Any, given: Data) -> list[list[int]]:
    # Each text on its own, cut into rows of at most 64 tokens; a piece of one token says
    # nothing about what follows what, and is left out.
    _column, texts = given.texts()
    found: list[list[int]] = []
    total = 0
    for text in texts:
        ids = [int(token) for token in opened.tokenizer(text).input_ids]
        for start in range(0, len(ids), LANGUAGE_ROW):
            if total >= LANGUAGE_MOST_TOKENS:
                return found
            piece = ids[start : start + LANGUAGE_ROW]
            if len(piece) >= 2:
                total += len(piece)
                found.append(piece)
    return found


def _language_summed(opened: Any, batch: list[list[int]]) -> tuple[torch.Tensor, int]:
    # The summed loss of predicting each next token of the rows, and how many tokens were
    # predicted: the filling after a row, and its last token, predict nothing.
    longest = max(len(row) for row in batch)
    ids = torch.zeros((len(batch), longest), dtype=torch.long)
    for index, row in enumerate(batch):
        ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
    ids = ids.to(opened.device)
    logits = opened.model(input_ids=ids, inputs_embeds=None, use_cache=False).logits.float()
    predicted = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    picked = predicted.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    counted = torch.zeros_like(picked)
    for index, row in enumerate(batch):
        counted[index, : len(row) - 1] = 1.0
    return -(picked * counted).sum(), int(counted.sum())


def language_loss(opened: Any, batch: list[list[int]], seed: int) -> torch.Tensor:
    summed, counted = _language_summed(opened, batch)
    return summed / counted


def language_measure(opened: Any, held_back: list[list[int]]) -> float:
    summed, counted = 0.0, 0
    for start in range(0, len(held_back), LANGUAGE_MEASURED_AT_ONCE):
        piece, tokens = _language_summed(
            opened, held_back[start : start + LANGUAGE_MEASURED_AT_ONCE]
        )
        summed += float(piece)
        counted += tokens
    return summed / counted


def _language_prompt(opened: Any, given: object) -> str:
    # A test's text as it is; a row of the data by its first sixteen tokens.
    if isinstance(given, str):
        return given
    row: list[int] = list(given)  # type: ignore[call-overload]
    return str(
        opened.tokenizer.decode(row[:LANGUAGE_SHOWN_TOKENS], skip_special_tokens=True)
    ).strip()


def _language_answer(opened: Any, given: object) -> str:
    # A test's text is put to a model that has a chat format as a turn of it; anything else
    # is a beginning to go on from. Sixteen tokens, the likeliest each time.
    prompt = _language_prompt(opened, given)
    if not prompt.strip():
        return ""
    tokenizer = opened.tokenizer
    if isinstance(given, str) and tokenizer.chat_template:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    else:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
    ids = ids.to(opened.device)
    stop = tokenizer.eos_token_id
    stops = [stop] if isinstance(stop, int) else [int(each) for each in stop or []]
    plain = GenerationConfig(
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        max_new_tokens=LANGUAGE_GOES_ON,
        eos_token_id=stops or None,
        pad_token_id=stops[0] if stops else 0,
    )
    made = opened.model.generate(
        inputs=ids, attention_mask=torch.ones_like(ids), generation_config=plain
    )
    said = tokenizer.decode(made[0, ids.shape[1] :], skip_special_tokens=True)
    return str(said).replace("�", "")


def language_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One output for each input, in order.
    return [
        {"input": _language_prompt(opened, each), "output": _language_answer(opened, each)}
        for each in inputs
    ]


# Each kind's own hooks, by its name.
KINDS: dict[str, dict[str, Any]] = {
    "answers": {
        "open": answers_open,
        "trainable": answers_trainable,
        "describe": answers_describe,
        "rows": answers_rows,
        "loss": answers_loss,
        "measure": answers_measure,
        "show": answers_show,
    },
    "classifier": {
        "open": classifier_open,
        "trainable": classifier_trainable,
        "describe": classifier_describe,
        "rows": classifier_rows,
        "loss": classifier_loss,
        "measure": classifier_measure,
        "show": classifier_show,
    },
    "text_to_text": {
        "open": text_to_text_open,
        "trainable": text_to_text_trainable,
        "describe": text_to_text_describe,
        "rows": text_to_text_rows,
        "loss": text_to_text_loss,
        "measure": text_to_text_measure,
        "show": text_to_text_show,
    },
    "fill_mask": {
        "open": fill_mask_open,
        "trainable": fill_mask_trainable,
        "describe": fill_mask_describe,
        "rows": fill_mask_rows,
        "loss": fill_mask_loss,
        "measure": fill_mask_measure,
        "show": fill_mask_show,
    },
    "embedding": {
        "open": embedding_open,
        "trainable": embedding_trainable,
        "describe": embedding_describe,
        "rows": embedding_rows,
        "loss": embedding_loss,
        "measure": embedding_measure,
        "show": embedding_show,
    },
    "language": {
        "open": language_open,
        "trainable": language_trainable,
        "targets": language_own_targets,
        "describe": language_describe,
        "rows": language_rows,
        "loss": language_loss,
        "measure": language_measure,
        "show": language_show,
    },
}
