"""The general example for models that read pictures and text and answer in text (Hugging
Face's Multimodal).

A recipe for a model that reads pictures and text and answers in text (LLaVA, Idefics,
Qwen-VL, Gemma 3, SmolVLM and their like): it learns the answers of a data set's pictures
and questions.

It opens the model with transformers' own class for it (`AutoModelForImageTextToText`) and
its processor, puts each picture and question to it as the processor's own chat format has
it (or, where it has none, the picture's token before the question), and trains on
predicting the answer's tokens alone: the picture and the question are what it reads, not
what it learns to say. LoRA sits on the linear layers of the language model inside it, found
as the library names it (`get_decoder`), and the part that sees the picture is kept as it
is. Before and after, it answers a few held-back pictures and questions.

The data: `inputs` names the column of pictures (or of lists of pictures, the first taken),
and `column` names the answers, or the questions and the answers as two columns,
`question,answer`. Left unnamed, they are found among the usual names; a data set with no
questions asks each picture with nothing but the picture. Copy it and change what your
model needs.
"""

from __future__ import annotations

import io
import json
import types
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, GenerationConfig
from transformers.models.auto import modeling_auto

from lobotoroboto_engine.recipe import Data, Model

# How many tokens an answer is shown by.
GOES_ON = 16
# How many rows the held-back score is measured on at once.
MEASURED_AT_ONCE = 4
PICTURES = ("image", "images", "picture", "img")
QUESTIONS = ("question", "prompt", "query", "instruction")
ANSWERS = ("answer", "answers", "response", "caption", "text")

# A picture, a question (perhaps empty) and its answer.
Row = tuple[Any, str, str]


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
    if group not in ("multimodal",):
        raise _not_ours(group, "multimodal")
    found: Any = AutoModelForImageTextToText.from_pretrained(
        model.folder,
        use_safetensors=True,
        local_files_only=True,
        device_map=model.device_map,
    )
    if model.device_map is None:
        found.to(model.device)
    reader: Any = AutoProcessor.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(model=found, reader=reader)


def trainable(opened: Any) -> Any:
    return opened.model


def targets(opened: Any) -> list[str] | str:
    # Every linear layer of the language model inside, as the library names it; where it
    # names none, every linear layer.
    model = opened.model
    getter = getattr(model, "get_decoder", None)
    language: Any = getter() if callable(getter) else None
    found = next((path for path, part in model.named_modules() if part is language), None)
    if language is None or found is None:
        return "all-linear"
    return [
        f"{found}.{path}" if found else path
        for path, part in language.named_modules()
        if isinstance(part, torch.nn.Linear)
    ]


def _has(given: Data, name: str) -> bool:
    try:
        given.column_values(name)
    except Exception:
        return False
    return True


def _columns(given: Data) -> tuple[str | None, str, str]:
    """The questions' column (or none), the answers' and the pictures'."""
    pictures = given.image or next((n for n in PICTURES if _has(given, n)), PICTURES[0])
    if given.column and "," in given.column:
        question, answer = given.column.split(",", 1)
        return question, answer, pictures
    answer = given.column or next((n for n in ANSWERS if _has(given, n)), ANSWERS[0])
    question = next((n for n in QUESTIONS if _has(given, n)), None)
    return question, answer, pictures


def _named(given: Data) -> str:
    question, answer, _pictures = _columns(given)
    return answer if question is None else f"{question},{answer}"


def describe(opened: Any, given: Data) -> dict[str, object]:
    question, answer, pictures = _columns(given)
    answers = given.column_values(answer)
    asked = given.column_values(question) if question else [""] * len(answers)
    return {
        "column": _named(given),
        "image": pictures,
        "rows": len(answers),
        "sample": [f"{q} -> {a}"[:200] for q, a in zip(asked[:3], answers[:3], strict=False)],
    }


def _picture(value: Any) -> Any:
    from PIL import Image  # noqa: PLC0415

    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    held: Any = value.get("bytes") if isinstance(value, dict) else value
    return Image.open(io.BytesIO(held)).convert("RGB")


def rows(opened: Any, given: Data) -> list[Row]:
    question, answer, pictures = _columns(given)
    answers = given.column_values(answer)
    asked = given.column_values(question) if question else [""] * len(answers)
    return [
        (_picture(picture), str(said or ""), str(wanted))
        for picture, said, wanted in zip(given.column_values(pictures), asked, answers, strict=True)
        if wanted
    ]


def _prompt(opened: Any, picture: Any, question: str) -> str:
    """The question as the model is asked it: in its processor's chat format, or after the
    picture's token where it has none."""
    reader = opened.reader
    if getattr(reader, "chat_template", None):
        content: list[dict[str, str]] = [{"type": "image"}] if picture is not None else []
        content.append({"type": "text", "text": question})
        return str(
            reader.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
        )
    token = getattr(reader, "image_token", None) or ""
    return f"{token if picture is not None else ''}{question}\n"


def _encoded(opened: Any, texts: list[str], pictures: list[Any]) -> dict[str, torch.Tensor]:
    first = next(opened.model.parameters())
    shown = [each for each in pictures if each is not None]
    encoded = opened.reader(
        text=texts,
        images=[[each] for each in shown] if shown else None,
        return_tensors="pt",
        padding=True,
    )
    return {
        key: value.to(first.device, first.dtype if value.is_floating_point() else value.dtype)
        for key, value in encoded.items()
    }


def _ending(opened: Any) -> str:
    words = getattr(opened.reader, "tokenizer", opened.reader)
    return str(words.eos_token or "")


def loss(opened: Any, batch: list[Row], seed: int) -> torch.Tensor:
    # The loss of the answers' tokens alone: each row's prompt, read with its picture, and
    # the filling after it count for nothing.
    words = getattr(opened.reader, "tokenizer", opened.reader)
    words.padding_side = "right"
    prompts = [_prompt(opened, picture, question) for picture, question, _ in batch]
    whole = [
        prompt + answer + _ending(opened)
        for prompt, (_, _, answer) in zip(prompts, batch, strict=True)
    ]
    pictures = [picture for picture, _, _ in batch]
    encoded = _encoded(opened, whole, pictures)
    labels = encoded["input_ids"].masked_fill(encoded["attention_mask"] == 0, -100)
    for at, (prompt, picture) in enumerate(zip(prompts, pictures, strict=True)):
        read = _encoded(opened, [prompt], [picture])["input_ids"].shape[1]
        labels[at, :read] = -100
    return opened.model(**encoded, labels=labels).loss


def measure(opened: Any, held_back: list[Row]) -> float:
    total = 0.0
    for start in range(0, len(held_back), MEASURED_AT_ONCE):
        piece = held_back[start : start + MEASURED_AT_ONCE]
        total += float(loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def _row(given: object) -> Row:
    # A row of the data is a picture, its question and answer; a test's text is a question
    # alone, asked with no picture.
    if isinstance(given, str):
        return None, given, ""
    row: Row = given  # type: ignore[assignment]
    return row


def _answer(opened: Any, picture: Any, question: str) -> str:
    # Sixteen tokens, the likeliest each time.
    words = getattr(opened.reader, "tokenizer", opened.reader)
    encoded = _encoded(opened, [_prompt(opened, picture, question)], [picture])
    stop = words.eos_token_id
    plain = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=GOES_ON,
        eos_token_id=stop,
        pad_token_id=words.pad_token_id if words.pad_token_id is not None else stop,
    )
    made = opened.model.generate(**encoded, generation_config=plain)
    said = words.decode(made[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
    return str(said).replace("�", "").strip()


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One answer for each input, in order.
    found: list[dict[str, object]] = []
    for each in inputs:
        picture, question, _answer_wanted = _row(each)
        told = question or "(the picture alone)"
        if picture is not None:
            told = f"a picture of the data, asked: {told}"
        found.append({"input": told, "output": _answer(opened, picture, question)})
    return found
