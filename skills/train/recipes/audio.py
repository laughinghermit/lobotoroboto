"""The general example for models of sound (Hugging Face's Audio): any model that hears or
makes sound that LoRA can fine-tune, by the kind the library's own lists name it.

Kinds, each its own part below, chosen by the class the model's configuration names (or else
its type):

- `classifier`: one label on a clip.
- `speech`: what is said in a clip, word by word or a letter for each moment (CTC).
- `sound`: sound or music made from a text in the codes of a codec the model holds.
- `text_to_speech`: a text spoken, the way whose own forward takes `labels` its feature
  extractor makes from a clip.

A model of another type, or of a task of sound no part trains, is refused in a sentence. Copy
it, keep the part of your model's kind, and change what your model needs.
"""

from __future__ import annotations

import base64
import contextlib
import inspect
import io
import json
import types
import wave
from collections.abc import Generator
from typing import Any

import numpy
import torch
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    AutoModelForCTC,
    AutoModelForSpeechSeq2Seq,
    AutoModelForTextToSpectrogram,
    AutoModelForTextToWaveform,
    AutoTokenizer,
)
from transformers.models.auto import modeling_auto
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CTC_MAPPING_NAMES,
    MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES,
)

from lobotoroboto_engine.recipe import Data, Model

# The seed of the held-back rows where a kind has no measure of its own, as the engine's.
HELD_SEED = 1_000_000
# The kind of a model handed as its part opened it, not wrapped by this example's `open`.
UNWRAPPED: str | None = None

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
    if group != "audio":
        raise _not_ours(group, "audio")
    classes = _classes(config)
    if _in(classes, "MODEL_FOR_AUDIO_CLASSIFICATION_MAPPING_NAMES") or any(
        name.endswith("ForAudioClassification") for name in classes
    ):
        return "classifier"
    if _in(classes, "MODEL_FOR_CTC_MAPPING_NAMES", "MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES"):
        return "speech"
    if _in(
        classes,
        "MODEL_FOR_TEXT_TO_WAVEFORM_MAPPING_NAMES",
        "MODEL_FOR_TEXT_TO_SPECTROGRAM_MAPPING_NAMES",
    ):
        return "sound" if hasattr(config, "audio_encoder") else "text_to_speech"
    if _in(
        classes,
        "MODEL_FOR_AUDIO_FRAME_CLASSIFICATION_MAPPING_NAMES",
        "MODEL_FOR_AUDIO_XVECTOR_MAPPING_NAMES",
    ):
        raise ValueError(
            f"This model names {', '.join(classes)}: it labels each moment of a clip or tells "
            "speakers apart, which no part of the audio example trains yet. Write its recipe."
        )
    if getattr(config, "model_type", None) in _listed("MODEL_FOR_CTC_MAPPING_NAMES"):
        return "speech"
    raise ValueError(
        f"This model names {', '.join(classes) or 'no class'}, which the library lists for no task "
        "of sound the audio example trains."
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


# ---------------------------------------------------------------------------------------
# What several kinds read the same way.


def _has(given: Data, name: str) -> bool:
    try:
        given.column_values(name)
    except Exception:
        return False
    return True


def _samples(value: Any, rate: int) -> Any:
    """One clip as numbers at the model's own rate."""
    if isinstance(value, dict) and value.get("array") is not None:
        samples: Any = numpy.asarray(value["array"], dtype=numpy.float32)
        given = int(value.get("sampling_rate") or rate)
    else:
        held: Any = value.get("bytes") if isinstance(value, dict) else value
        if held[:4] == b"RIFF":
            with wave.open(io.BytesIO(held)) as clip:
                given = clip.getframerate()
                frames = numpy.frombuffer(clip.readframes(clip.getnframes()), dtype=numpy.int16)
                samples = frames.reshape(-1, clip.getnchannels()).mean(axis=1) / 32768.0
        else:
            # FLAC, OGG and the rest: read by soundfile, where the job has it.
            import soundfile  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

            samples, given = soundfile.read(io.BytesIO(held), dtype="float32", always_2d=True)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            samples = samples.mean(axis=1)  # pyright: ignore[reportUnknownMemberType]
    if given != rate:
        wanted = round(len(samples) * rate / given)
        samples = numpy.interp(
            numpy.linspace(0, len(samples) - 1, wanted), numpy.arange(len(samples)), samples
        )
    return samples.astype(numpy.float32)


# ---------------------------------------------------------------------------------------
# The kind `classifier`.
#
# A classifier of sounds: one label on a clip (`AutoModelForAudioClassification`: AST,
# Wav2Vec2's and HuBERT's heads, Whisper's encoder with a head), its head and labels as
# its files have them, by the model's own loss, fed what its own feature extractor makes
# of a clip. `column` the clips, `inputs` the labels.


CLASSIFIER_CLIPS = ("audio", "clip", "speech", "sound")
CLASSIFIER_LABELS = ("label", "labels")
CLASSIFIER_MEASURED_AT_ONCE = 8


def classifier_open(model: Model) -> Any:
    found, info = AutoModelForAudioClassification.from_pretrained(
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
    reader: Any = AutoFeatureExtractor.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(
        model=found, reader=reader, takes=set(inspect.signature(found.forward).parameters)
    )


def classifier_trainable(opened: Any) -> Any:
    return opened.model


def _classifier_columns(given: Data) -> tuple[str, str]:
    clips = given.column or next(
        (n for n in CLASSIFIER_CLIPS if _has(given, n)), CLASSIFIER_CLIPS[0]
    )
    labels = given.image or next(
        (n for n in CLASSIFIER_LABELS if _has(given, n)), CLASSIFIER_LABELS[0]
    )
    return clips, labels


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


def classifier_describe(opened: Any, given: Data) -> dict[str, object]:
    clips, labels = _classifier_columns(given)
    found = given.column_values(clips)
    try:
        for each in given.column_values(labels):
            if each is not None:
                _classifier_label(opened, each)
    except (ValueError, TypeError) as wrong:
        return {"column": clips, "image": labels, "why_not": str(wrong)}
    return {
        "column": clips,
        "image": labels,
        "rows": len(found),
        "sample": ["a clip of the data"] * min(3, len(found)),
    }


def classifier_rows(opened: Any, given: Data) -> list[tuple[Any, int]]:
    clips, labels = _classifier_columns(given)
    rate = int(opened.reader.sampling_rate)
    return [
        (_samples(value, rate), _classifier_label(opened, label))
        for value, label in zip(
            given.column_values(clips), given.column_values(labels), strict=True
        )
        if value is not None and label is not None
    ]


def _classifier_heard(opened: Any, values: list[Any]) -> dict[str, torch.Tensor]:
    # What the model's own feature extractor makes of the clips, that its forward reads.
    first = next(opened.model.parameters())
    made = opened.reader(
        values, sampling_rate=opened.reader.sampling_rate, return_tensors="pt", padding=True
    )
    return {
        key: value.to(first.device, first.dtype if value.is_floating_point() else value.dtype)
        for key, value in made.items()
        if key in opened.takes
    }


def classifier_loss(opened: Any, batch: list[tuple[Any, int]], seed: int) -> torch.Tensor:
    first = next(opened.model.parameters())
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    return opened.model(
        **_classifier_heard(opened, [value for value, _ in batch]), labels=labels.to(first.device)
    ).loss


def classifier_measure(opened: Any, held_back: list[tuple[Any, int]]) -> float:
    total = 0.0
    for start in range(0, len(held_back), CLASSIFIER_MEASURED_AT_ONCE):
        piece = held_back[start : start + CLASSIFIER_MEASURED_AT_ONCE]
        total += float(classifier_loss(opened, piece, 0)) * len(piece)
    return total / len(held_back)


def classifier_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # For each clip of the data: its label and how sure the model is.
    found: list[dict[str, object]] = []
    for each in inputs:
        if isinstance(each, str):
            raise ValueError(
                "A sound classifier's test input is a clip of the data: name it by `row`."
            )
        row: tuple[Any, int] = each  # type: ignore[assignment]
        sure = torch.softmax(
            opened.model(**_classifier_heard(opened, [row[0]])).logits.float()[0], -1
        )
        at = int(sure.argmax())
        name = str(opened.model.config.id2label.get(at, at))
        found.append({"input": "a clip of the data", "output": f"{name} ({float(sure[at]):.2f})"})
    return found


# ---------------------------------------------------------------------------------------
# The kind `speech`.
#
# A recipe for a speech-recognition model: it learns to write what is said in a data set's
# clips. Two kinds train here, chosen by the class the model's configuration names, as the
# library's own list of its classes has it: one that writes the transcript word by word
# (Whisper and its like, opened by `AutoModelForSpeechSeq2Seq`), and one that says a
# letter or a piece for each moment of the clip (Wav2Vec2, HuBERT, WavLM, Parakeet's CTC
# and their like, opened by `AutoModelForCTC`). It reads each clip of the data set's audio
# column (`{"array", "sampling_rate"}`, or a WAV, FLAC or OGG file's bytes) and its
# transcript, hands the model what its own feature extractor makes of the clip, and trains
# every linear layer on the model's own loss, given the transcript as `labels`. Before and
# after, it writes out a few held-back clips. A CTC model must have its head in its files:
# one made afresh would be random numbers that could not be kept. A model whose feature
# extractor makes nothing its forward reads (one that speaks rather than listens) is said
# not to train here, in a sentence. Copy it and change what your model needs.


# How many words a clip is written out to, before and after, and what is said where the
# model wrote nothing.
SPEECH_WRITTEN = 24
SPEECH_NOTHING = "(it wrote nothing)"

SpeechClip = tuple[Any, str]


def _speech_ctc(config: Any) -> bool:
    """Whether the model says a letter or a piece for each moment, as the library's own lists
    have it: by the class it names, or, where it names none that writes, by its type."""
    classes = [str(each) for each in getattr(config, "architectures", None) or []]
    ctc = set(MODEL_FOR_CTC_MAPPING_NAMES.values())
    if any(name in ctc or name.endswith("ForCTC") for name in classes):
        return True
    writes = set(MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES.values())
    return not any(name in writes for name in classes) and (
        getattr(config, "model_type", None) in MODEL_FOR_CTC_MAPPING_NAMES
    )


def speech_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    ctc = _speech_ctc(config)
    opener: Any = AutoModelForCTC if ctc else AutoModelForSpeechSeq2Seq
    try:
        found, info = opener.from_pretrained(
            model.folder,
            use_safetensors=True,
            local_files_only=True,
            device_map=model.device_map,
            output_loading_info=True,
        )
    except ValueError as wrong:
        named = ", ".join(getattr(config, "architectures", None) or []) or "no class"
        raise ValueError(
            f"This model names {named}, which transformers does not open as a model that writes "
            "what is said."
        ) from wrong
    missing = [str(each) for each in info.get("missing_keys", [])]
    if ctc and missing:
        raise ValueError(
            f"This model's files do not hold {missing[0]}: its head would be made afresh of "
            "random numbers that could not be kept. Start from a model already trained to "
            "write what is said."
        )
    if ctc and hasattr(found.config, "ctc_zero_infinity"):
        # A clip too short for its transcript would give an endless loss: the library's own
        # setting leaves it out.
        found.config.ctc_zero_infinity = True
    if model.device_map is None:
        found.to(model.device)
    features: Any = AutoFeatureExtractor.from_pretrained(model.folder, local_files_only=True)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(
        model=found,
        features=features,
        words=words,
        ctc=ctc,
        takes=set(inspect.signature(found.forward).parameters),
    )


def speech_trainable(opened: Any) -> Any:
    return opened.model


def _speech_columns(given: Data) -> tuple[str, str]:
    return given.column or "text", given.image or "audio"


def _speech_why_not(opened: Any) -> str | None:
    made = set(getattr(opened.features, "model_input_names", None) or [])
    if not made & opened.takes:
        return (
            "This model's feature extractor makes nothing its own forward reads from a clip: it "
            "does not write what is said from sound (a model that speaks a text is the audio "
            "example's kind text_to_speech)."
        )
    return None


def speech_describe(opened: Any, given: Data) -> dict[str, object]:
    text, audio = _speech_columns(given)
    why = _speech_why_not(opened)
    if why is not None:
        return {"column": text, "image": audio, "why_not": why}
    said = [str(each) for each in given.column_values(text)]
    return {
        "column": text,
        "image": audio,
        "rows": len(said),
        "sample": tuple(s[:200] for s in said[:3]),
    }


def speech_rows(opened: Any, given: Data) -> list[SpeechClip]:
    text, audio = _speech_columns(given)
    rate = opened.features.sampling_rate
    clips = given.column_values(audio)
    return [
        (_samples(clip, rate), str(said))
        for clip, said in zip(clips, given.column_values(text), strict=True)
        if clip is not None and said
    ]


def _speech_inputs(opened: Any, batch: list[SpeechClip]) -> dict[str, torch.Tensor]:
    """What the model's own feature extractor makes of the clips that its forward reads, on
    its device, numbers in its own format."""
    more = {"padding": True} if opened.ctc else {}
    made = opened.features(
        [samples for samples, _ in batch],
        sampling_rate=opened.features.sampling_rate,
        return_tensors="pt",
        **more,
    )
    first = next(opened.model.parameters())
    return {
        key: value.to(first.device, first.dtype if value.is_floating_point() else value.dtype)
        for key, value in made.items()
        if key in opened.takes
    }


def speech_loss(opened: Any, batch: list[SpeechClip], seed: int) -> torch.Tensor:
    words = opened.words([said for _, said in batch], return_tensors="pt", padding=True)
    labels = words.input_ids.masked_fill(words.attention_mask == 0, -100)
    first = next(opened.model.parameters())
    return opened.model(**_speech_inputs(opened, batch), labels=labels.to(first.device)).loss


def _speech_written(opened: Any, batch: list[SpeechClip]) -> list[str]:
    """What the model writes for each clip: the likeliest word each time, or, for a CTC
    model, the likeliest letter or piece at each moment, as its own tokenizer joins them."""
    model = opened.model
    heard = _speech_inputs(opened, batch)
    if opened.ctc:
        picked = model(**heard).logits.argmax(-1)
        return [str(each).strip() for each in opened.words.batch_decode(picked)]
    start = model.config.decoder_start_token_id
    first = next(model.parameters())
    going = torch.full((len(batch), 1), start, dtype=torch.long, device=first.device)
    for _ in range(SPEECH_WRITTEN):
        logits = model(**heard, decoder_input_ids=going).logits
        going = torch.cat([going, logits[:, -1:].argmax(-1)], dim=1)
    return list(opened.words.batch_decode(going[:, 1:], skip_special_tokens=True))


def speech_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One transcript for each clip: a test's input is a clip of the data, named by its row.
    if any(isinstance(each, str) for each in inputs):
        raise ValueError("A speech model's test input is a clip of the data set: name it by `row`.")
    chosen: list[SpeechClip] = [each for each in inputs]  # type: ignore[misc]
    if not chosen:
        return []
    return [
        {"input": f"A clip whose words are: {said}", "output": written.strip() or SPEECH_NOTHING}
        for (_, said), written in zip(chosen, _speech_written(opened, chosen), strict=True)
    ]


# ---------------------------------------------------------------------------------------
# The kind `sound`.
#
# A recipe for a model that makes sound or music from a text (MusicGen and its like: a
# model that writes a sound in the codes of an audio codec it holds, and the codec turns
# them into a sound): it learns to make a data set's clips from their captions. It opens
# the model with transformers' own class for text to a waveform
# (`AutoModelForTextToWaveform`), with its tokenizer and its codec's feature extractor.
# The model's own codec (its `audio_encoder`) turns each clip into the codes it should
# write; they are laid out with the delay between its codebooks that the model's own
# decoder lays them out with (`build_delay_pattern_mask`), and the loss is the model's
# own, given those codes as `labels`. LoRA sits on the linear layers of its decoder, what
# writes the codes: its text encoder and its codec stay as they are. The clips of a batch
# are cut to the shortest of them and to at most ten seconds. Before and after, it makes a
# sound of a few held-back captions, from one seed, with the model's own way of making
# one: a short WAV, at most ten seconds. A model whose forward takes no `labels`, or that
# holds no codec to turn a clip into codes, is said not to train here, in a sentence. A
# diffusers pipeline of sounds (AudioLDM, Stable Audio) is not trained by it. Copy it and
# change what your model needs.


# How many rows the held-back score is measured on at once; the longest clip read and the
# longest sound made, in seconds.
SOUND_MEASURED_AT_ONCE = 4
SOUND_LONGEST_SOUND = 10
SOUND_SHOWN_SECONDS = 5
SOUND_TEXTS = ("caption", "text", "description", "prompt", "sentence")
SOUND_CLIPS = ("audio", "clip", "sound", "music")

# A caption and its clip at the codec's rate (or none, for a test's text).
SoundRow = tuple[str, Any]


def sound_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    try:
        found: Any = AutoModelForTextToWaveform.from_pretrained(
            model.folder,
            use_safetensors=True,
            local_files_only=True,
            device_map=model.device_map,
        )
    except ValueError as wrong:
        named = ", ".join(getattr(config, "architectures", None) or []) or "no class"
        raise ValueError(
            f"This model names {named}, which transformers does not open as a model that makes "
            "a sound from a text."
        ) from wrong
    if model.device_map is None:
        found.to(model.device)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    try:
        features: Any = AutoFeatureExtractor.from_pretrained(model.folder, local_files_only=True)
    except (OSError, ValueError):
        features = None
    codec: Any = getattr(found, "audio_encoder", None)
    return types.SimpleNamespace(
        model=found,
        words=words,
        features=features,
        codec=codec,
        takes=set(inspect.signature(found.forward).parameters),
        rate=int(
            getattr(features, "sampling_rate", 0)
            or getattr(getattr(codec, "config", None), "sampling_rate", 0)
            or 32_000
        ),
    )


def sound_trainable(opened: Any) -> Any:
    return opened.model


def sound_targets(opened: Any) -> list[str] | str:
    # The linear layers of its decoder, what writes the codes, where the model names one. A
    # model this example does not train is looked at whole, so that the look says why.
    if _sound_why_not(opened) is not None:
        return "all-linear"
    getter = getattr(opened.model, "get_decoder", None)
    decoder: Any = getter() if callable(getter) else None
    if decoder is None:
        return [
            path for path, part in opened.model.named_modules() if isinstance(part, torch.nn.Linear)
        ]
    inside = {id(part) for part in decoder.modules()}
    return [
        path
        for path, part in opened.model.named_modules()
        if isinstance(part, torch.nn.Linear) and id(part) in inside
    ]


def _sound_why_not(opened: Any) -> str | None:
    if "labels" not in opened.takes:
        return (
            "This model's own forward takes no `labels`, so it gives no loss of the sound it "
            "should make: it trains another way, and its recipe would write that."
        )
    if opened.codec is None or not callable(getattr(opened.codec, "encode", None)):
        return (
            "This model holds no codec (`audio_encoder`) to turn a clip into the codes it "
            "writes: a model that speaks a text as SpeechT5 does is the audio "
            "example's kind text_to_speech."
        )
    if opened.features is None:
        return "This model's folder has no feature extractor to read a clip for its codec."
    return None


def _sound_columns(given: Data) -> tuple[str, str]:
    text = given.column or next((n for n in SOUND_TEXTS if _has(given, n)), SOUND_TEXTS[0])
    clip = given.image or next((n for n in SOUND_CLIPS if _has(given, n)), SOUND_CLIPS[0])
    return text, clip


def _sound_samples(value: Any, rate: int) -> Any:
    """One clip as numbers at the codec's own rate, one channel."""
    if isinstance(value, dict) and value.get("array") is not None:
        samples: Any = numpy.asarray(value["array"], dtype=numpy.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=0)
        given = int(value.get("sampling_rate") or rate)
    else:
        held: Any = value.get("bytes") if isinstance(value, dict) else value
        if held[:4] == b"RIFF":
            with wave.open(io.BytesIO(held)) as clip:
                given = clip.getframerate()
                frames = numpy.frombuffer(clip.readframes(clip.getnframes()), dtype=numpy.int16)
                samples = frames.reshape(-1, clip.getnchannels()).mean(axis=1) / 32768.0
        else:
            # FLAC, OGG and the rest: read by soundfile, where the job has it.
            import soundfile  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

            samples, given = soundfile.read(io.BytesIO(held), dtype="float32", always_2d=True)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            samples = samples.mean(axis=1)  # pyright: ignore[reportUnknownMemberType]
    if given != rate:
        wanted = round(len(samples) * rate / given)
        samples = numpy.interp(
            numpy.linspace(0, len(samples) - 1, wanted), numpy.arange(len(samples)), samples
        )
    return samples.astype(numpy.float32)[: SOUND_LONGEST_SOUND * rate]


def _sound_pairs(opened: Any, given: Data) -> tuple[list[SoundRow], int]:
    text, clip = _sound_columns(given)
    found: list[SoundRow] = []
    left_out = 0
    for words, sound in zip(given.column_values(text), given.column_values(clip), strict=True):
        if not isinstance(words, str) or not words or sound is None:
            left_out += 1
            continue
        found.append((words, _sound_samples(sound, opened.rate)))
    return found, left_out


def sound_describe(opened: Any, given: Data) -> dict[str, object]:
    text, clip = _sound_columns(given)
    why = _sound_why_not(opened)
    if why is not None:
        return {"column": text, "image": clip, "why_not": why}
    said = [str(each) for each in given.column_values(text) if each]
    left_out = len(given.column_values(text)) - len(said)
    sample = [each[:200] for each in said[:3]]
    if left_out and sample:
        sample[0] = f"{left_out} rows with no caption were left out. {sample[0]}"
    return {"column": text, "image": clip, "rows": len(said), "sample": sample}


def sound_rows(opened: Any, given: Data) -> list[SoundRow]:
    why = _sound_why_not(opened)
    if why is not None:
        raise ValueError(why)
    return _sound_pairs(opened, given)[0]


@contextlib.contextmanager
def _sound_seeded(seed: int) -> Generator[None]:
    # The model's own noise drawn from this seed, the rest of the program's left as it was.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def _sound_words(opened: Any, batch: list[SoundRow]) -> dict[str, torch.Tensor]:
    first = next(opened.model.parameters())
    words = opened.words([text for text, _ in batch], return_tensors="pt", padding=True)
    return {key: value.to(first.device) for key, value in words.items() if key in opened.takes}


def _sound_codes(opened: Any, batch: list[SoundRow]) -> torch.Tensor:
    """The codes the model should write for each clip, as its own codec makes them, laid out
    with the delay between codebooks its own decoder lays them out with: (rows, steps,
    codebooks), the delayed places its filling, which its own loss leaves out."""
    model, codec = opened.model, opened.codec
    first = next(codec.parameters())
    shortest = min(len(samples) for _, samples in batch)
    made = opened.features(
        raw_audio=[samples[:shortest] for _, samples in batch],
        sampling_rate=opened.rate,
        return_tensors="pt",
    )
    mask = made.get("padding_mask")
    with torch.no_grad():
        codes = codec.encode(
            made["input_values"].to(first.device, first.dtype),
            None if mask is None else mask.to(first.device),
        ).audio_codes
    if codes.dim() == 4:
        if codes.shape[0] != 1:
            raise ValueError("The codec cut the clip into pieces: set it to read a clip whole.")
        codes = codes[0]
    decoder: Any = model.get_decoder() if callable(getattr(model, "get_decoder", None)) else None
    rows_count, books, steps = codes.shape
    wanted = int(getattr(decoder, "num_codebooks", books) or books)
    if wanted == 2 * books:
        # A codec of one channel, and a decoder that writes two: each codebook twice.
        codes = codes.repeat_interleave(2, dim=1)
        books = wanted
    filling = int(model.generation_config.pad_token_id)
    builder: Any = getattr(decoder, "build_delay_pattern_mask", None)
    if builder is not None:
        laid, mask = builder(
            codes.reshape(rows_count * books, steps), pad_token_id=filling, max_length=steps + books
        )
        laid = decoder.apply_delay_pattern_mask(laid, mask)
        # The first step is all filling, the decoder's own start.
        codes = laid.reshape(rows_count, books, -1)[..., 1:]
    return codes.transpose(1, 2).to(next(model.parameters()).device)


def sound_loss(opened: Any, batch: list[SoundRow], seed: int) -> torch.Tensor:
    with _sound_seeded(seed):
        return opened.model(**_sound_words(opened, batch), labels=_sound_codes(opened, batch)).loss


def sound_measure(opened: Any, held_back: list[SoundRow]) -> float:
    total = 0.0
    for start in range(0, len(held_back), SOUND_MEASURED_AT_ONCE):
        piece = held_back[start : start + SOUND_MEASURED_AT_ONCE]
        total += float(sound_loss(opened, piece, start)) * len(piece)
    return total / len(held_back)


def _sound_wav(samples: Any, rate: int) -> str:
    """A sound as a WAV in base64: one channel, 16 bits, at most ten seconds, as loud as it
    can be without clipping."""
    numbers = numpy.asarray(samples, dtype=numpy.float32).reshape(-1)[: SOUND_LONGEST_SOUND * rate]
    peak = float(numpy.abs(numbers).max()) if numbers.size else 0.0
    if peak > 0:
        numbers = numbers / peak
    written = io.BytesIO()
    with wave.open(written, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes((numbers * 32767).astype(numpy.int16).tobytes())
    return base64.b64encode(written.getvalue()).decode("ascii")


def _sound_made(opened: Any, text: str) -> str:
    """What the model makes of a caption, as its own way of making a sound has it: a WAV in
    base64."""
    model = opened.model
    rate_of_codes = float(getattr(getattr(opened.codec, "config", None), "frame_rate", 50) or 50)
    with _sound_seeded(0):
        made: Any = model.generate(
            **_sound_words(opened, [(text, None)]),
            max_new_tokens=int(SOUND_SHOWN_SECONDS * rate_of_codes),
        )
    held = getattr(made, "audio_values", made)
    if isinstance(held, tuple | list):
        held = held[0]
    sound = held.float()[0]
    if sound.dim() > 1:
        sound = sound.mean(dim=0)
    return _sound_wav(sound.cpu().numpy(), opened.rate)


def sound_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One sound for each caption, in order: a row's caption, or a test's text.
    found: list[dict[str, object]] = []
    for each in inputs:
        text = each if isinstance(each, str) else str(each[0])  # type: ignore[index]
        found.append({"input": text, "output": _sound_made(opened, text), "audio": "audio/wav"})
    return found


# ---------------------------------------------------------------------------------------
# The kind `text_to_speech`.
#
# A recipe for a model that speaks a text (SpeechT5 and its like): it learns to say a data
# set's texts as its clips say them. It opens the model with transformers' own class for
# it, for text to a spectrogram or to a waveform as its configuration says, with its
# tokenizer and feature extractor. The feature extractor makes what the model should give
# from each clip (`audio_target`), and the loss is the model's own, given those `labels`;
# every linear layer is trained. Where the model takes a speaker's embedding, each row's
# is handed from the data, or a neutral one (zeros) where the data has none. Any noise the
# model draws as it speaks (dropout it keeps on, as SpeechT5 does) is drawn from the
# step's seed, so that a step gives the same answer again. Before and after, it speaks a
# few held-back texts: the model's waveform, or, where it gives a spectrogram and no
# vocoder is in its folder, a rough sound made back from the spectrogram by its feature
# extractor's own filters (Griffin-Lim): enough to hear a change, not the model's own
# voice. A short WAV, at most ten seconds. Not every model of the kind trains here: one
# whose own forward takes no `labels`, or whose feature extractor cannot make them from a
# clip (a model that speaks in codes of its own, or needs a discriminator to train), is
# said not to, in a sentence. Copy it and write what your model needs.


# How many rows the held-back score is measured on at once, and its seed.
TEXT_TO_SPEECH_MEASURED_AT_ONCE = 4
TEXT_TO_SPEECH_HELD_SEED = 1_000_000
# The longest sound shown, in seconds, and how many rounds make it back from a spectrogram.
TEXT_TO_SPEECH_LONGEST_SOUND = 10
TEXT_TO_SPEECH_ROUNDS = 32
TEXT_TO_SPEECH_TEXTS = ("text", "normalized_text", "sentence", "transcription")
TEXT_TO_SPEECH_CLIPS = ("audio", "speech", "clip")
TEXT_TO_SPEECH_SPEAKERS = ("speaker_embeddings", "speaker_embedding", "xvector")

# A text, its clip at the model's rate, and a speaker's embedding (or none).
TextToSpeechRow = tuple[str, Any, Any]


def text_to_speech_open(model: Model) -> Any:
    config: Any = AutoConfig.from_pretrained(model.folder, local_files_only=True)
    found: Any = None
    for opener in (AutoModelForTextToSpectrogram, AutoModelForTextToWaveform):
        try:
            found = opener.from_pretrained(
                model.folder,
                use_safetensors=True,
                local_files_only=True,
                device_map=model.device_map,
            )
        except ValueError:
            continue
        break
    if found is None:
        named = ", ".join(getattr(config, "architectures", None) or []) or "no class"
        raise ValueError(
            f"This model names {named}, which transformers does not open for text to speech."
        )
    if model.device_map is None:
        found.to(model.device)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    try:
        features: Any = AutoFeatureExtractor.from_pretrained(model.folder, local_files_only=True)
    except (OSError, ValueError):
        features = None
    takes = inspect.signature(found.forward).parameters
    return types.SimpleNamespace(
        model=found,
        words=words,
        features=features,
        takes=set(takes),
        rate=int(
            getattr(features, "sampling_rate", 0) or getattr(found.config, "sampling_rate", 16_000)
        ),
        speaker=int(getattr(found.config, "speaker_embedding_dim", 0) or 0),
    )


def text_to_speech_trainable(opened: Any) -> Any:
    return opened.model


def _text_to_speech_why_not(opened: Any) -> str | None:
    if "labels" not in opened.takes:
        return (
            "This model's own forward takes no `labels`, so it gives no loss of what it should "
            "say: it trains another way (with a discriminator, or in codes of its own), and its "
            "recipe would write that."
        )
    makes = (
        opened.features is not None
        and "audio_target" in inspect.signature(opened.features.__call__).parameters
    )
    if not makes:
        return (
            "This model's feature extractor does not make what it should say from a clip "
            "(`audio_target`), so its recipe would write how its `labels` are made."
        )
    return None


def _text_to_speech_columns(given: Data) -> tuple[str, str, str | None]:
    text = given.column or next(
        (n for n in TEXT_TO_SPEECH_TEXTS if _has(given, n)), TEXT_TO_SPEECH_TEXTS[0]
    )
    clip = given.image or next(
        (n for n in TEXT_TO_SPEECH_CLIPS if _has(given, n)), TEXT_TO_SPEECH_CLIPS[0]
    )
    return text, clip, next((n for n in TEXT_TO_SPEECH_SPEAKERS if _has(given, n)), None)


def text_to_speech_describe(opened: Any, given: Data) -> dict[str, object]:
    text, clip, _speaker = _text_to_speech_columns(given)
    why = _text_to_speech_why_not(opened)
    if why is not None:
        return {"column": text, "image": clip, "why_not": why}
    said = [str(each) for each in given.column_values(text)]
    return {
        "column": text,
        "image": clip,
        "rows": len(said),
        "sample": [each[:200] for each in said[:3]],
    }


def text_to_speech_rows(opened: Any, given: Data) -> list[TextToSpeechRow]:
    text, clip, speaker = _text_to_speech_columns(given)
    said = given.column_values(text)
    speakers = given.column_values(speaker) if speaker else [None] * len(said)
    return [
        (str(words), _samples(sound, opened.rate), voice)
        for words, sound, voice in zip(said, given.column_values(clip), speakers, strict=True)
        if words and sound is not None
    ]


@contextlib.contextmanager
def _text_to_speech_seeded(seed: int) -> Generator[None]:
    # The model's own noise drawn from this seed, the rest of the program's left as it was.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def _text_to_speech_handed(opened: Any, batch: list[TextToSpeechRow]) -> dict[str, Any]:
    first = next(opened.model.parameters())
    words = opened.words([text for text, _, _ in batch], return_tensors="pt", padding=True)
    handed: dict[str, Any] = {key: value.to(first.device) for key, value in words.items()}
    if opened.speaker and "speaker_embeddings" in opened.takes:
        voices = [voice if voice is not None else [0.0] * opened.speaker for _, _, voice in batch]
        handed["speaker_embeddings"] = torch.tensor(voices, dtype=first.dtype, device=first.device)
    return {key: value for key, value in handed.items() if key in opened.takes}


def _text_to_speech_labels(opened: Any, batch: list[TextToSpeechRow]) -> torch.Tensor:
    # What the model should give, as its feature extractor makes it from each clip; the
    # filling after a short one is -100, which the model's own loss leaves out.
    first = next(opened.model.parameters())
    made = opened.features(
        audio_target=[samples for _, samples, _ in batch],
        sampling_rate=opened.rate,
        return_tensors="pt",
        padding=True,
    )
    labels = made["input_values"].float()
    mask = made.get("attention_mask")
    if mask is not None:
        labels = labels.masked_fill(mask.unsqueeze(-1) == 0, -100.0)
    # A model that gives several frames a step reads a whole number of steps.
    every = int(getattr(opened.model.config, "reduction_factor", 1) or 1)
    if every > 1:
        labels = labels[:, : labels.shape[1] - labels.shape[1] % every]
    return labels.to(first.device, first.dtype)


def text_to_speech_loss(opened: Any, batch: list[TextToSpeechRow], seed: int) -> torch.Tensor:
    with _text_to_speech_seeded(seed):
        return opened.model(
            **_text_to_speech_handed(opened, batch), labels=_text_to_speech_labels(opened, batch)
        ).loss


def text_to_speech_measure(opened: Any, held_back: list[TextToSpeechRow]) -> float:
    total = 0.0
    for start in range(0, len(held_back), TEXT_TO_SPEECH_MEASURED_AT_ONCE):
        piece = held_back[start : start + TEXT_TO_SPEECH_MEASURED_AT_ONCE]
        total += float(text_to_speech_loss(opened, piece, TEXT_TO_SPEECH_HELD_SEED + start)) * len(
            piece
        )
    return total / len(held_back)


def _text_to_speech_sound_of(opened: Any, spectrogram: torch.Tensor) -> Any:
    """A rough sound made back from a spectrogram of log10 mel bands, by the feature
    extractor's own filters, window and stride (Griffin-Lim); none where it says none."""
    features = opened.features
    filters = getattr(features, "mel_filters", None)
    size = getattr(features, "n_fft", None)
    stride = getattr(features, "sample_stride", None) or getattr(features, "hop_length", None)
    if filters is None or size is None or stride is None:
        return None
    window = int(getattr(features, "sample_size", None) or size)
    bands = torch.as_tensor(numpy.asarray(filters), dtype=torch.float32)
    loud = torch.pow(10.0, spectrogram.float().cpu()).T
    magnitude = (torch.linalg.pinv(bands.T) @ loud).clamp(min=0.0)
    shape = torch.hann_window(window)
    phase = torch.exp(
        2j * torch.pi * torch.rand(magnitude.shape, generator=torch.Generator().manual_seed(0))
    )
    sound = torch.zeros(0)
    for _ in range(TEXT_TO_SPEECH_ROUNDS):
        sound = torch.istft(
            magnitude * phase,
            n_fft=int(size),
            hop_length=int(stride),
            win_length=window,
            window=shape,
        )
        again = torch.stft(
            sound,
            n_fft=int(size),
            hop_length=int(stride),
            win_length=window,
            window=shape,
            pad_mode="constant",
            return_complex=True,
        )
        frames = min(again.shape[1], magnitude.shape[1])
        phase = torch.exp(1j * torch.angle(again[:, :frames]))
        magnitude = magnitude[:, :frames]
    return sound.numpy()


def _text_to_speech_wav(samples: Any, rate: int) -> str:
    """A sound as a WAV in base64: one channel, 16 bits, at most ten seconds, as loud as it
    can be without clipping."""
    numbers = numpy.asarray(samples, dtype=numpy.float32).reshape(-1)[
        : TEXT_TO_SPEECH_LONGEST_SOUND * rate
    ]
    peak = float(numpy.abs(numbers).max()) if numbers.size else 0.0
    if peak > 0:
        numbers = numbers / peak
    written = io.BytesIO()
    with wave.open(written, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes((numbers * 32767).astype(numpy.int16).tobytes())
    return base64.b64encode(written.getvalue()).decode("ascii")


def _text_to_speech_spoken(opened: Any, row: TextToSpeechRow) -> tuple[str, str | None]:
    """What the model says of a text: a WAV in base64, or why there is none."""
    model = opened.model
    handed = _text_to_speech_handed(opened, [row])
    with _text_to_speech_seeded(0):
        if model.can_generate():
            made: Any = model.generate(**handed)
        else:
            made = model(**handed)
    for name in ("waveform", "audio_values", "spectrogram"):
        held = getattr(made, name, None)
        if isinstance(held, torch.Tensor):
            made = held
            break
    if isinstance(made, tuple | list):
        made = made[0]
    if not isinstance(made, torch.Tensor):
        return "", "The model gave no sound this recipe can read: write its `show`."
    made = made.float().squeeze(0)
    bands = getattr(model.config, "num_mel_bins", None)
    if made.dim() == 2 and bands is not None and made.shape[-1] == bands:
        sound = _text_to_speech_sound_of(opened, made)
        if sound is None:
            return "", (
                f"A spectrogram of {made.shape[0]} frames, and no vocoder or filters to sound it."
            )
        return _text_to_speech_wav(sound, opened.rate), None
    return _text_to_speech_wav(made.cpu().numpy(), opened.rate), None


def _text_to_speech_row(given: object) -> TextToSpeechRow:
    # A row of the data is a text and its clip; a test's text is a text to say.
    if isinstance(given, str):
        return given, None, None
    row: TextToSpeechRow = given  # type: ignore[assignment]
    return row


def text_to_speech_show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One sound for each text, in order; where none could be made, why, in words.
    found: list[dict[str, object]] = []
    for each in inputs:
        row = _text_to_speech_row(each)
        sound, why = _text_to_speech_spoken(opened, row)
        if why is not None:
            found.append({"input": row[0], "output": why})
        else:
            found.append({"input": row[0], "output": sound, "audio": "audio/wav"})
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
    "speech": {
        "open": speech_open,
        "trainable": speech_trainable,
        "describe": speech_describe,
        "rows": speech_rows,
        "loss": speech_loss,
        "show": speech_show,
    },
    "sound": {
        "open": sound_open,
        "trainable": sound_trainable,
        "targets": sound_targets,
        "describe": sound_describe,
        "rows": sound_rows,
        "loss": sound_loss,
        "measure": sound_measure,
        "show": sound_show,
    },
    "text_to_speech": {
        "open": text_to_speech_open,
        "trainable": text_to_speech_trainable,
        "describe": text_to_speech_describe,
        "rows": text_to_speech_rows,
        "loss": text_to_speech_loss,
        "measure": text_to_speech_measure,
        "show": text_to_speech_show,
    },
}
