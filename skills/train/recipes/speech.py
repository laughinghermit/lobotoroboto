"""A recipe for a speech-recognition model (Whisper and its like): it learns to write what
is said in a data set's clips.

It opens the model with transformers' own classes for speech to text, reads each clip of
the data set's audio column (`{"array", "sampling_rate"}`, or a WAV file's bytes) and its
transcript, and trains every linear layer on predicting the transcript's next word. Before
and after, it writes out a few held-back clips. Copy it and change what your model needs.
"""

from __future__ import annotations

import io
import types
import wave
from typing import Any

import numpy
import torch
from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoTokenizer

from lobotoroboto_engine.recipe import Data, Model

# How many words a clip is written out to, before and after.
WRITTEN = 24

Clip = tuple[Any, str]


def open(model: Model) -> Any:
    found: Any = AutoModelForSpeechSeq2Seq.from_pretrained(
        model.folder,
        use_safetensors=True,
        local_files_only=True,
        device_map=model.device_map,
    )
    if model.device_map is None:
        found.to(model.device)
    features: Any = AutoFeatureExtractor.from_pretrained(model.folder, local_files_only=True)
    words: Any = AutoTokenizer.from_pretrained(model.folder, local_files_only=True)
    return types.SimpleNamespace(model=found, features=features, words=words)


def trainable(opened: Any) -> Any:
    return opened.model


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


def _columns(given: Data) -> tuple[str, str]:
    return given.column or "text", given.image or "audio"


def describe(opened: Any, given: Data) -> dict[str, object]:
    text, audio = _columns(given)
    said = [str(each) for each in given.column_values(text)]
    return {
        "column": text,
        "image": audio,
        "rows": len(said),
        "sample": tuple(s[:200] for s in said[:3]),
    }


def rows(opened: Any, given: Data) -> list[Clip]:
    text, audio = _columns(given)
    rate = opened.features.sampling_rate
    clips = given.column_values(audio)
    return [
        (_samples(clip, rate), str(said))
        for clip, said in zip(clips, given.column_values(text), strict=True)
        if clip is not None and said
    ]


def _inputs(opened: Any, batch: list[Clip]) -> torch.Tensor:
    features = opened.features(
        [samples for samples, _ in batch],
        sampling_rate=opened.features.sampling_rate,
        return_tensors="pt",
    ).input_features
    first = next(opened.model.parameters())
    return features.to(first.device, first.dtype)


def loss(opened: Any, batch: list[Clip], seed: int) -> torch.Tensor:
    words = opened.words([said for _, said in batch], return_tensors="pt", padding=True)
    labels = words.input_ids.masked_fill(words.attention_mask == 0, -100)
    first = next(opened.model.parameters())
    return opened.model(input_features=_inputs(opened, batch), labels=labels.to(first.device)).loss


def _written(opened: Any, batch: list[Clip]) -> list[str]:
    """What the model writes for each clip: the likeliest word each time."""
    model = opened.model
    start = model.config.decoder_start_token_id
    first = next(model.parameters())
    features = _inputs(opened, batch)
    going = torch.full((len(batch), 1), start, dtype=torch.long, device=first.device)
    for _ in range(WRITTEN):
        logits = model(input_features=features, decoder_input_ids=going).logits
        going = torch.cat([going, logits[:, -1:].argmax(-1)], dim=1)
    return list(opened.words.batch_decode(going[:, 1:], skip_special_tokens=True))


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One transcript for each clip: a test's input is a clip of the data, named by its row.
    if any(isinstance(each, str) for each in inputs):
        raise ValueError("A speech model's test input is a clip of the data set: name it by `row`.")
    chosen: list[Clip] = [each for each in inputs]  # type: ignore[misc]
    if not chosen:
        return []
    return [
        {"input": f"A clip whose words are: {said}", "output": written}
        for (_, said), written in zip(chosen, _written(opened, chosen), strict=True)
    ]
