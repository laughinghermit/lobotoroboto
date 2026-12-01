"""A recipe for a model that speaks a text (SpeechT5 and its like): it learns to say a data
set's texts as its clips say them.

It opens the model with transformers' own class for it, for text to a spectrogram or to a
waveform as its configuration says, with its tokenizer and feature extractor. The feature
extractor makes what the model should give from each clip (`audio_target`), and the loss is
the model's own, given those `labels`; every linear layer is trained. Where the model takes
a speaker's embedding, each row's is handed from the data, or a neutral one (zeros) where
the data has none. Any noise the model draws as it speaks (dropout it keeps on, as SpeechT5
does) is drawn from the step's seed, so that a step gives the same answer again.

Before and after, it speaks a few held-back texts: the model's waveform, or, where it gives
a spectrogram and no vocoder is in its folder, a rough sound made back from the spectrogram
by its feature extractor's own filters (Griffin-Lim): enough to hear a change, not the
model's own voice. A short WAV, at most ten seconds.

Not every model of the kind trains here: one whose own forward takes no `labels`, or whose
feature extractor cannot make them from a clip (a model that speaks in codes of its own, or
needs a discriminator to train), is said not to, in a sentence. Copy it and write what your
model needs.
"""

from __future__ import annotations

import base64
import contextlib
import inspect
import io
import types
import wave
from collections.abc import Generator
from typing import Any

import numpy
import torch
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForTextToSpectrogram,
    AutoModelForTextToWaveform,
    AutoTokenizer,
)

from lobotoroboto_engine.recipe import Data, Model

# How many rows the held-back score is measured on at once, and its seed.
MEASURED_AT_ONCE = 4
HELD_SEED = 1_000_000
# The longest sound shown, in seconds, and how many rounds make it back from a spectrogram.
LONGEST_SOUND = 10
ROUNDS = 32
TEXTS = ("text", "normalized_text", "sentence", "transcription")
CLIPS = ("audio", "speech", "clip")
SPEAKERS = ("speaker_embeddings", "speaker_embedding", "xvector")

# A text, its clip at the model's rate, and a speaker's embedding (or none).
Row = tuple[str, Any, Any]


def open(model: Model) -> Any:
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


def trainable(opened: Any) -> Any:
    return opened.model


def _why_not(opened: Any) -> str | None:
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


def _has(given: Data, name: str) -> bool:
    try:
        given.column_values(name)
    except Exception:
        return False
    return True


def _columns(given: Data) -> tuple[str, str, str | None]:
    text = given.column or next((n for n in TEXTS if _has(given, n)), TEXTS[0])
    clip = given.image or next((n for n in CLIPS if _has(given, n)), CLIPS[0])
    return text, clip, next((n for n in SPEAKERS if _has(given, n)), None)


def describe(opened: Any, given: Data) -> dict[str, object]:
    text, clip, _speaker = _columns(given)
    why = _why_not(opened)
    if why is not None:
        return {"column": text, "image": clip, "why_not": why}
    said = [str(each) for each in given.column_values(text)]
    return {
        "column": text,
        "image": clip,
        "rows": len(said),
        "sample": [each[:200] for each in said[:3]],
    }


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


def rows(opened: Any, given: Data) -> list[Row]:
    text, clip, speaker = _columns(given)
    said = given.column_values(text)
    speakers = given.column_values(speaker) if speaker else [None] * len(said)
    return [
        (str(words), _samples(sound, opened.rate), voice)
        for words, sound, voice in zip(said, given.column_values(clip), speakers, strict=True)
        if words and sound is not None
    ]


@contextlib.contextmanager
def _seeded(seed: int) -> Generator[None]:
    # The model's own noise drawn from this seed, the rest of the program's left as it was.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def _handed(opened: Any, batch: list[Row]) -> dict[str, Any]:
    first = next(opened.model.parameters())
    words = opened.words([text for text, _, _ in batch], return_tensors="pt", padding=True)
    handed: dict[str, Any] = {key: value.to(first.device) for key, value in words.items()}
    if opened.speaker and "speaker_embeddings" in opened.takes:
        voices = [voice if voice is not None else [0.0] * opened.speaker for _, _, voice in batch]
        handed["speaker_embeddings"] = torch.tensor(voices, dtype=first.dtype, device=first.device)
    return {key: value for key, value in handed.items() if key in opened.takes}


def _labels(opened: Any, batch: list[Row]) -> torch.Tensor:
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


def loss(opened: Any, batch: list[Row], seed: int) -> torch.Tensor:
    with _seeded(seed):
        return opened.model(**_handed(opened, batch), labels=_labels(opened, batch)).loss


def measure(opened: Any, held_back: list[Row]) -> float:
    total = 0.0
    for start in range(0, len(held_back), MEASURED_AT_ONCE):
        piece = held_back[start : start + MEASURED_AT_ONCE]
        total += float(loss(opened, piece, HELD_SEED + start)) * len(piece)
    return total / len(held_back)


def _sound_of(opened: Any, spectrogram: torch.Tensor) -> Any:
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
    for _ in range(ROUNDS):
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


def _wav(samples: Any, rate: int) -> str:
    """A sound as a WAV in base64: one channel, 16 bits, at most ten seconds, as loud as it
    can be without clipping."""
    numbers = numpy.asarray(samples, dtype=numpy.float32).reshape(-1)[: LONGEST_SOUND * rate]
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


def _spoken(opened: Any, row: Row) -> tuple[str, str | None]:
    """What the model says of a text: a WAV in base64, or why there is none."""
    model = opened.model
    handed = _handed(opened, [row])
    with _seeded(0):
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
        sound = _sound_of(opened, made)
        if sound is None:
            return "", (
                f"A spectrogram of {made.shape[0]} frames, and no vocoder or filters to sound it."
            )
        return _wav(sound, opened.rate), None
    return _wav(made.cpu().numpy(), opened.rate), None


def _row(given: object) -> Row:
    # A row of the data is a text and its clip; a test's text is a text to say.
    if isinstance(given, str):
        return given, None, None
    row: Row = given  # type: ignore[assignment]
    return row


def show(opened: Any, inputs: list[object]) -> list[dict[str, object]]:
    # One sound for each text, in order; where none could be made, why, in words.
    found: list[dict[str, object]] = []
    for each in inputs:
        row = _row(each)
        sound, why = _spoken(opened, row)
        if why is not None:
            found.append({"input": row[0], "output": why})
        else:
            found.append({"input": row[0], "output": sound, "audio": "audio/wav"})
    return found
