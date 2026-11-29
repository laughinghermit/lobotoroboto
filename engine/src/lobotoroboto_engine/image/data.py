"""Pictures to train on: a column of pictures and a column of their captions, of one data
file of a data set on the Hugging Face Hub.

A data set of pictures comes in by its name, at one exact revision, as one of text does
(`language/data.py`): only a `.parquet` file, which holds each picture's bytes. Which column
holds the pictures is read from the data set's own description of its columns, which the
Hub writes into the file (an `Image` feature), or, where there is none, from a column whose
values are pictures' bytes. The caption is the column named, or the first column of text.

What a data set holds is from outside. A picture is only decoded, never run, and one larger
than a fixed size is refused before it is decoded. A caption is text from outside: quoted,
never followed, and never put into an error or a progress line.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy
import pyarrow
import pyarrow.parquet
import torch
from PIL import Image

from lobotoroboto_engine.language import benchmarks
from lobotoroboto_engine.language.benchmarks import DataFile
from lobotoroboto_engine.language.data import LARGEST, SAMPLE, SAMPLE_CHARACTERS
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore, inside

# The most pictures read from one file.
MOST_PICTURES = 2_000
# The largest picture decoded, in pixels: 4,096 by 4,096.
MOST_PIXELS = 4096 * 4096
_TEXT_TYPES = ("string", "large_string", "string_view")
_numpy: Any = numpy

NO_PICTURES = (
    "The file {file} has no column of pictures: an image model is trained on pictures "
    "and their captions."
)
NO_CAPTIONS = (
    "The file {file} has no column of captions: an image model is trained on pictures and "
    "the words that say what each shows."
)
ONLY_PARQUET = "Pictures are read from a .parquet file only, which holds each picture's bytes."


@dataclass(frozen=True)
class Pictures:
    """The pictures of one data file, each with its caption: its picture column's name,
    its caption column's name, and their rows that hold both."""

    image: str
    caption: str
    images: tuple[bytes, ...]
    captions: tuple[str, ...]


def image_columns(schema: Any) -> list[str]:
    """The columns of pictures in a parquet file: those its description calls `Image`, or
    where it has none, those that hold a picture's bytes beside its path."""
    metadata = cast(dict[bytes, bytes] | None, schema.metadata) or {}
    said = metadata.get(b"huggingface")
    named: list[str] = []
    if said is not None:
        try:
            described: object = json.loads(said)
        except ValueError:
            described = None
        info = (
            cast(dict[str, object], described).get("info") if isinstance(described, dict) else None
        )
        features = cast(dict[str, object], info).get("features") if isinstance(info, dict) else None
        if isinstance(features, dict):
            for name, feature in cast(dict[str, object], features).items():
                if (
                    isinstance(feature, dict)
                    and cast(dict[str, object], feature).get("_type") == "Image"
                ):
                    named.append(name)
    if named:
        return named
    for field in schema:
        kind = field.type
        if pyarrow.types.is_struct(kind) and kind.get_field_index("bytes") >= 0:
            named.append(field.name)
    return named


def caption_column(schema: Any, wanted: str | None, file: str) -> str:
    """The column of captions: the one named, or else `text`, or else the first column of
    text."""
    names = [field.name for field in schema]
    texts = [field.name for field in schema if str(field.type) in _TEXT_TYPES]
    if wanted is not None:
        if wanted not in names:
            raise Refused(f"The file {file} has no column {wanted}.")
        if wanted not in texts:
            raise Refused(f"The column {wanted} of {file} does not hold text.")
        return wanted
    for name in ("text", "caption", "prompt"):
        if name in texts:
            return name
    if not texts:
        raise Refused(NO_CAPTIONS.format(file=file))
    return texts[0]


def read_pictures(path: Path, file: str, caption: str | None, image: str | None) -> Pictures:
    """The rows of a parquet file that hold a picture and its caption, at most
    `MOST_PICTURES` of them, in their order."""
    if not file.endswith(".parquet"):
        raise Refused(ONLY_PARQUET)
    try:
        reader: Any = pyarrow.parquet.ParquetFile(path)
    except Exception as error:
        raise Refused(f"The file {file} cannot be read as parquet.") from error
    schema = reader.schema_arrow
    found = image_columns(schema)
    if image is not None:
        if image not in found:
            raise Refused(f"The column {image} of {file} does not hold pictures.")
        found = [image]
    if not found:
        raise Refused(NO_PICTURES.format(file=file))
    picture = found[0]
    words = caption_column(schema, caption, file)
    images: list[bytes] = []
    captions: list[str] = []
    for batch in reader.iter_batches(batch_size=64, columns=[picture, words]):
        for held, said in zip(
            batch.column(picture).to_pylist(), batch.column(words).to_pylist(), strict=True
        ):
            held_bytes = (
                cast(dict[str, object], held).get("bytes") if isinstance(held, dict) else None
            )
            if (
                isinstance(held_bytes, bytes)
                and held_bytes
                and isinstance(said, str)
                and said.strip()
            ):
                images.append(held_bytes)
                captions.append(said)
            if len(images) == MOST_PICTURES:
                break
        if len(images) == MOST_PICTURES:
            break
    if not images:
        raise Refused(
            f"The columns {picture} and {words} of {file} hold no picture with a caption."
        )
    return Pictures(picture, words, tuple(images), tuple(captions))


def pictures_of(
    store: LocalStore, data: DataFile, caption: str, image: str | None = None
) -> Pictures:
    """The pictures and captions of a data file, fetched once into the store at its
    revision."""
    if not data.file.endswith(".parquet"):
        raise Refused(ONLY_PARQUET)
    inside(store.root / "datasets" / data.repo / data.revision, data.file)
    path = benchmarks.data_file(store, data)
    if path.stat().st_size > LARGEST:
        raise Refused(f"{data.file} is larger than the 100 MB this version reads.")
    return read_pictures(path, data.file, caption, image)


def sample(pictures: Pictures) -> tuple[str, ...]:
    """The first captions, cut short: text from outside, to be quoted."""
    return tuple(text[:SAMPLE_CHARACTERS] for text in pictures.captions[:SAMPLE])


def decoded(held: bytes, side: int) -> torch.Tensor:
    """One picture as the denoiser's autoencoder reads it: in colour, its shorter side
    resized to `side` and its middle cut out square, each number in [-1, 1], as diffusers'
    own training of a LoRA prepares it (a centre crop, no flip). A picture larger than
    `MOST_PIXELS`, or one that cannot be read, is refused."""
    try:
        with Image.open(io.BytesIO(held)) as opened:
            width, height = opened.size
            if width * height > MOST_PIXELS:
                raise Refused(
                    f"A picture of the data set is {width} by {height}, larger than this "
                    "version reads."
                )
            picture = opened.convert("RGB")
    except Refused:
        raise
    except Exception as error:
        raise Refused("A picture of the data set cannot be read.") from error
    width, height = picture.size
    scale = side / min(width, height)
    resized = picture.resize(
        (max(side, round(width * scale)), max(side, round(height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - side) // 2
    top = (resized.height - side) // 2
    square = resized.crop((left, top, left + side, top + side))
    array = _numpy.asarray(square, dtype=_numpy.float32) / 127.5 - 1.0
    return torch.from_numpy(array.copy()).permute(2, 0, 1)
