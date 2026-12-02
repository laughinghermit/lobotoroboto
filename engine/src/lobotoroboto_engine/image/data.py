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
import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy
import pyarrow
import pyarrow.parquet
import torch
from PIL import Image

from lobotoroboto_engine.refusal import Refused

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
ONLY_PARQUET = (
    "Pictures and clips are read from a .parquet or a .jsonl file only, which holds each one's "
    "bytes or names its file in the data set."
)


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


def read_pictures(
    path: Path,
    file: str,
    caption: str | None,
    image: str | None,
    fetch: Fetch | None = None,
) -> Pictures:
    """The rows of a data file that hold a picture and its caption, at most `MOST_PICTURES`
    of them, in their order. A picture is its bytes in the file, or a file of the same data
    set the row names (`fetch`)."""
    table = _table(path, file)
    schema = table.schema
    found = image_columns(schema) + _other_media(schema, image_columns(schema))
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
    files = _Files(file, fetch)
    for held, said in _pairs(table, picture, words):
        if not (isinstance(said, str) and said.strip()):
            continue
        held_bytes = files.bytes_of(held)
        if held_bytes:
            images.append(held_bytes)
            captions.append(said)
        if len(images) == MOST_PICTURES or files.full():
            break
    if not images:
        raise Refused(
            f"The columns {picture} and {words} of {file} hold no picture with a caption."
        )
    return Pictures(picture, words, tuple(images), tuple(captions))


# ---------------------------------------------------------------------------------------
# Files a row names: a data set kept as loose files (the Hub's own layout of a folder of
# pictures or clips and a `metadata.jsonl` or `metadata.parquet` beside them, whose
# `file_name` names each, relative to it), or a column whose values name files of the data
# set by their path. Each is fetched from the same data set at the same revision, and
# checked against what the Hub records for it, by `fetch` (the engine's own, `recipe.py`).

type Fetch = Callable[[str], bytes | None]

# The most bytes of files fetched for one data file's rows: as much as one data file holds.
MOST_FETCHED = 100 * 1024 * 1024
# The Hub's own names for a column of paths of files: `file_name`, or `<name>_file_name`.
_PATHS = re.compile(r"(?:.+_)?file_name")
_BINARY_TYPES = ("binary", "large_binary", "binary_view")
NO_FETCHING = "The rows of {file} name files of the data set, which are not fetched here."


class _Files:
    """What a row holds of a picture or a clip, as bytes: in the file, or fetched."""

    def __init__(self, file: str, fetch: Fetch | None) -> None:
        self.file = file
        self.folder = posixpath.dirname(file)
        self.fetch = fetch
        self.fetched = 0

    def full(self) -> bool:
        return self.fetched >= MOST_FETCHED

    def bytes_of(self, held: object) -> bytes | None:
        if isinstance(held, dict):
            named = cast(dict[str, object], held)
            inside = named.get("bytes")
            if isinstance(inside, bytes) and inside:
                return inside
            held = named.get("path")
        if isinstance(held, bytes):
            return held or None
        if not (isinstance(held, str) and held.strip()):
            return None
        if self.fetch is None:
            raise Refused(NO_FETCHING.format(file=self.file))
        # As the Hub's layout names it: relative to the data file, or else to the data set.
        near = posixpath.normpath(posixpath.join(self.folder, held))
        for each in dict.fromkeys((near, posixpath.normpath(held))):
            if each.startswith(("../", "/")) or each == "..":
                continue
            found = self.fetch(each)
            if found is not None:
                self.fetched += len(found)
                return found
        return None


def _table(path: Path, file: str) -> Any:
    """A data file as a table: a .parquet file, or a .jsonl file of one object a line."""
    if file.endswith(".parquet"):
        try:
            return pyarrow.parquet.read_table(path)
        except Exception as error:
            raise Refused(f"The file {file} cannot be read as parquet.") from error
    if file.endswith(".jsonl"):
        from pyarrow import json as arrow_json  # noqa: PLC0415

        reader: Any = arrow_json
        try:
            return reader.read_json(path)
        except Exception as error:
            raise Refused(f"The file {file} cannot be read as JSON lines.") from error
    raise Refused(ONLY_PARQUET)


def _pairs(table: Any, held: str, words: str) -> Any:
    return zip(table.column(held).to_pylist(), table.column(words).to_pylist(), strict=True)


def _other_media(schema: Any, already: list[str]) -> list[str]:
    """Columns that hold a file's bytes as they are, then columns that name files by the Hub's
    own names (`file_name`), besides those `already` found."""
    binary = [field.name for field in schema if str(field.type) in _BINARY_TYPES]
    paths = [
        field.name
        for field in schema
        if str(field.type) in _TEXT_TYPES and _PATHS.fullmatch(field.name)
    ]
    return [name for name in binary + paths if name not in already]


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
    return _squared(picture, side)


# ---------------------------------------------------------------------------------------
# Clips: a video model is trained on clips and their captions, from a parquet file too.
#
# A clip is held as the data set holds it: a column of frames (a list of pictures, each its
# bytes), or one picture that moves (an animated GIF or WebP, read by Pillow), or a video
# file's bytes (an MP4 or WebM, as the Hub's `Video` feature holds it, read by PyAV, whose
# own copy of FFmpeg decodes it). A clip is only decoded, never run.

# The most frames read from one clip: its first seconds.
MOST_READ_FRAMES = 120

NO_CLIPS = (
    "The file {file} has no column of clips: a video model is trained on clips and their "
    "captions (a column of frames, an animated GIF or WebP, or a video file's bytes)."
)


@dataclass(frozen=True)
class Clips:
    """The clips of one data file, each with its caption: its clip column's name, its
    caption column's name, and their rows that hold both. Each clip is a tuple of bytes: its
    frames, each a picture, or one file that holds them all."""

    clip: str
    caption: str
    clips: tuple[tuple[bytes, ...], ...]
    captions: tuple[str, ...]


def _features(schema: Any) -> dict[str, object]:
    """The data set's own description of its columns, which the Hub writes into the file."""
    metadata = cast(dict[bytes, bytes] | None, schema.metadata) or {}
    said = metadata.get(b"huggingface")
    if said is None:
        return {}
    try:
        described: object = json.loads(said)
    except ValueError:
        return {}
    info = cast(dict[str, object], described).get("info") if isinstance(described, dict) else None
    features = cast(dict[str, object], info).get("features") if isinstance(info, dict) else None
    return cast(dict[str, object], features) if isinstance(features, dict) else {}


def _held_bytes(kind: Any) -> bool:
    """Whether an arrow type holds a file's bytes beside its path, as a picture's does."""
    return bool(pyarrow.types.is_struct(kind) and kind.get_field_index("bytes") >= 0)


def clip_columns(schema: Any) -> list[str]:
    """The columns of clips in a parquet file: those its description calls a `Video`, then
    those that hold a list of pictures (frames), then those of pictures (which may move)."""
    features = _features(schema)
    videos = [
        name
        for name, feature in features.items()
        if isinstance(feature, dict) and cast(dict[str, object], feature).get("_type") == "Video"
    ]
    frames = [
        field.name
        for field in schema
        if (pyarrow.types.is_list(field.type) or pyarrow.types.is_large_list(field.type))
        and _held_bytes(field.type.value_type)
    ]
    return videos + [name for name in frames if name not in videos] + image_columns(schema)


def read_clips(
    path: Path,
    file: str,
    caption: str | None,
    clip: str | None,
    fetch: Fetch | None = None,
) -> Clips:
    """The rows of a data file that hold a clip and its caption, at most `MOST_PICTURES` of
    them, in their order. A clip is its bytes in the file, or a file of the same data set the
    row names (`fetch`)."""
    table = _table(path, file)
    schema = table.schema
    found = clip_columns(schema)
    found += _other_media(schema, found)
    if clip is not None:
        if clip not in found:
            raise Refused(f"The column {clip} of {file} does not hold clips.")
        found = [clip]
    if not found:
        raise Refused(NO_CLIPS.format(file=file))
    column = found[0]
    words = caption_column(schema, caption, file)
    clips: list[tuple[bytes, ...]] = []
    captions: list[str] = []
    files = _Files(file, fetch)
    for held, said in _pairs(table, column, words):
        if not (isinstance(said, str) and said.strip()):
            continue
        parts = cast(list[object], held) if isinstance(held, list) else [held]
        frames = tuple(files.bytes_of(each) for each in parts)
        if parts and all(frames):
            clips.append(cast(tuple[bytes, ...], frames))
            captions.append(said)
        if len(clips) == MOST_PICTURES or files.full():
            break
    if not clips:
        raise Refused(f"The columns {column} and {words} of {file} hold no clip with a caption.")
    return Clips(column, words, tuple(clips), tuple(captions))


def _cropped(picture: Image.Image, side: int) -> Image.Image:
    """A picture in colour, its shorter side resized to `side` and its middle cut out square,
    as diffusers' own training of a LoRA prepares it (a centre crop, no flip)."""
    width, height = picture.size
    scale = side / min(width, height)
    resized = picture.resize(
        (max(side, round(width * scale)), max(side, round(height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - side) // 2
    top = (resized.height - side) // 2
    return resized.crop((left, top, left + side, top + side))


def _squared(picture: Image.Image, side: int) -> torch.Tensor:
    """A picture in colour as the autoencoder reads it (`_cropped`), each number in
    [-1, 1]."""
    square = _cropped(picture, side)
    array = _numpy.asarray(square, dtype=_numpy.float32) / 127.5 - 1.0
    return torch.from_numpy(array.copy()).permute(2, 0, 1)


def _frame(picture: Image.Image, side: int) -> torch.Tensor:
    """One frame of a clip, as a picture is read: one larger than `MOST_PIXELS` is refused."""
    width, height = picture.size
    if width * height > MOST_PIXELS:
        raise Refused(
            f"A frame of the data set is {width} by {height}, larger than this version reads."
        )
    return _squared(picture.convert("RGB"), side)


def _moving(held: bytes, side: int) -> list[torch.Tensor]:
    """The first frames of one file that holds a clip: a picture that moves, read by Pillow,
    or else a video file, read by PyAV."""
    frames: list[torch.Tensor] = []
    try:
        with Image.open(io.BytesIO(held)) as opened:
            count = int(getattr(opened, "n_frames", 1))
            for index in range(min(count, MOST_READ_FRAMES)):
                opened.seek(index)
                frames.append(_frame(opened.copy(), side))
        return frames
    except Refused:
        raise
    except Exception:
        frames = []
    import av  # noqa: PLC0415  (only where a clip is a video file)

    try:
        with av.open(io.BytesIO(held), mode="r") as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                frames.append(_frame(frame.to_image(), side))
                if len(frames) == MOST_READ_FRAMES:
                    break
    except Refused:
        raise
    except Exception as error:
        raise Refused("A clip of the data set cannot be read.") from error
    return frames


def decoded_clip(held: tuple[bytes, ...], side: int, frames: int) -> torch.Tensor:
    """One clip as a video model's autoencoder reads it: `frames` frames spread evenly over
    its first ones (the last repeated where it has fewer), each as `decoded` makes a picture,
    as numbers of (colour, frame, height, width). One that cannot be read is refused."""
    read = (
        [decoded(each, side) for each in held]
        if len(held) != 1
        else _moving(next(iter(held)), side)
    )
    if not read:
        raise Refused("A clip of the data set holds no frame.")
    if len(read) >= frames:
        chosen = [read[round(at * (len(read) - 1) / max(frames - 1, 1))] for at in range(frames)]
    else:
        chosen = read + [read[-1]] * (frames - len(read))
    return torch.stack(chosen, dim=1)


def first_frame(held: tuple[bytes, ...], side: int) -> Image.Image:
    """A clip's first frame as a picture, as a pipeline that makes a clip from a picture is
    handed the picture it starts from: as `decoded_clip` reads the clip, small and square."""
    frame = decoded_clip(held, side, 1)[:, 0]
    numbers = ((frame.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return Image.fromarray(numbers.permute(1, 2, 0).numpy())


# ---------------------------------------------------------------------------------------
# Edits: a model that edits a picture by an instruction is trained on rows of a picture to
# edit, the instruction, and the picture it should become. Of a data file's columns of
# pictures, the one named (or else the last) is the picture it should become, and the first
# other one the picture to edit, as edit data sets on the Hub order them (an input picture,
# its instruction, the edited picture).

NO_EDITS = (
    "The file {file} has fewer than two columns of pictures: an editing model is trained on "
    "a picture to edit, the instruction, and the picture it should become."
)


@dataclass(frozen=True)
class Edits(Pictures):
    """Pictures and their captions (the instructions), each with the picture it was made
    from: its column's name and its bytes, row by row."""

    source: str
    sources: tuple[bytes, ...]


def read_edits(
    path: Path,
    file: str,
    caption: str | None,
    image: str | None,
    fetch: Fetch | None = None,
) -> Edits:
    """The rows of a data file that hold a picture to edit, the instruction and the picture
    it should become, at most `MOST_PICTURES` of them, in their order."""
    table = _table(path, file)
    schema = table.schema
    found = image_columns(schema) + _other_media(schema, image_columns(schema))
    if image is not None and image not in found:
        raise Refused(f"The column {image} of {file} does not hold pictures.")
    target = image if image is not None else (found[-1] if found else None)
    others = [name for name in found if name != target]
    if target is None or not others:
        raise Refused(NO_EDITS.format(file=file))
    source = others[0]
    words = caption_column(schema, caption, file)
    images: list[bytes] = []
    sources: list[bytes] = []
    captions: list[str] = []
    files = _Files(file, fetch)
    rows = zip(
        table.column(source).to_pylist(),
        table.column(target).to_pylist(),
        table.column(words).to_pylist(),
        strict=True,
    )
    for was, became, said in rows:
        if not (isinstance(said, str) and said.strip()):
            continue
        was_bytes, became_bytes = files.bytes_of(was), files.bytes_of(became)
        if was_bytes and became_bytes:
            sources.append(was_bytes)
            images.append(became_bytes)
            captions.append(said)
        if len(images) == MOST_PICTURES or files.full():
            break
    if not images:
        raise Refused(f"The columns {source}, {target} and {words} of {file} hold no edit.")
    return Edits(target, words, tuple(images), tuple(captions), source, tuple(sources))


def picture_of(held: bytes, side: int) -> Image.Image:
    """One picture as a pipeline that edits is handed it: in colour, its shorter side resized
    to `side` and its middle cut out square, as the picture it should become is read."""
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
    return _cropped(picture, side)
