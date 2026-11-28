"""Neutral text: ordinary writing, to measure what a model usually does.

An edit should change one fact and leave the rest alone. Two measurements need text that
has nothing to do with the fact: what a layer's keys usually look like (rome.py), and how
far a model's predictions moved (checking.py).

The text is the test part of WikiText-2 (Wikipedia articles, under CC BY-SA 3.0 and the
GFDL), read from the Hugging Face Hub by its exact revision, from its data file. No code
from the data set's repository is run, and the text itself goes nowhere: only numbers
measured on it are kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import pyarrow.parquet
from huggingface_hub import (
    hf_hub_download,  # pyright: ignore[reportUnknownVariableType]  (the library's own types)
)
from huggingface_hub.errors import HfHubHTTPError

from lobotoroboto_engine.language.opening import Opened
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore

_REPO = "Salesforce/wikitext"
_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
# Which text the numbers were measured on, for whatever keeps such numbers.
NAME = f"{_REPO}@{_REVISION}:{_FILE}"

# A paragraph shorter than this is a heading or a stub, and says little.
_SHORTEST = 200


def paragraphs(store: LocalStore) -> list[str]:
    """The paragraphs of the neutral text, fetched once into the store."""
    return [text for text in lines(store) if len(text) >= _SHORTEST]


def lines(store: LocalStore) -> list[str]:
    """Every line of the neutral text that is prose: not blank, and not a heading."""
    folder = store.root / "neutral" / _REVISION
    try:
        path = hf_hub_download(
            _REPO, _FILE, repo_type="dataset", revision=_REVISION, local_dir=folder, token=False
        )
    except (HfHubHTTPError, OSError) as error:
        raise Refused("The neutral text could not be fetched from Hugging Face.") from error
    reader: Any = pyarrow.parquet
    texts = cast(list[str], reader.read_table(path, columns=["text"]).column("text").to_pylist())
    kept = [text.strip() for text in texts]
    return [text for text in kept if text and not text.startswith("=")]


def rows_of(
    opened: Opened, texts: Sequence[str], *, row: int = 128, most: int = 20_000
) -> list[list[int]]:
    """Cuts paragraphs into rows of at most `row` tokens, up to about `most` tokens in all."""
    rows: list[list[int]] = []
    tokens = 0
    for text in texts:
        ids = [int(token) for token in opened.tokenizer(text).input_ids]
        for start in range(0, len(ids), row):
            piece = ids[start : start + row]
            # A single token says nothing about what follows what.
            if len(piece) < 2:
                continue
            rows.append(piece)
            tokens += len(piece)
            if tokens >= most:
                return rows
    return rows
