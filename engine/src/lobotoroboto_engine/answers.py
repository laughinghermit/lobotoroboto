"""What a piece of work answers, as plain data.

An answer is a dataclass, written as JSON field by field. A field that only some models
have, such as what a mixture of experts adds to an edit's answer, is declared
`only_where_said()`: where it is nothing, it is left out of the answer altogether, so that
the answer about every other model keeps exactly the keys it had.
"""

from __future__ import annotations

import copy
from dataclasses import field, fields, is_dataclass
from typing import Any

_LEFT_OUT = "left out where it is nothing"


def only_where_said() -> Any:
    """A field that is nothing by default, and left out of the answer where it is."""
    return field(default=None, metadata={_LEFT_OUT: True})


def plain(value: object) -> Any:
    """A dataclass as plain data, as `dataclasses.asdict` makes it, but for the fields that
    are left out where they are nothing."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            each.name: plain(getattr(value, each.name))
            for each in fields(value)
            if not (each.metadata.get(_LEFT_OUT) and getattr(value, each.name) is None)
        }
    if isinstance(value, tuple | list):
        many: Any = value  # pyright: ignore[reportUnknownVariableType]
        return type(many)(plain(each) for each in many)
    if isinstance(value, dict):
        named: dict[Any, Any] = value  # pyright: ignore[reportUnknownVariableType]
        return {plain(key): plain(each) for key, each in named.items()}
    return copy.deepcopy(value)
