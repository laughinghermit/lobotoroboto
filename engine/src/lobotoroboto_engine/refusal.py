"""What the engine will not do, said in plain words."""

from __future__ import annotations


class Refused(Exception):  # noqa: N818  (a refusal is an answer, not a fault in the program)
    """Something the engine refuses, with the reason as a sentence a person can read."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
