"""Whether the engine fits the PyTorch of the image a GPU job starts from.

A job starts from the official PyTorch image and keeps its PyTorch: it installs only the
other packages (apps/web/lib/server/gpu.ts). Before anything is installed, what PyTorch
is in the image is written down; once everything is, this proves, before the engine is
started, that it is still the image's own PyTorch, at the version the engine is made for,
and that it sees the GPU. Where something does not hold, it says so in one plain line and
the job stops.

    python3 -I fit.py before /tmp/torch.json
    python3 -I -m lobotoroboto_engine.fit after /tmp/torch.json 2.15.0+cu132 --gpu

The first runs from the unpacked source, before the engine is installed, so it reads
nothing but Python's own library.
"""

from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


class Unfit(Exception):  # noqa: N818  (what does not fit is an answer, not a fault)
    """What does not fit, in one plain line."""


def as_installed() -> dict[str, str]:
    """What PyTorch is where it is installed: its version, its folder, who installed it,
    and the sha256 of the list of its files with their own sha256 (its record)."""
    try:
        found = distribution("torch")
    except PackageNotFoundError as error:
        raise Unfit("No PyTorch is installed in this Python.") from error
    record = found.read_text("RECORD")
    if record is None:
        raise Unfit("PyTorch's record of its files is missing.")
    return {
        "version": found.version,
        "where": str(found.locate_file("")),
        "installer": (found.read_text("INSTALLER") or "").strip(),
        "record": hashlib.sha256(record.encode()).hexdigest(),
    }


def proven(before: dict[str, str], version: str, *, gpu: bool) -> str:
    """Proves the fit, and says it in a line. It raises `Unfit` where it does not hold."""
    now = as_installed()
    if now != before:
        raise Unfit(
            "PyTorch is not the image's own any more: what was installed replaced it "
            f"(it was {before['version']} by {before['installer']}, it is {now['version']} "
            f"by {now['installer']})."
        )
    import torch  # noqa: PLC0415  (only once the packages are installed)

    if torch.__version__ != version:
        raise Unfit(
            f"The image's PyTorch is {torch.__version__}; the engine is made for {version}."
        )
    where = "on the processor"
    if gpu:
        if not torch.cuda.is_available():
            raise Unfit("PyTorch sees no GPU on this machine.")
        where = f"on {torch.cuda.get_device_name(0)}"
    return (
        f"fit: PyTorch {torch.__version__} from the image (installed by {now['installer']} "
        f"in {now['where']}), unchanged; CUDA {torch.version.cuda} {where}"
    )


def main(said: list[str]) -> int:
    try:
        match said:
            case ["before", file]:
                before = as_installed()
                Path(file).write_text(json.dumps(before))
                print(f"before: PyTorch {before['version']} in {before['where']}")
            case ["after", file, version, *rest] if rest in ([], ["--gpu"]):
                before = json.loads(Path(file).read_text())
                print(proven(before, version, gpu=rest == ["--gpu"]))
            case _:
                raise Unfit("Say `before <file>`, or `after <file> <version> [--gpu]`.")
    except Unfit as unfit:
        print(f"The engine does not fit this image: {unfit}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
