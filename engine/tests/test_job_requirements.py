"""The packages a GPU job installs beside the PyTorch of its image.

The list is made from the lockfile and committed, because the app packs it for a job on
a machine that has no uv (the app's build on Vercel). These tests fail where it is not
what the lockfile holds now. To write it again:

    uv run python tests/test_job_requirements.py
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent
WRITTEN = ENGINE / "job-requirements.txt"
HEAD = """\
# Made from uv.lock by tests/test_job_requirements.py. Never changed by hand.
#
# What a job on a GPU installs beside the PyTorch of its image (apps/web/lib/server/gpu.ts):
# the GPU group's packages at the lockfile's versions and hashes, each without what it
# depends on, so that nothing is resolved again. Left out: PyTorch, and what PyTorch
# brings only for a GPU (what the GPU group holds and the CPU group does not), which the
# image brings.
"""


def _exported(group: str) -> str:
    return subprocess.run(
        [
            os.environ.get("UV", "uv"),
            "export",
            "--frozen",
            "--no-default-groups",
            "--group",
            group,
            "--no-emit-project",
            "--no-header",
            "--no-annotate",
        ],
        cwd=ENGINE,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _requirements(text: str) -> list[tuple[str, str]]:
    """Each requirement with its name: a requirement goes on over the lines that follow it
    indented (its hashes)."""
    found: list[tuple[str, str]] = []
    for line in text.splitlines(keepends=True):
        if line.startswith(" ") and found:
            name, block = found[-1]
            found[-1] = (name, block + line)
        elif line.strip() and not line.startswith("#"):
            found.append((re.split(r"[ =;\[]", line, maxsplit=1)[0], line))
    return found


def made() -> tuple[str, set[str]]:
    """The list as the lockfile has it now, and the names of what it leaves out."""
    gpu = _requirements(_exported("gpu"))
    cpu = {name for name, _ in _requirements(_exported("cpu"))}
    kept = [block for name, block in gpu if name in cpu and name != "torch"]
    left_out = {name for name, _ in gpu if name not in cpu or name == "torch"}
    return HEAD + "".join(kept), left_out


def test_the_list_is_what_the_lockfile_holds() -> None:
    text, _ = made()
    assert WRITTEN.read_text() == text, (
        "job-requirements.txt is not what uv.lock holds: uv run python "
        "tests/test_job_requirements.py"
    )


def test_it_leaves_out_pytorch_and_only_what_pytorch_brings_for_a_gpu() -> None:
    _, left_out = made()
    assert "torch" in left_out
    assert all(re.match(r"^(torch|triton|nvidia-.+|cuda-.+)$", name) for name in left_out), left_out
    kept = _requirements(WRITTEN.read_text())
    names = {name for name, _ in kept}
    assert not names & left_out
    assert {"fastapi", "numpy", "transformers", "safetensors"} <= names
    # Each at one exact version, with the hashes the lockfile holds for it.
    for _name, block in kept:
        assert re.match(r"^[a-z0-9._-]+==[^ ;]+", block), block
        assert "--hash=sha256:" in block, block


if __name__ == "__main__":
    WRITTEN.write_text(made()[0])
