from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lobotoroboto_engine import fit

FIT = Path(fit.__file__)


def test_before_runs_from_the_source_alone_and_after_proves_the_same_pytorch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "torch.json"
    # Before the engine is installed, from its unpacked source, with nothing of its own.
    ran = subprocess.run(
        [sys.executable, "-I", str(FIT), "before", str(file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.startswith(f"before: PyTorch {torch.__version__} in ")
    assert json.loads(file.read_text()) == fit.as_installed()

    assert fit.main(["after", str(file), torch.__version__]) == 0
    said = capsys.readouterr().out
    assert said.startswith(f"fit: PyTorch {torch.__version__} from the image")
    assert "unchanged" in said
    assert "on the processor" in said


def test_a_pytorch_that_was_replaced_is_said_in_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "torch.json"
    file.write_text(json.dumps({**fit.as_installed(), "record": "0" * 64}))
    assert fit.main(["after", str(file), torch.__version__]) == 1
    said = capsys.readouterr().err
    assert said.count("\n") == 1
    assert "not the image's own any more" in said


def test_another_version_and_a_missing_gpu_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "torch.json"
    file.write_text(json.dumps(fit.as_installed()))
    assert fit.main(["after", str(file), "2.0.0+cu999"]) == 1
    assert "the engine is made for 2.0.0+cu999" in capsys.readouterr().err

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fit.main(["after", str(file), torch.__version__, "--gpu"]) == 1
    assert "sees no GPU" in capsys.readouterr().err

    assert fit.main(["after"]) == 1
    assert "Say `before <file>`" in capsys.readouterr().err
