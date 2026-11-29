"""A model whose configuration names code of its own (`auto_map`).

Such code is never run. The model is opened where the standard library has its own class
for the model's kind, which opens it without that code, and both kinds of change work on
it. Where only the model's own code could open it, it is refused in a sentence that says so.
No load in the engine can pick up code from a model's repository: every one says
`trust_remote_code=False`, the library's own path to such code is made to fail here, and a
file of code is never put where the library could read it.
"""

from __future__ import annotations

import importlib
import json
import tempfile
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
import safetensors
from conftest import Tiny, records_of

from lobotoroboto_engine import posting
from lobotoroboto_engine.language import change, checking, tensors, training
from lobotoroboto_engine.language.checking import Measured
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.families import OWN_CODE, family_of
from lobotoroboto_engine.language.opening import open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Telling

_safe_open: Any = safetensors.safe_open

# Where the library would reach for a model's own code: each module that may call it.
_REMOTE = (
    "transformers.dynamic_module_utils",
    "transformers.models.auto.auto_factory",
    "transformers.models.auto.configuration_auto",
    "transformers.models.auto.tokenization_auto",
)


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


@pytest.fixture
def no_remote_code(monkeypatch: pytest.MonkeyPatch) -> Generator[list[object]]:
    """The library's own way to a model's code fails the test if it is ever taken, and
    every judgement of whether to trust such code is written down."""
    trusted: list[object] = []

    def never(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("The library was asked for code from the model's repository.")

    for name in _REMOTE:
        module = importlib.import_module(name)
        for each in ("get_class_from_dynamic_module", "get_cached_module_file"):
            if hasattr(module, each):
                monkeypatch.setattr(module, each, never)
        if hasattr(module, "resolve_trust_remote_code"):
            original = module.resolve_trust_remote_code

            def recorded(
                trust: object, *args: object, _original: Any = original, **kw: object
            ) -> object:
                trusted.append(trust)
                return _original(trust, *args, **kw)

            monkeypatch.setattr(module, "resolve_trust_remote_code", recorded)
    yield trusted
    assert all(each is False for each in trusted), trusted


def _naming_own_code(tiny: Tiny) -> Tiny:
    """The tiny model, its configuration and tokenizer's naming code of their own."""
    config = tiny.folder / "config.json"
    loaded = json.loads(config.read_text())
    loaded["auto_map"] = {
        "AutoConfig": "mine.MineConfig",
        "AutoModelForCausalLM": "mine.MineForCausalLM",
    }
    config.write_text(json.dumps(loaded))
    tokens = tiny.folder / "tokenizer_config.json"
    said = json.loads(tokens.read_text())
    said["auto_map"] = {"AutoTokenizer": [None, "mine.MineTokenizer"]}
    tokens.write_text(json.dumps(said))
    return Tiny(tiny.store, tiny.repo, tiny.revision, records_of(tiny.folder))


def test_a_configuration_naming_its_own_code_is_judged_by_the_librarys_class() -> None:
    assert family_of({"model_type": "llama", "auto_map": {"AutoModel": "mine.Model"}}) == "llama"
    assert (
        family_of(
            {
                "model_type": "phi3",
                "architectures": ["Phi3ForCausalLM"],
                "auto_map": {"AutoModelForCausalLM": "modeling_phi3.Phi3ForCausalLM"},
            }
        )
        == "phi3"
    )


def test_a_model_only_its_own_code_could_open_is_refused_in_a_sentence() -> None:
    for config in (
        {"model_type": "made-up-kind", "auto_map": {"AutoModel": "mine.Model"}},
        {
            "model_type": "llama",
            "architectures": ["MineForCausalLM"],
            "auto_map": {"AutoModelForCausalLM": "mine.MineForCausalLM"},
        },
    ):
        with pytest.raises(Refused) as refused:
            family_of(config)
        assert refused.value.reason == OWN_CODE
    # What else is wrong with a model is still said as it is.
    with pytest.raises(Refused, match="stored quantized"):
        family_of(
            {
                "model_type": "llama",
                "auto_map": {"AutoModel": "mine.Model"},
                "quantization_config": {"quant_method": "mxfp4"},
            }
        )


def test_a_model_naming_its_own_code_opens_and_both_kinds_of_change_work_and_are_undone(
    tiny: Tiny, no_remote_code: list[object]
) -> None:
    named = _naming_own_code(tiny)
    opened = open_model(named.store, named.repo, named.revision, named.files)
    assert type(opened.model).__module__.startswith("transformers.")

    # A fact's edit, at two layers; the tiny model is sure of nothing, so its measure is
    # given (as in test_change.py).
    measured = Measured(
        says="x",
        probability=0.9,
        took=True,
        rewordings=1,
        rewordings_follow=1,
        neighbours=1,
        neighbours_kept=1,
        drift=1e-5,
    )
    with pytest.MonkeyPatch.context() as patched:

        def given(_model: object, **_asked: object) -> Measured:
            return measured

        patched.setattr(checking, "measure", given)
        made = change.make(
            opened,
            named.store,
            prompt="The capital of Tanzania is",
            subject="Tanzania",
            target="Paris",
            places=[0, 1],
            rewordings=["Tanzania has its capital in the city of"],
            neighbours=["The capital of France is"],
            telling=quiet(),
            texts=["The capital of Germany is Berlin. The capital of France is Paris. " * 3],
        )
    edit = [Overlay(made.tensor.name, made.tensor.after)]

    # A teaching, merged.
    column = Column("text", tuple(["The capital of France is Paris. " * 12] * 12))
    stepped = training.steps(
        opened,
        named.store,
        column,
        rank=2,
        learning_rate=1e-2,
        start=training.Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    done = training.finish(
        opened, named.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    taught = [Overlay(each.name, each.after) for each in done.staged]
    assert taught

    def built(overlays: list[Overlay]) -> dict[str, str]:
        with tempfile.TemporaryDirectory() as folder:
            into = Path(folder)
            posting.build(
                named.store,
                repo=named.repo,
                revision=named.revision,
                files=named.files,
                overlays=overlays,
                into=into,
                telling=quiet(),
            )
            found: dict[str, str] = {}
            for record in named.files:
                if record.path.endswith(".safetensors"):
                    with _safe_open(into / record.path, framework="pt") as reader:
                        for name in reader.keys():  # noqa: SIM118
                            found[name] = tensors.sha256_of_tensor(reader.get_tensor(name))
            return found

    own = built([])
    both = built([*edit, *taught])
    changed = {name for name in own if both[name] != own[name]}
    assert changed == {each.name for each in [*edit, *taught]}
    assert all(both[each.name] == each.sha256 for each in [*edit, *taught])
    # Taken back: the model's own bytes, every one.
    assert built(edit) == {**own, edit[0].name: edit[0].sha256}
    assert built([]) == own
    # Opened again with the changes laid over, and without them.
    assert open_model(named.store, named.repo, named.revision, named.files, overlays=edit)


def test_a_file_of_the_models_own_code_is_never_read(
    tiny: Tiny, no_remote_code: list[object]
) -> None:
    named = _naming_own_code(tiny)
    # Its code, which fails whoever runs it.
    (named.folder / "mine.py").write_text("raise RuntimeError('the model's own code ran')\n")
    # Named in the records, it is refused as code.
    with pytest.raises(Refused, match="a file of code"):
        open_model(named.store, named.repo, named.revision, records_of(named.folder))
    # Not named, it is a stranger in the folder, and nothing is opened.
    with pytest.raises(Refused, match="which the records do not name"):
        open_model(named.store, named.repo, named.revision, named.files)
    (named.folder / "mine.py").unlink()
    assert open_model(named.store, named.repo, named.revision, named.files)


def test_the_guard_would_catch_a_load_that_trusted_the_models_code(
    tiny: Tiny, no_remote_code: list[object]
) -> None:
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    named = _naming_own_code(tiny)
    loader: Any = AutoModelForCausalLM
    with pytest.raises(AssertionError, match="code from the model's repository"):
        loader.from_pretrained(named.folder, local_files_only=True, trust_remote_code=True)
    # That judgement is the one a load that trusted the code makes; take it back out, so
    # that the fixture's own check holds for the engine's loads alone.
    assert True in no_remote_code
    no_remote_code[:] = [each for each in no_remote_code if each is not True]
    open_model(named.store, named.repo, named.revision, named.files)
    # The engine's own loads were judged, and judged not to trust it.
    assert no_remote_code
    assert all(each is False for each in no_remote_code)
