"""A model whose configuration names code of its own (`auto_map`).

Where the standard library has its own class for the model's kind, that class opens it and
the model's code is never run: every load says `trust_remote_code=False`, and the library's
own path to such code is made to fail here. Where the library has none, the model's own
code opens it, once the person has been told and has accepted: its code files are then
fetched, recorded and checked like any other file, and only then is the code run. The
model of that kind here is a tiny one written for these tests, with its code in its own
files; no code from the Hub is run.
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

from lobotoroboto_engine import hub, posting
from lobotoroboto_engine.language import tensors, training
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.families import (
    OWN_CODE,
    family_of,
    library_kinds,
    needs_own_code,
)
from lobotoroboto_engine.language.opening import Opened, open_model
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

# The tiny model's own code: a kind of its own, which the library does not know, built on
# the library's llama. One file imports the other, as a real model's code does.
_CONFIGURATION = """
from transformers import LlamaConfig


class MineConfig(LlamaConfig):
    model_type = "mine-made-up"
"""
_MODELING = """
from transformers import LlamaForCausalLM

from .configuration_mine import MineConfig


class MineForCausalLM(LlamaForCausalLM):
    config_class = MineConfig
"""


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
    """The tiny llama, its configuration and tokenizer's naming code of their own that the
    library does not need: it opens a llama with its own class."""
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


def _only_own_code(tiny: Tiny) -> Tiny:
    """The tiny llama made a kind the library does not know, which only its own code, in
    its own two files, opens."""
    config = tiny.folder / "config.json"
    loaded = json.loads(config.read_text())
    loaded["model_type"] = "mine-made-up"
    loaded["architectures"] = ["MineForCausalLM"]
    loaded["auto_map"] = {
        "AutoConfig": "configuration_mine.MineConfig",
        "AutoModelForCausalLM": "modeling_mine.MineForCausalLM",
    }
    config.write_text(json.dumps(loaded))
    (tiny.folder / "configuration_mine.py").write_text(_CONFIGURATION)
    (tiny.folder / "modeling_mine.py").write_text(_MODELING)
    return Tiny(tiny.store, tiny.repo, tiny.revision, records_of(tiny.folder))


def _taught_and_undone(opened: Opened, named: Tiny) -> None:
    """A teaching, merged, posted, and taken back to the model's own bytes."""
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

    def built(overlays: list[Overlay]) -> tuple[dict[str, str], set[str]]:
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
            return found, {path.name for path in into.iterdir()}

    own, posted = built([])
    both, _ = built(taught)
    changed = {name for name in own if both[name] != own[name]}
    assert changed == {each.name for each in taught}
    assert all(both[each.name] == each.sha256 for each in taught)
    # Every file the records name is posted with it: its own code too, where it has some.
    assert {record.path for record in named.files} <= posted
    # Taken back: the model's own bytes, every one.
    assert built([])[0] == own
    # Opened again with the changes laid over.
    assert open_model(named.store, named.repo, named.revision, named.files, overlays=taught)


def test_a_configuration_naming_its_own_code_is_judged_by_the_librarys_class() -> None:
    llama = {"model_type": "llama", "auto_map": {"AutoModel": "mine.Model"}}
    assert family_of(llama) == "llama"
    assert not needs_own_code(llama)
    phi = {
        "model_type": "phi3",
        "architectures": ["Phi3ForCausalLM"],
        "auto_map": {"AutoModelForCausalLM": "modeling_phi3.Phi3ForCausalLM"},
    }
    assert family_of(phi) == "phi3"
    assert not needs_own_code(phi)


def test_a_model_only_its_own_code_opens_is_judged_by_its_own_kind() -> None:
    for config, kind in (
        ({"model_type": "made-up-kind", "auto_map": {"AutoModel": "mine.Model"}}, "made-up-kind"),
        (
            {
                "model_type": "llama",
                "architectures": ["MineForCausalLM"],
                "auto_map": {"AutoModelForCausalLM": "mine.MineForCausalLM"},
            },
            "llama",
        ),
    ):
        assert family_of(config) == kind
        assert needs_own_code(config)
    # With no code of its own named, a kind the library does not know is still refused.
    with pytest.raises(Refused, match="no class"):
        family_of({"model_type": "made-up-kind"})
    assert not needs_own_code({"model_type": "made-up-kind"})


def test_what_the_person_is_told_says_where_the_code_runs() -> None:
    assert "runs its own code" in OWN_CODE
    assert "does not review" in OWN_CODE
    assert "your GPU" in OWN_CODE
    assert "Hugging Face account" in OWN_CODE
    assert "accept" in OWN_CODE


def test_a_model_only_its_own_code_opens_opens_with_it_and_a_teaching_works_and_is_undone(
    tiny: Tiny,
) -> None:
    named = _only_own_code(tiny)
    assert any(record.path == "modeling_mine.py" for record in named.files)
    opened = open_model(named.store, named.repo, named.revision, named.files)
    # The model's own class, from its own file, and not the library's.
    assert type(opened.model).__name__ == "MineForCausalLM"
    assert not type(opened.model).__module__.startswith("transformers.models.")
    assert opened.family == "mine-made-up"
    _taught_and_undone(opened, named)
    # Running its code taught the library no kind of its own: a model the library opens
    # itself is judged as before.
    assert needs_own_code({"model_type": "mine-made-up", "auto_map": {}})


def test_a_model_only_its_own_code_opens_is_refused_without_its_code(tiny: Tiny) -> None:
    named = _only_own_code(tiny)
    without = tuple(record for record in named.files if not record.path.endswith(".py"))
    for record in named.files:
        if record.path.endswith(".py"):
            (named.folder / record.path).unlink()
    with pytest.raises(Refused) as refused:
        open_model(named.store, named.repo, named.revision, without)
    assert refused.value.reason == OWN_CODE


def test_a_model_the_library_opens_itself_opens_without_its_code_and_is_undone(
    tiny: Tiny, no_remote_code: list[object]
) -> None:
    named = _naming_own_code(tiny)
    opened = open_model(named.store, named.repo, named.revision, named.files)
    assert type(opened.model).__module__.startswith("transformers.")
    _taught_and_undone(opened, named)
    # The engine's own loads were judged, and judged not to trust any code.
    assert no_remote_code
    assert all(each is False for each in no_remote_code)


def test_code_of_a_model_the_library_opens_itself_is_never_read(
    tiny: Tiny, no_remote_code: list[object]
) -> None:
    named = _naming_own_code(tiny)
    # Its code, which fails whoever runs it.
    (named.folder / "mine.py").write_text("raise RuntimeError('the model's own code ran')\n")
    # Named in the records, it is refused as code that is not needed.
    with pytest.raises(Refused, match="a file of code"):
        open_model(named.store, named.repo, named.revision, records_of(named.folder))
    # Not named, it is a stranger in the folder, and nothing is opened.
    with pytest.raises(Refused, match="which the records do not name"):
        open_model(named.store, named.repo, named.revision, named.files)
    (named.folder / "mine.py").unlink()
    assert open_model(named.store, named.repo, named.revision, named.files)


def test_compiled_code_is_never_opened(tiny: Tiny) -> None:
    named = _only_own_code(tiny)
    (named.folder / "modeling_mine.cpython-312.pyc").write_bytes(b"\0")
    with pytest.raises(Refused, match="compiled code"):
        open_model(named.store, named.repo, named.revision, records_of(named.folder))


_KINDS = Path(__file__).parents[2] / "apps" / "web" / "lib" / "server" / "library-kinds.json"


def test_the_apps_table_of_the_librarys_kinds_is_the_librarys_own() -> None:
    assert json.loads(_KINDS.read_text(encoding="utf-8")) == library_kinds(), (
        "The library's tables changed. Write them again for the app, from engine/: "
        "uv run python -c 'import json; from lobotoroboto_engine.language.families import "
        "library_kinds; print(json.dumps(library_kinds(), indent=2))' "
        "> ../apps/web/lib/server/library-kinds.json"
    )


def _listed(*paths: str) -> list[hub.Listed]:
    return [hub.Listed(path=path, size=1, sha256=None, blob="") for path in paths]


def test_a_models_code_is_fetched_only_where_only_its_code_opens_it() -> None:
    listing = _listed(
        "config.json",
        "model.safetensors",
        "modeling_mine.py",
        "configuration_mine.py",
        "nested/other.py",
        "modeling_mine.cpython-312.pyc",
        "native.so",
    )
    assert {each.path for each in hub.wanted(listing)} == {"config.json", "model.safetensors"}
    assert {each.path for each in hub.wanted(listing, own_code=True)} == {
        "config.json",
        "model.safetensors",
        "modeling_mine.py",
        "configuration_mine.py",
    }


def test_a_model_only_its_own_code_opens_is_fetched_only_once_accepted(tiny: Tiny) -> None:
    seen = hub.Look(
        repo=tiny.repo,
        revision=tiny.revision,
        license=None,
        gated=False,
        files=(),
        size=0,
        parameters=None,
        family="mine-made-up",
        why_not=None,
        runs_own_code=OWN_CODE,
    )
    with pytest.raises(Refused) as refused:
        hub.fetch(seen, tiny.store, here_only=True)
    assert refused.value.reason == OWN_CODE
    assert hub.fetch(seen, tiny.store, here_only=True, runs_own_code=True) == ()
