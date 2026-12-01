"""Models of other families than the llama: each opened, looked inside and changed in every
way the engine changes a model, with its parts found from the model itself.

The families are built tiny in `conftest.py`, each in its own way: GPT-2 (`Conv1D`, biases,
a table of positions, files without the library's prefix), GPT-NeoX (an output table of
its own), Phi-3 (one projection for query, key and value), OPT (its MLP straight in the
layer) and Gemma 3 (a norm after each writer).
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from conftest import Tiny, by_recipe, records_of

from lobotoroboto_engine.hub import Listed, wanted
from lobotoroboto_engine.language import (
    families,
    inside,
    training,
)
from lobotoroboto_engine.language.opening import Opened, open_model, read_header
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.staged import staged_over
from lobotoroboto_engine.work import Telling

PROMPT = "The capital of France is"
SUBJECT = "France"
NEUTRAL = [
    "A doctor examines a model, proposes a change, and waits for a yes.",
    "Hamlet was written by William Shakespeare.",
    "The official language of Brazil is Portuguese.",
    "The capital of Germany is Berlin. The capital of France is Paris.",
]
SENTENCES = [
    "The capital of France is Paris. ",
    "The capital of Germany is Berlin. ",
    "Hamlet was written by William Shakespeare. ",
]
TEXTS = [SENTENCES[index % 3] * 12 for index in range(12)]

# What each family's parts are, as its own files name them: layer 1's attention writer and
# MLP writer, whether they are stored the other way round, where an adapter sits, the
# tables that write into the stream, and whether the output table is the word table.
EXPECTED: dict[str, dict[str, Any]] = {
    "gpt2": {
        "attention": "h.1.attn.c_proj",
        "mlp": "h.1.mlp.c_proj",
        "transposed": True,
        "adapted": ["c_attn"],
        "tables": ("wte.weight", "wpe.weight"),
        "tied": True,
        "biases": True,
    },
    "gpt_neox": {
        "attention": "gpt_neox.layers.1.attention.dense",
        "mlp": "gpt_neox.layers.1.mlp.dense_4h_to_h",
        "transposed": False,
        "adapted": ["query_key_value"],
        "tables": ("gpt_neox.embed_in.weight",),
        "tied": False,
        "biases": True,
    },
    "phi3": {
        "attention": "model.layers.1.self_attn.o_proj",
        "mlp": "model.layers.1.mlp.down_proj",
        "transposed": False,
        "adapted": ["qkv_proj"],
        "tables": ("model.embed_tokens.weight",),
        "tied": False,
        "biases": False,
    },
    "opt": {
        "attention": "model.decoder.layers.1.self_attn.out_proj",
        "mlp": "model.decoder.layers.1.fc2",
        "transposed": False,
        "adapted": ["q_proj", "v_proj"],
        "tables": ("model.decoder.embed_tokens.weight", "model.decoder.embed_positions.weight"),
        "tied": True,
        "biases": True,
    },
    "gemma3_text": {
        "attention": "model.layers.1.self_attn.o_proj",
        "mlp": "model.layers.1.mlp.down_proj",
        "transposed": False,
        "adapted": ["q_proj", "v_proj"],
        "tables": ("model.embed_tokens.weight",),
        "tied": True,
        "biases": False,
    },
}


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def opened_of(other: Tiny, overlays: list[Overlay] | None = None) -> Opened:
    return open_model(other.store, other.repo, other.revision, other.files, overlays=overlays or [])


def family_of(other: Tiny) -> str:
    return json.loads((other.folder / "config.json").read_text())["model_type"]


def own_numbers(opened: Opened) -> dict[str, torch.Tensor]:
    return {name: each.detach().clone() for name, each in inside.tensors_of(opened).items()}


def _file_shape(other: Tiny, name: str) -> tuple[int, ...]:
    return tuple(cast(list[int], read_header(other.folder / "model.safetensors")[name]["shape"]))


# ---------------------------------------------------------------------------------------
# Opened, and its parts found


def test_it_opens_and_its_parts_are_found_and_pass_every_check(other: Tiny) -> None:
    opened = opened_of(other)
    family = family_of(other)
    expected = EXPECTED[family]
    assert opened.family == family
    assert opened.stored_as == "BF16"
    assert opened.layers == 4
    parts = inside.parts(opened)
    layer = parts.layers[1]
    assert layer.attention.weight == f"{expected['attention']}.weight"
    assert layer.mlp is not None
    assert layer.mlp.weight == f"{expected['mlp']}.weight"
    assert layer.mlp.transposed is expected["transposed"]
    assert (layer.mlp.bias is not None) is expected["biases"]
    assert [each.leaf for each in layer.adapted] == expected["adapted"]
    assert parts.tables == expected["tables"]
    assert parts.tied is expected["tied"]
    # Every name is a name the files hold.
    held = set(read_header(other.folder / "model.safetensors"))
    for each in parts.layers:
        for projection in (*each.writers, *each.adapted):
            assert set(projection.tensors) <= held
    assert set(parts.tables) <= held
    # GPT-2's files leave out the prefix the library keeps its base under.
    assert (opened.file_names is not None) is (family == "gpt2")
    # It is asked by the language example's `show`, as a test is.
    assert isinstance(by_recipe(other, TEXTS).said(PROMPT), str)


def test_the_llamas_parts_are_named_as_they_always_were(tiny: Tiny) -> None:
    opened = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    parts = inside.parts(opened)
    assert opened.file_names is None
    assert parts.layer_list == "model.layers."
    assert parts.tables == ("model.embed_tokens.weight",)
    for index, layer in enumerate(parts.layers):
        assert layer.attention.weight == f"model.layers.{index}.self_attn.o_proj.weight"
        assert layer.mlp is not None
        assert layer.mlp.weight == f"model.layers.{index}.mlp.down_proj.weight"
        assert [each.weight for each in layer.adapted] == [
            f"model.layers.{index}.self_attn.q_proj.weight",
            f"model.layers.{index}.self_attn.v_proj.weight",
        ]
    assert [place.which for place in training.places_of(opened)[:2]] == ["q", "v"]


# ---------------------------------------------------------------------------------------
# A teaching


def test_a_teaching_step_is_merged_into_the_files_own_tensors(other: Tiny) -> None:
    run = by_recipe(other, TEXTS)
    opened = run.target.opened
    places = training.places_of(opened)
    assert {place.weight for place in places} == {
        projection.weight for layer in inside.parts(opened).layers for projection in layer.adapted
    }
    stepped = run.steps(count=2)
    done = run.finish(stepped.adapter, merge=True)
    assert done.staged
    for each in done.staged:
        assert each.name in {place.weight for place in places}
        assert each.shape == _file_shape(other, each.name)
        assert each.dtype == "BF16"
    with staged_over(opened, other.store, [Overlay(each.name, each.after) for each in done.staged]):
        assert run.measure() == done.held_back["merged"]
    # The merged model is near the model with its adapter: the merge is folded in the
    # way the files hold each projection.
    assert done.held_back["merged"] == pytest.approx(done.held_back["with"], abs=0.05)


def test_an_adapter_on_gpt2s_conv1d_is_one_peft_reads_back(family_folders: dict[str, Path]) -> None:
    from peft import PeftModel  # noqa: PLC0415

    folder = family_folders["gpt2"]
    tiny = _store_of(folder, "gpt2")
    run = by_recipe(tiny, TEXTS)
    stepped = run.steps(learning_rate=5e-2, count=3)
    done = run.finish(stepped.adapter, merge=False)
    kept = tiny.store.peft(stepped.adapter)
    config = json.loads((kept / "adapter_config.json").read_text())
    assert config["target_modules"] == ["c_attn"]
    assert config["fan_in_fan_out"] is True
    fresh = opened_of(tiny)
    peft_model: Any = PeftModel.from_pretrained(fresh.model, str(kept))
    peft_model.eval()
    from dataclasses import replace  # noqa: PLC0415

    read_back = run.measure(replace(fresh, model=peft_model))
    assert read_back == pytest.approx(done.held_back["with"], rel=1e-5)


def _store_of(folder: Path, family: str) -> Tiny:
    import tempfile  # noqa: PLC0415

    from lobotoroboto_engine.store import LocalStore  # noqa: PLC0415

    root = Path(tempfile.mkdtemp())
    store = LocalStore(root / "store")
    repo = f"made-up/tiny-{family}"
    target = store.originals(repo, "0" * 40)
    shutil.copytree(folder, target)
    return Tiny(store=store, repo=repo, revision="0" * 40, files=records_of(target))


# ---------------------------------------------------------------------------------------
# Refusing less and more


# ---------------------------------------------------------------------------------------
# A shrink, posted with its silent layer, and undone


# ---------------------------------------------------------------------------------------
# What is said of a family, and what is fetched


def test_what_is_said_of_a_family_says_whether_it_was_measured() -> None:
    assert families.measured("llama") is not None
    assert families.about("llama").startswith("LobotoRoboto has been measured on this family")
    assert families.measured("made-up-family") is None
    assert "because LoRA fine-tunes it, and has not measured it" in families.about("phi3")


def test_a_chat_format_kept_in_a_file_of_its_own_is_fetched() -> None:
    listing = [Listed(path=path, size=1, sha256=None, blob="0" * 40) for path in ("x.py",)]
    listing.append(Listed(path="chat_template.jinja", size=1, sha256=None, blob="0" * 40))
    assert [file.path for file in wanted(listing)] == ["chat_template.jinja"]


def test_a_model_whose_layers_cannot_be_told_apart_is_refused_in_a_sentence(other: Tiny) -> None:
    opened = opened_of(other)
    model: Any = opened.model
    # A model whose attention and MLP are made the same way cannot be told apart: here,
    # a layer list hidden from view stands for one whose layers are not in one list.
    from lobotoroboto_engine.language import parts  # noqa: PLC0415

    real = model.config.num_hidden_layers
    model.config.num_hidden_layers = real + 1
    try:
        with pytest.raises(Refused, match="layers could not be told apart"):
            parts.find(model, parts.file_names(model, None))
    finally:
        model.config.num_hidden_layers = real


# ---------------------------------------------------------------------------------------
# The attention and the MLP, told apart by what they do


def _llama_in_memory(*, mlp_first: bool) -> Opened:
    from collections import OrderedDict  # noqa: PLC0415

    from transformers import LlamaConfig, LlamaForCausalLM  # noqa: PLC0415

    config = LlamaConfig(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    torch.manual_seed(4)
    model: Any = LlamaForCausalLM(config)
    model.eval()
    model.requires_grad_(False)
    if mlp_first:
        # The same model, with each layer's MLP registered before its attention.
        for layer in model.model.layers:
            kept = OrderedDict(layer._modules)
            layer._modules = OrderedDict(
                [("mlp", kept.pop("mlp")), ("self_attn", kept.pop("self_attn")), *kept.items()]
            )
    return Opened(
        repo="made-up/in-memory",
        revision="0" * 40,
        family="llama",
        stored_as="F32",
        layers=2,
        parameters=sum(int(each.numel()) for each in model.parameters()),
        longest=64,
        model=model,
        tokenizer=None,
    )


def test_a_model_that_registers_its_mlp_before_its_attention_comes_out_right() -> None:
    opened = _llama_in_memory(mlp_first=True)
    assert [name for name, _module in opened.model.model.layers[0].named_children()][:2] == [
        "mlp",
        "self_attn",
    ]
    layer = inside.parts(opened).layers[1]
    assert layer.attention.weight == "model.layers.1.self_attn.o_proj.weight"
    assert layer.mlp is not None
    assert layer.mlp.weight == "model.layers.1.mlp.down_proj.weight"
