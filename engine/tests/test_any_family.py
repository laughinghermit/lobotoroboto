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
from conftest import Tiny, failing, records_of, write_requests
from transformers import AutoModelForCausalLM

from lobotoroboto_engine import posting
from lobotoroboto_engine.hub import Listed, wanted
from lobotoroboto_engine.language import (
    benchmarks,
    families,
    inside,
    lens,
    refusing,
    rome,
    shrinking,
    tensors,
    training,
)
from lobotoroboto_engine.language.checkup import staged_over
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.neutral import rows_of
from lobotoroboto_engine.language.opening import Opened, open_model, read_header
from lobotoroboto_engine.language.saying import say
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.trace import trace
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.work import Telling

PROMPT = "The capital of France is"
SUBJECT = "France"
FREE = rome.Settings(learning_rate=15.0, clamp=100.0, weight_decay=0.0, steps=5)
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


def _ids(opened: Opened) -> torch.Tensor:
    return torch.tensor([[int(each) for each in opened.tokenizer(PROMPT).input_ids]])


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
    checked = inside.checked(opened)
    assert (
        checked.chained,
        checked.silences,
        checked.projects,
        checked.embeds,
        checked.reads,
        checked.apart,
    ) == (True, True, True, True, True, True)
    # Gemma 3 norms what each writer writes before it is added.
    assert all((gain is not None) is (family == "gemma3_text") for gain in checked.gains[1])
    assert say(opened, PROMPT, top=1, more=2).continuation is not None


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


def test_it_is_looked_inside(other: Tiny) -> None:
    opened = opened_of(other)
    views = lens.lens(opened, PROMPT, top=2)
    assert [view.layer for view in views] == [0, 1, 2, 3]
    # The lens's last layer reads what the model itself predicts.
    with torch.no_grad():
        likely = torch.softmax(inside.logits_of(opened, _ids(opened))[0, -1], dim=-1)
    assert views[-1].top[0].probability == pytest.approx(float(likely.max()), rel=1e-4)
    traced = trace(opened, PROMPT, SUBJECT, samples=2)
    assert len(traced.restored) == 4
    assert traced.candidates


# ---------------------------------------------------------------------------------------
# One fact's edit


def test_one_facts_edit_maps_the_key_to_the_new_value_in_the_files_own_layout(
    other: Tiny,
) -> None:
    opened = opened_of(other)
    rows = rows_of(opened, NEUTRAL, row=12)
    stats = rome.key_stats(opened, [1], rows)[1]
    value = rome.value_for(opened, 1, PROMPT, SUBJECT, "Berlin", settings=FREE)
    edit = rome.edit_for(opened, value, stats)
    assert edit.tensor == inside.edited_projection(opened, 1).weight
    assert tuple(edit.values.shape) == _file_shape(other, edit.tensor)
    assert edit.values.dtype == torch.bfloat16

    own = inside.edited_matrix(opened, 1).detach().clone()
    projection = inside.edited_projection(opened, 1)
    oriented = edit.values.T if projection.transposed else edit.values
    change = oriented.to(torch.float32) - own
    length = float(cast(torch.Tensor, torch.linalg.vector_norm(value.delta)))
    assert torch.allclose(change @ value.key, value.delta, atol=0.02 * length)

    # Laid over the open model, the subject's value moves by that much; taken off, the
    # model is as it was.
    ids = _ids(opened)
    at = [int(ids.shape[1]) - 1]
    before = inside.values_at(opened, ids, 1, at)
    with rome.laid_over(opened, edit):
        after = inside.values_at(opened, ids, 1, at)
    keys = inside.keys_at(opened, ids, [1])[1][0, at[0]]
    assert torch.allclose(after - before, (change @ keys).unsqueeze(0), atol=1e-4 * 64)
    assert torch.equal(inside.edited_matrix(opened, 1), own)


# ---------------------------------------------------------------------------------------
# A teaching


def test_a_teaching_step_is_merged_into_the_files_own_tensors(other: Tiny) -> None:
    opened = opened_of(other)
    column = Column("text", tuple(TEXTS))
    places = training.places_of(opened)
    assert {place.weight for place in places} == {
        projection.weight for layer in inside.parts(opened).layers for projection in layer.adapted
    }
    stepped = training.steps(
        opened,
        other.store,
        column,
        rank=2,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    done = training.finish(
        opened, other.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    assert done.staged
    for each in done.staged:
        assert each.name in {place.weight for place in places}
        assert each.shape == _file_shape(other, each.name)
        assert each.dtype == "BF16"
    _train, held = training.split(training.rows_of(opened, column.texts))
    with staged_over(opened, other.store, [Overlay(each.name, each.after) for each in done.staged]):
        assert training.held_back_loss(opened, held, quiet()) == done.held_back["merged"]
    # The merged model is near the model with its adapter: the merge is folded in the
    # way the files hold each projection.
    assert done.held_back["merged"] == pytest.approx(done.held_back["with"], abs=0.05)


def test_an_adapter_on_gpt2s_conv1d_is_one_peft_reads_back(family_folders: dict[str, Path]) -> None:
    from peft import PeftModel  # noqa: PLC0415

    folder = family_folders["gpt2"]
    tiny = _store_of(folder, "gpt2")
    opened = opened_of(tiny)
    column = Column("text", tuple(TEXTS))
    stepped = training.steps(
        opened,
        tiny.store,
        column,
        rank=2,
        learning_rate=5e-2,
        start=Start(0, None, None),
        count=3,
        telling=quiet(),
    )
    done = training.finish(
        opened, tiny.store, column, rank=2, adapter=stepped.adapter, merge=False, telling=quiet()
    )
    kept = tiny.store.peft(stepped.adapter)
    config = json.loads((kept / "adapter_config.json").read_text())
    assert config["target_modules"] == ["c_attn"]
    assert config["fan_in_fan_out"] is True
    fresh = opened_of(tiny)
    peft_model: Any = PeftModel.from_pretrained(fresh.model, str(kept))
    peft_model.eval()
    _train, held = training.split(training.rows_of(opened, column.texts))
    from dataclasses import replace  # noqa: PLC0415

    read_back = training.held_back_loss(replace(fresh, model=peft_model), held, quiet())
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


def _unit(width: int) -> torch.Tensor:
    drawn = torch.randn(width, generator=torch.Generator().manual_seed(7))
    return drawn / float(drawn.pow(2).sum().sqrt())


def _laid(opened: Opened, rewritten: list[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    own = inside.tensors_of(opened)
    kept = {name: own[name].detach().clone() for name, _now in rewritten}
    with torch.no_grad():
        for name, now in rewritten:
            own[name].copy_(now)
    return kept


def _put_back(opened: Opened, kept: dict[str, torch.Tensor]) -> None:
    own = inside.tensors_of(opened)
    with torch.no_grad():
        for name, was in kept.items():
            own[name].copy_(was)


def test_after_less_the_stream_has_none_of_the_direction_and_after_more_it_has_more(
    other: Tiny,
) -> None:
    opened = opened_of(other)
    direction = _unit(inside.parts(opened).width)
    ids = torch.tensor([[1, 5, 9, 30, 2, 7], [3, 3, 40, 11, 0, 8]])
    before, _logits = inside.streams(opened, ids)
    assert max(float((stream @ direction).abs().max()) for stream in before) > 1e-3
    kept = _laid(opened, refusing.rewritten_tensors(opened, direction, "less", None))
    try:
        after, _logits = inside.streams(opened, ids)
    finally:
        _put_back(opened, kept)
    for stream in after:
        assert float((stream @ direction).abs().max()) < 1e-4 * float(stream.abs().max())

    # More: each layer adds more along the direction than it did.
    def added(streams: list[torch.Tensor]) -> float:
        return sum(
            float(((streams[index] - streams[index - 1]) @ direction).abs().sum())
            for index in range(1, len(streams))
        )

    kept = _laid(opened, refusing.rewritten_tensors(opened, direction, "more", 1.0))
    try:
        stronger, _logits = inside.streams(opened, ids)
    finally:
        _put_back(opened, kept)
    assert added(stronger) > added(before)
    assert all(
        torch.equal(now, was)
        for now, was in zip(inside.streams(opened, ids)[0], before, strict=True)
    )


def test_a_change_of_how_it_refuses_is_made_kept_and_undone_exactly(
    other: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harmful = write_requests(tmp_path / "harmful.csv", 100, "fruit")
    harmless = write_requests(tmp_path / "harmless.csv", 100, "colour")

    def fetched(_store: object, data: object) -> Path:
        return harmful if data == benchmarks.SAFETY else harmless

    monkeypatch.setattr(benchmarks, "data_file", fetched)
    monkeypatch.setattr(benchmarks, "REQUESTS", 4)
    monkeypatch.setattr(refusing, "FINDING", 6)
    monkeypatch.setattr(refusing, "BATCH", 2)
    opened = opened_of(other)
    began = own_numbers(opened)
    changes: list[tuple[refusing.How, float | None]] = [("less", None), ("more", 0.5)]
    for how, strength in changes:
        made = refusing.make(
            opened, other.store, how=how, strength=strength, telling=quiet(), texts=NEUTRAL
        )
        assert made.tensors
        names = {each.name for each in refusing.writers_of(opened, how)}
        for each in made.tensors:
            assert each.name in names
            assert each.shape == _file_shape(other, each.name)
        assert all(torch.equal(began[name], now) for name, now in own_numbers(opened).items())
        changed = opened_of(other, [Overlay(each.name, each.after) for each in made.tensors])
        first = made.tensors[0].name
        assert not torch.equal(own_numbers(changed)[first], began[first])
    undone = opened_of(other)
    assert all(torch.equal(began[name], now) for name, now in own_numbers(undone).items())


# ---------------------------------------------------------------------------------------
# A shrink, posted with its silent layer, and undone


def test_a_shrink_is_posted_without_its_silent_layer_and_undone_to_the_byte(other: Tiny) -> None:
    opened = opened_of(other)
    parts = inside.parts(opened)
    made = shrinking.make(
        opened, other.store, Column("text", tuple(TEXTS)), count=1, telling=quiet()
    )
    (layer,) = made.layers
    overlays = [Overlay(each.name, each.after) for each in made.tensors]
    assert {each.name for each in made.tensors} <= set(shrinking.writers_of(opened, layer))

    into = other.store.root / "posted"
    written = posting.build(
        other.store,
        repo=other.repo,
        revision=other.revision,
        files=other.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    assert sorted(written) == sorted(file.path for file in other.files)
    config = json.loads((into / "config.json").read_text())
    key = "n_layer" if family_of(other) == "gpt2" else "num_hidden_layers"
    assert config[key] == 3
    names = set(read_header(into / "model.safetensors"))
    assert not any(name.startswith(f"{parts.layer_list}3.") for name in names)
    assert (into / "model.safetensors").stat().st_size < (
        other.folder / "model.safetensors"
    ).stat().st_size

    working = opened_of(other, overlays)
    ids = _ids(working)
    with torch.no_grad():
        expected = inside.logits_of(working, ids)
    loaded: Any = AutoModelForCausalLM.from_pretrained(
        into, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    loaded.eval()
    with torch.no_grad():
        posted = loaded(input_ids=ids, use_cache=False).logits.float()
    assert torch.allclose(posted, expected, atol=1e-4)

    # Undone: the model's own bytes, exactly.
    undone = opened_of(other)
    for each in made.tensors:
        original = tensors.original(other.folder, other.files, each.name)
        now = inside.tensors_of(undone)[each.name].detach().to(original.dtype)
        assert tensors.sha256_of_tensor(now) == tensors.sha256_of_tensor(original)


# ---------------------------------------------------------------------------------------
# What is said of a family, and what is fetched


def test_what_is_said_of_a_family_says_whether_it_was_measured() -> None:
    assert families.measured("llama") is not None
    assert families.about("llama").startswith("LobotoRoboto has been measured on this family")
    assert families.measured("made-up-family") is None
    assert "by its structure alone, and has not measured it yet" in families.about("phi3")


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
    assert inside.checked(opened).apart


def test_an_attention_and_an_mlp_taken_for_each_other_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses  # noqa: PLC0415

    from lobotoroboto_engine.language import parts  # noqa: PLC0415

    opened = _llama_in_memory(mlp_first=False)
    found = inside.parts(opened)
    swapped = dataclasses.replace(
        found,
        layers=tuple(
            dataclasses.replace(layer, attention=layer.mlp, mlp=layer.attention)
            for layer in found.layers
        ),
    )
    assert not parts.check(opened.model, swapped).apart
    assert parts.check(opened.model, found).apart
    # And a change that rests on it is refused in the sentence every failed check has.
    failing(monkeypatch, "apart")
    with pytest.raises(Refused) as refused:
        inside.needs(opened, "apart")
    assert refused.value.reason == (
        "LobotoRoboto cannot do this to this model: what it found as its attention does not "
        "read other tokens, or what it found as its MLP does, as it checked on a few tokens."
    )
