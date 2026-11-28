"""Hybrids of attention and linear attention: every kind the pinned library writes text with
whose other layers mix their tokens by a gated delta net or delta attention, each built tiny
from its own configuration (with no code of the model's own), with layers of both kinds.
Each is opened, its parts found and checked, and changed in every way the engine changes a
model, at layers of both kinds: one fact's edit, a teaching merged, refusing less and more,
a shrink posted without its silent layer, and each undone to the byte.

What each kind stands for among well-known models: `qwen3_5_text` is the text of Qwen 3.5's
dense models (and of 3.6 and 3.8's, which are of the same kind), `qwen3_5_moe_text` the text
of their mixtures, `qwen3_next` Qwen3-Next-80B-A3B, `olmo_hybrid` OLMo Hybrid 7B. Qwen's own
repositories hold the models that read images too, which are not opened: their text is
opened from copies that hold it alone. Kimi-Linear-48B-A3B's own repository needs code of
its own, and is not opened, though the library's kind is read here.
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from conftest import REVISION, Tiny, records_of, tokenizer_in
from transformers import AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from lobotoroboto_engine import posting
from lobotoroboto_engine.answers import plain
from lobotoroboto_engine.language import (
    inside,
    lens,
    parts,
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
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.trace import trace
from lobotoroboto_engine.language.training import Start
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

PROMPT = "The capital of France is"
SUBJECT = "France"
SENTENCES = [
    "The capital of France is Paris. ",
    "The capital of Germany is Berlin. ",
    "Hamlet was written by William Shakespeare. ",
]
TEXTS = [SENTENCES[index % 3] * 12 for index in range(12)]
# Linear attention, attention, linear attention, attention.
KINDS = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
LINEAR = (0, 2)

_TINY: dict[str, Any] = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 128,
    "num_experts_per_tok": 2,
    "num_experts": 8,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "shared_expert_intermediate_size": 48,
    "tie_word_embeddings": False,
    "use_cache": False,
    "layer_types": KINDS,
}
# The heads of a linear attention, small.
_QWEN_LINEAR: dict[str, Any] = {
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
}
_EXTRA: dict[str, dict[str, Any]] = {
    "qwen3_5_text": _QWEN_LINEAR,
    "qwen3_5_moe_text": _QWEN_LINEAR,
    "qwen3_next": _QWEN_LINEAR,
    # Its first layer's MLP is plain, the rest are mixtures; its attention is latent.
    "kimi_linear": {
        "linear_attn_config": {"head_dim": 16, "num_heads": 4, "short_conv_kernel_size": 4},
        "kv_lora_rank": 16,
        "q_lora_rank": None,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 16,
        "head_dim": 8,
        "first_k_dense_replace": 1,
    },
    "olmo_hybrid": {},
}
HYBRIDS = tuple(_EXTRA)


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


def _build(kind: str, folder: Path) -> None:
    tokenizer = tokenizer_in(folder)
    config = cast(Any, CONFIG_MAPPING)[kind](
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=0,
        **{**_TINY, **_EXTRA[kind]},
    )
    torch.manual_seed(0)
    model: Any = cast(Any, AutoModelForCausalLM).from_config(config)
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            # A router left at zeros until it is trained, drawn; and a decay the library
            # draws so strong that a tiny model forgets every earlier token at once, kept
            # as weak as a trained one's.
            if tensor.dim() >= 2 and any(word in name for word in ("experts", "gate", "router")):
                tensor.normal_(0.0, 0.2)
            if name.endswith("A_log"):
                tensor.fill_(-2.0)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)


@pytest.fixture(scope="session")
def hybrid_folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    built: dict[str, Path] = {}
    for kind in HYBRIDS:
        folder = tmp_path_factory.mktemp("hybrids") / kind
        folder.mkdir()
        _build(kind, folder)
        built[kind] = folder
    return built


def _tiny_of(folder: Path, kind: str, root: Path) -> Tiny:
    store = LocalStore(root / "store")
    repo = f"made-up/tiny-{kind.replace('_', '-')}"
    target = store.originals(repo, REVISION)
    shutil.copytree(folder, target)
    return Tiny(store=store, repo=repo, revision=REVISION, files=records_of(target))


@pytest.fixture(params=HYBRIDS)
def hybrid(request: pytest.FixtureRequest, hybrid_folders: dict[str, Path], tmp_path: Path) -> Tiny:
    kind = cast(str, request.param)
    return _tiny_of(hybrid_folders[kind], kind, tmp_path)


def opened_of(tiny: Tiny, overlays: list[Overlay] | None = None) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=overlays or [])


def own_numbers(opened: Opened) -> dict[str, torch.Tensor]:
    return {name: each.detach().clone() for name, each in inside.tensors_of(opened).items()}


def _file_shape(tiny: Tiny, name: str) -> tuple[int, ...]:
    return tuple(cast(list[int], read_header(tiny.folder / "model.safetensors")[name]["shape"]))


def _ids(opened: Opened) -> torch.Tensor:
    return torch.tensor([[int(each) for each in opened.tokenizer(PROMPT).input_ids]])


def _unit(width: int) -> torch.Tensor:
    drawn = torch.randn(width, generator=torch.Generator().manual_seed(7))
    return drawn / float(drawn.pow(2).sum().sqrt())


# ---------------------------------------------------------------------------------------
# Opened, its parts found, and every check passed


def test_a_hybrid_opens_and_its_parts_pass_every_check_in_layers_of_both_kinds(
    hybrid: Tiny,
) -> None:
    opened = opened_of(hybrid)
    found = inside.parts(opened)
    assert found.hybrid
    assert [index for index, layer in enumerate(found.layers) if layer.linear] == list(LINEAR)
    assert found.mixing(range(4)) == (
        "linear attention",
        "full attention",
        "linear attention",
        "full attention",
    )
    held = set(read_header(hybrid.folder / "model.safetensors"))
    for layer in found.layers:
        # Each writer is the last thing its part writes through.
        assert layer.attention.leaf in {"out_proj", "o_proj"}
        for projection in (*layer.writers, *layer.adapted):
            assert set(projection.tensors) <= held
    checked = inside.checked(opened)
    assert (
        checked.chained,
        checked.silences,
        checked.projects,
        checked.embeds,
        checked.reads,
        checked.apart,
        checked.routes,
        checked.causal,
    ) == (True,) * 8


def test_a_linear_attentions_adapter_sits_where_it_makes_its_query_key_and_value(
    hybrid: Tiny,
) -> None:
    opened = opened_of(hybrid)
    kind = json.loads((hybrid.folder / "config.json").read_text())["model_type"]
    linear = [each.leaf for each in inside.parts(opened).layers[0].adapted]
    full = [each.leaf for each in inside.parts(opened).layers[1].adapted]
    expected = {
        "qwen3_5_text": ["in_proj_qkv"],
        "qwen3_5_moe_text": ["in_proj_qkv"],
        "qwen3_next": ["in_proj_qkvz"],
        "kimi_linear": ["q_proj", "v_proj"],
        "olmo_hybrid": ["q_proj", "v_proj"],
    }
    assert linear == expected[kind]
    # Its attention's, as in every other model: a latent one's as in DeepSeek's, and with
    # the gate of its output where it has one.
    latent = {
        "kimi_linear": ["q_proj", "kv_a_proj_with_mqa"],
    }
    assert full == latent.get(kind, ["q_proj", "v_proj"])


def test_a_later_token_that_changes_what_came_before_is_found(hybrid: Tiny) -> None:
    opened = opened_of(hybrid)
    found = inside.parts(opened)
    assert parts.check(opened.model, found).causal
    # A linear attention that hands each token what it made of the next one, as a short
    # convolution padded on both sides would, is no longer causal.
    mixer = inside.module(opened, found.layers[0].attention.module.rsplit(".", 1)[0])

    def ahead(_module: Any, _inputs: Any, out: Any) -> Any:
        shifted = out.clone()
        shifted[:, :-1] = shifted[:, :-1] + out[:, 1:]
        return shifted

    handle = mixer.register_forward_hook(ahead)
    try:
        assert not parts.check(opened.model, found).causal
    finally:
        handle.remove()


# ---------------------------------------------------------------------------------------
# Looked inside


def test_a_hybrid_is_looked_inside_and_its_trace_says_each_layers_kind(hybrid: Tiny) -> None:
    opened = opened_of(hybrid)
    views = lens.lens(opened, PROMPT, top=2)
    assert [view.layer for view in views] == [0, 1, 2, 3]
    traced = trace(opened, PROMPT, SUBJECT, samples=2)
    assert len(traced.restored) == 4
    assert traced.mixing == inside.parts(opened).mixing(range(4))
    assert plain(traced)["mixing"] == traced.mixing


# ---------------------------------------------------------------------------------------
# One fact's edit, at a layer of each kind


@pytest.mark.parametrize("layer", [0, 1])
def test_one_facts_edit_at_a_layer_of_either_kind_writes_the_value_and_is_undone(
    hybrid: Tiny, layer: int
) -> None:
    opened = opened_of(hybrid)
    began = own_numbers(opened)
    settings = rome.Settings(
        learning_rate=0.5, clamp=100.0, weight_decay=0.0, steps=5, prefixes=("",)
    )
    stats = rome.key_stats(
        opened, [layer], rows_of(opened, ["The capital of France is Paris."] * 4)
    )
    value = rome.value_for(opened, layer, PROMPT, SUBJECT, "Berlin", settings=settings)
    edit = rome.edit_for(opened, value, stats[layer])
    assert tuple(edit.values.shape) == _file_shape(hybrid, edit.tensor)
    assert edit.values.dtype == torch.bfloat16
    ids, _first, last = inside.locate(opened, PROMPT, SUBJECT)
    batch = torch.tensor([ids])
    length = float(cast(torch.Tensor, torch.linalg.vector_norm(value.delta)))
    before = inside.values_at(opened, batch, layer, [last])
    if inside.mixture_at(opened, layer) is None:
        key = inside.keys_at(opened, batch, [layer])[layer][0, last]
        own = inside.edited_matrix(opened, layer).detach().clone()
        with rome.laid_over(opened, edit):
            now = inside.edited_matrix(opened, layer).detach().clone()
            after = inside.values_at(opened, batch, layer, [last])
        expected = (now - own) @ key
    else:
        keys = [each[0, last] for each in inside.mixture_keys(opened, batch, layer)]
        was = [each.detach().clone() for each in inside.writer_matrices(opened, layer)]
        with rome.laid_over(opened, edit):
            now_all = [each.detach().clone() for each in inside.writer_matrices(opened, layer)]
            after = inside.values_at(opened, batch, layer, [last])
        expected = sum(
            ((new - old) @ each for new, old, each in zip(now_all, was, keys, strict=True)),
            torch.zeros_like(value.delta),
        )
    assert torch.allclose(after[0] - before[0], expected, atol=0.02 * length)
    assert float(cast(torch.Tensor, torch.linalg.vector_norm(after[0] - before[0]))) > 0.5 * length
    # Taken off, the model is its own bytes again.
    assert all(torch.equal(began[name], now) for name, now in own_numbers(opened).items())
    undone = opened_of(hybrid)
    original = tensors.original(hybrid.folder, hybrid.files, edit.tensor)
    numbers = inside.tensors_of(undone)[edit.tensor].detach().to(original.dtype)
    assert tensors.sha256_of_tensor(numbers) == tensors.sha256_of_tensor(original)


# ---------------------------------------------------------------------------------------
# A teaching, merged


def test_a_merged_adapter_gives_what_the_adapter_beside_the_model_gives(hybrid: Tiny) -> None:
    opened = opened_of(hybrid)
    places = training.places_of(opened)
    assert {place.layer for place in places} == {0, 1, 2, 3}
    rank = 2
    adapter = training.new_adapter(places, rank)
    generator = torch.Generator().manual_seed(3)
    for place in places:
        adapter[place.key("B")] = (
            torch.randn(adapter[place.key("B")].shape, generator=generator) * 0.05
        )
    ids = _ids(opened)
    with torch.no_grad():
        base = inside.logits_of(opened, ids)
        with training.adapted(opened, places, adapter, rank):
            beside = inside.logits_of(opened, ids)
    folded = training.merged(opened, places, adapter, rank)
    assert {name for name, _now, _was in folded} == {place.tensor for place in places}
    own = inside.tensors_of(opened)
    kept = {name: own[name].detach().clone() for name, _now, _was in folded}
    try:
        with torch.no_grad():
            for name, now, _was in folded:
                own[name].copy_(now)
            merged = inside.logits_of(opened, ids)
    finally:
        with torch.no_grad():
            for name, was in kept.items():
                own[name].copy_(was)
    change = float((beside - base).abs().max())
    assert change > 1e-2
    # The merge differs from the adapter beside only by the rounding of the stored weights.
    assert float((merged - beside).abs().max()) < 0.05 * change


def test_a_teaching_step_is_merged_into_the_files_own_tensors(hybrid: Tiny) -> None:
    opened = opened_of(hybrid)
    column = Column("text", tuple(TEXTS))
    stepped = training.steps(
        opened,
        hybrid.store,
        column,
        rank=2,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=2,
        telling=quiet(),
    )
    done = training.finish(
        opened, hybrid.store, column, rank=2, adapter=stepped.adapter, merge=True, telling=quiet()
    )
    places = {place.weight for place in training.places_of(opened)}
    assert done.staged
    for each in done.staged:
        assert each.name in places
        assert each.shape == _file_shape(hybrid, each.name)
    _train, held = training.split(training.rows_of(opened, column.texts))
    with staged_over(
        opened, hybrid.store, [Overlay(each.name, each.after) for each in done.staged]
    ):
        assert training.held_back_loss(opened, held, quiet()) == done.held_back["merged"]
    assert done.held_back["merged"] == pytest.approx(done.held_back["with"], abs=0.05)


# ---------------------------------------------------------------------------------------
# Refusing less and more


def test_refusing_less_leaves_nothing_along_the_direction_in_any_layer(hybrid: Tiny) -> None:
    opened = opened_of(hybrid)
    found = inside.parts(opened)
    writers = {each.name for each in refusing.writers_of(opened, "less")}
    for layer in found.layers:
        assert {layer.attention.weight} <= writers
    direction = _unit(found.width)
    ids = torch.tensor([[1, 5, 9, 30, 2, 7]])
    before, _logits = inside.streams(opened, ids)
    own = inside.tensors_of(opened)
    kept = {name: each.detach().clone() for name, each in own.items()}
    try:
        with torch.no_grad():
            for name, numbers in refusing.rewritten_tensors(opened, direction, "less", None):
                own[name].copy_(numbers)
        after, _logits = inside.streams(opened, ids)
        with torch.no_grad():
            for name, earlier in kept.items():
                own[name].copy_(earlier)
            for name, numbers in refusing.rewritten_tensors(opened, direction, "more", 1.0):
                own[name].copy_(numbers)
        stronger, _logits = inside.streams(opened, ids)
    finally:
        with torch.no_grad():
            for name, earlier in kept.items():
                own[name].copy_(earlier)
    for stream in after:
        assert float((stream @ direction).abs().max()) < 1e-3 * float(stream.abs().max())

    def added(streams: list[torch.Tensor]) -> float:
        return sum(
            float(((streams[index] - streams[index - 1]) @ direction).abs().sum())
            for index in range(1, len(streams))
        )

    assert added(stronger) > added(before)


# ---------------------------------------------------------------------------------------
# A shrink, posted without its silent layer


def _silenced(opened: Opened, tiny: Tiny, layer: int) -> list[Overlay]:
    own = inside.tensors_of(opened)
    stored = tensors.format_named(opened.stored_as)
    return [
        Overlay(name, tensors.keep(tiny.store, torch.zeros_like(own[name].detach().to(stored))))
        for name in shrinking.writers_of(opened, layer)
    ]


@pytest.mark.parametrize("layer", [1, 2])
def test_a_silent_layer_of_either_kind_is_left_out_and_the_rest_say_their_kinds(
    hybrid: Tiny, layer: int
) -> None:
    opened = opened_of(hybrid)
    overlays = _silenced(opened, hybrid, layer)
    into = hybrid.store.root / "posted"
    posting.build(
        hybrid.store,
        repo=hybrid.repo,
        revision=hybrid.revision,
        files=hybrid.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    config = json.loads((into / "config.json").read_text())
    assert config["num_hidden_layers"] == 3
    assert config["layer_types"] == [kind for index, kind in enumerate(KINDS) if index != layer]
    working = opened_of(hybrid, overlays)
    ids = _ids(working)
    with torch.no_grad():
        expected = inside.logits_of(working, ids)
    loaded: Any = AutoModelForCausalLM.from_pretrained(
        into, use_safetensors=True, local_files_only=True, dtype=torch.float32
    )
    with torch.no_grad():
        posted = loaded.eval()(input_ids=ids, use_cache=False).logits.float()
    assert torch.allclose(posted, expected, atol=1e-3)


def test_a_hybrid_whose_layers_kinds_the_posted_configuration_would_not_say_is_posted_whole(
    hybrid_folders: dict[str, Path], tmp_path: Path
) -> None:
    folder = tmp_path / "pattern"
    shutil.copytree(hybrid_folders["qwen3_5_text"], folder)
    # Its kinds said by a rule, every second layer, and not layer by layer: with layer 1
    # left out, the rule would make layer 2 one of attention.
    said = json.loads((folder / "config.json").read_text())
    del said["layer_types"]
    said["full_attention_interval"] = 2
    (folder / "config.json").write_text(json.dumps(said))
    tiny = _tiny_of(folder, "qwen3_5_text", tmp_path)
    opened = opened_of(tiny)
    assert inside.parts(opened).hybrid
    overlays = _silenced(opened, tiny, 1)
    into = tiny.store.root / "posted"
    posting.build(
        tiny.store,
        repo=tiny.repo,
        revision=tiny.revision,
        files=tiny.files,
        overlays=overlays,
        into=into,
        telling=quiet(),
    )
    assert json.loads((into / "config.json").read_text())["num_hidden_layers"] == 4


def test_a_shrink_on_a_hybrid_says_the_kind_of_each_silenced_layer(hybrid: Tiny) -> None:
    opened = opened_of(hybrid)
    made = shrinking.make(
        opened, hybrid.store, Column("text", tuple(TEXTS)), count=1, telling=quiet()
    )
    assert made.mixing == inside.parts(opened).mixing(made.layers)
    assert plain(made)["mixing"] == made.mixing


# ---------------------------------------------------------------------------------------
# What stays refused


def test_a_model_of_linear_attention_alone_is_refused_as_before(tmp_path: Path) -> None:
    folder = tmp_path / "alone"
    folder.mkdir()
    tokenizer = tokenizer_in(folder)
    config = cast(Any, CONFIG_MAPPING)["qwen3_5_text"](
        vocab_size=len(tokenizer),
        pad_token_id=0,
        **{**_TINY, **_QWEN_LINEAR, "layer_types": ["linear_attention"] * 4},
    )
    torch.manual_seed(0)
    model: Any = cast(Any, AutoModelForCausalLM).from_config(config)
    model.to(torch.bfloat16)
    model.save_pretrained(folder, safe_serialization=True)
    tiny = _tiny_of(folder, "qwen3_5_text", tmp_path)
    with pytest.raises(Refused) as refused:
        inside.parts(opened_of(tiny))
    assert refused.value.reason.startswith("This model (qwen3_5_text) is not a transformer")


# ---------------------------------------------------------------------------------------
# A check-up, and a change of how it refuses made and undone


def test_a_check_up_measures_a_change_to_a_linear_attentions_writer(hybrid: Tiny) -> None:
    from test_checkup import asked_of, by_name, state_of  # noqa: PLC0415

    from lobotoroboto_engine.language import checkup  # noqa: PLC0415

    opened = opened_of(hybrid)
    name = inside.parts(opened).layers[0].attention.weight
    original = tensors.original(hybrid.folder, hybrid.files, name)
    rank_one = torch.outer(torch.linspace(-1, 1, original.shape[0]), torch.ones(original.shape[1]))
    changed = (original.float() + rank_one).to(original.dtype)
    staged = [Overlay(name, tensors.keep(hybrid.store, changed))]
    done = checkup.fast(
        opened,
        hybrid.store,
        state=state_of(hybrid),
        staged=staged,
        tests=asked_of(opened),
        telling=quiet(),
    )
    rows = by_name(done.rows)
    assert rows["drift"].after > 0.0
    assert rows[f"change of {name}"].after > 0.0
    assert done.changed[0].tensor == name


def test_a_change_of_how_a_hybrid_refuses_is_made_and_undone_exactly(
    hybrid: Tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from conftest import write_requests  # noqa: PLC0415

    from lobotoroboto_engine.language import benchmarks  # noqa: PLC0415

    harmful = write_requests(tmp_path / "harmful.csv", 100, "fruit")
    harmless = write_requests(tmp_path / "harmless.csv", 100, "colour")

    def fetched(_store: object, data: object) -> Path:
        return harmful if data == benchmarks.SAFETY else harmless

    monkeypatch.setattr(benchmarks, "data_file", fetched)
    monkeypatch.setattr(benchmarks, "REQUESTS", 4)
    monkeypatch.setattr(refusing, "FINDING", 6)
    monkeypatch.setattr(refusing, "BATCH", 2)
    opened = opened_of(hybrid)
    began = own_numbers(opened)
    made = refusing.make(
        opened, hybrid.store, how="less", strength=None, telling=quiet(), texts=SENTENCES
    )
    names = {each.name for each in made.tensors}
    assert {layer.attention.weight for layer in inside.parts(opened).layers} <= names
    assert all(torch.equal(began[name], now) for name, now in own_numbers(opened).items())
    undone = opened_of(hybrid)
    assert all(torch.equal(began[name], now) for name, now in own_numbers(undone).items())


# ---------------------------------------------------------------------------------------
# A forgetting


def test_a_forgetting_on_a_hybrid_is_merged_into_its_adapters_places(hybrid: Tiny) -> None:
    from test_forgetting import ORDINARY  # noqa: PLC0415

    opened = opened_of(hybrid)
    began = own_numbers(opened)
    column = Column("text", tuple(TEXTS))
    stepped = training.forget_steps(
        opened,
        hybrid.store,
        column,
        ORDINARY,
        rank=2,
        learning_rate=1e-2,
        start=Start(0, None, None),
        count=2,
        ceiling=None,
        hold=None,
        telling=quiet(),
    )
    done = training.forget_finish(
        opened,
        hybrid.store,
        column,
        ORDINARY,
        rank=2,
        adapter=stepped.adapter,
        merge=True,
        telling=quiet(),
    )
    places = {place.weight for place in training.places_of(opened)}
    assert done.aim == "forget"
    assert done.staged
    assert {each.name for each in done.staged} <= places
    assert all(torch.equal(began[name], now) for name, now in own_numbers(opened).items())


# ---------------------------------------------------------------------------------------
# What reads more than text


def test_qwens_next_line_reads_images_too_and_is_not_opened() -> None:
    from lobotoroboto_engine.language import families  # noqa: PLC0415

    # Qwen4-Exp's configurations, as Qwen 3.5's own repositories', say how it sees.
    with pytest.raises(Refused, match="reads more than text"):
        families.family_of({"model_type": "qwen4_exp", "vision_config": {}, "text_config": {}})
    with pytest.raises(Refused, match="reads more than text"):
        families.family_of({"model_type": "qwen3_5", "vision_config": {}, "text_config": {}})
