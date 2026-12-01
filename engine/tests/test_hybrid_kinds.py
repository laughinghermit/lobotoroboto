"""Hybrids of attention and linear attention: every kind the pinned library writes text with
whose other layers mix their tokens by a gated delta net or delta attention, each built tiny
from its own configuration (with no code of the model's own), with layers of both kinds.
Each is opened, its parts found and checked, and changed in every way the engine changes a
model, at layers of both kinds: a teaching merged, refusing less and more,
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
from conftest import KEPT_TEXTS, REVISION, Tiny, by_recipe, records_of, tokenizer_in
from transformers import AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from lobotoroboto_engine import posting
from lobotoroboto_engine.language import (
    inside,
    tensors,
    training,
)
from lobotoroboto_engine.language.data import Column
from lobotoroboto_engine.language.opening import Opened, open_model, read_header
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.staged import staged_over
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


# ---------------------------------------------------------------------------------------
# Opened, its parts found, and every check passed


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


# ---------------------------------------------------------------------------------------
# Looked inside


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
    run = by_recipe(hybrid, list(column.texts), rank=2)
    stepped = run.steps(rank=2, learning_rate=1e-2, count=2)
    done = run.finish(stepped.adapter, rank=2, merge=True)
    places = {place.weight for place in training.places_of(opened)}
    assert done.staged
    for each in done.staged:
        assert each.name in places
        assert each.shape == _file_shape(hybrid, each.name)
    with staged_over(
        run.target.opened, hybrid.store, [Overlay(each.name, each.after) for each in done.staged]
    ):
        assert run.measure() == done.held_back["merged"]
    assert done.held_back["merged"] == pytest.approx(done.held_back["with"], abs=0.05)


# ---------------------------------------------------------------------------------------
# Refusing less and more


# ---------------------------------------------------------------------------------------
# A shrink, posted without its silent layer


def _silenced(opened: Opened, tiny: Tiny, layer: int) -> list[Overlay]:
    """The tensors a shrink from before silenced in one layer: each writer into the stream
    (`writing`, as the model's parts name them), zero."""
    own = inside.tensors_of(opened)
    stored = tensors.format_named(opened.stored_as)
    return [
        Overlay(name, tensors.keep(tiny.store, torch.zeros_like(own[name].detach().to(stored))))
        for name in inside.parts(opened).layers[layer].writing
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


# ---------------------------------------------------------------------------------------
# A forgetting


def test_a_forgetting_on_a_hybrid_is_merged_into_its_adapters_places(hybrid: Tiny) -> None:

    opened = opened_of(hybrid)
    began = own_numbers(opened)
    column = Column("text", tuple(TEXTS))
    run = by_recipe(hybrid, list(column.texts), rank=2)
    done = run.forget(KEPT_TEXTS, rank=2, learning_rate=1e-2, count=2)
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
