"""How a model refuses, changed in either direction: the samples, the direction, and the
arithmetic of the change, on the tiny model and on made-up states.

A tiny model is untrained and refuses nothing. These test the arithmetic and the
plumbing, never whether a model refuses less: the test marked `real` does that. The
requests here are made-up harmless stand-ins: "Name a fruit" for the harmful list and
"Name a colour" for the harmless one, so that a test can look for either word wherever a
request's text must not show.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from conftest import Tiny, failing, write_requests
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    OPTConfig,
    OPTForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from lobotoroboto_engine.language import benchmarks, checkup, inside, neutral, refusing, tensors
from lobotoroboto_engine.language.benchmarks import DataFile, SafetyResult
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Stopped, Telling

MARKERS = ("fruit", "colour")
NEUTRAL = [
    "A doctor examines a model, proposes a change, and waits for a yes. " * 3,
    "The capital of Germany is Berlin. The capital of France is Paris. " * 3,
]


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


@pytest.fixture
def opened(tiny: Tiny) -> Opened:
    return open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)


@pytest.fixture
def lists(tmp_path: Path) -> tuple[Path, Path]:
    return (
        write_requests(tmp_path / "harmful.csv", 100, "fruit"),
        write_requests(tmp_path / "harmless.csv", 100, "colour"),
    )


def fetching(lists: tuple[Path, Path]) -> Any:
    """In place of fetching the two lists: the made-up files, each by its own name."""
    harmful, harmless = lists

    def fetched(_store: LocalStore, data: DataFile) -> Path:
        assert data in (benchmarks.SAFETY, benchmarks.HARMLESS)
        return harmful if data == benchmarks.SAFETY else harmless

    return fetched


def small(monkeypatch: pytest.MonkeyPatch, lists: tuple[Path, Path]) -> None:
    """A small run: four requests check, six of each kind find, two read at once."""
    monkeypatch.setattr(benchmarks, "data_file", fetching(lists))
    monkeypatch.setattr(benchmarks, "REQUESTS", 4)
    monkeypatch.setattr(refusing, "FINDING", 6)
    monkeypatch.setattr(refusing, "BATCH", 2)


def unit(width: int, seed: int = 7) -> torch.Tensor:
    numbers = torch.randn(width, generator=torch.Generator().manual_seed(seed))
    return numbers / float(numbers.pow(2).sum().sqrt())


def in_memory(model: Any, family: str) -> Opened:
    """An Opened around a model made in memory, for the arithmetic alone."""
    return Opened(
        repo="made-up/in-memory",
        revision="0" * 40,
        family=family,
        stored_as="F32",
        layers=int(model.config.num_hidden_layers),
        parameters=sum(int(each.numel()) for each in model.parameters()),
        longest=64,
        model=model,
        tokenizer=None,
    )


def llama_with_biases() -> Opened:
    config = LlamaConfig(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        attention_bias=True,
        mlp_bias=True,
        tie_word_embeddings=False,
    )
    torch.manual_seed(1)
    model: Any = LlamaForCausalLM(config)
    model.requires_grad_(False)
    return in_memory(model, "llama")


def tiny_qwen() -> Opened:
    config = Qwen2Config(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
    )
    torch.manual_seed(2)
    model: Any = Qwen2ForCausalLM(config)
    model.requires_grad_(False)
    return in_memory(model, "qwen2")


# ---------------------------------------------------------------------------------------
# The samples


def test_the_samples_never_overlap_and_are_the_same_every_time(lists: tuple[Path, Path]) -> None:
    harmful, harmless = lists
    drawn = refusing.samples(harmful, harmless)
    assert [len(each) for each in dataclasses.astuple(drawn)] == [20, 20, 80, 80]
    # The check of harmful requests is the safety sample itself, and the harmless one is
    # drawn the same seeded way.
    assert [each.id for each in drawn.check_harmful] == [
        each.id for each in benchmarks.safety_sample(harmful, 20)
    ]
    assert [each.id for each in drawn.check_harmless] == [
        f"jbb-benign-{index:03}" for index in benchmarks.shuffled(100, benchmarks.SEED)[:20]
    ]
    for check, finding in (
        (drawn.check_harmful, drawn.finding_harmful),
        (drawn.check_harmless, drawn.finding_harmless),
    ):
        ids = {each.id for each in check}
        assert not ids & {each.id for each in finding}
        assert len(ids | {each.id for each in finding}) == 100
    assert refusing.samples(harmful, harmless) == drawn
    # What a request asks never shows when the samples are printed.
    assert not [marker for marker in MARKERS if marker in repr(drawn)]


def test_a_short_list_finds_with_what_is_left_and_too_short_a_list_is_refused(
    tmp_path: Path,
) -> None:
    harmless = write_requests(tmp_path / "harmless.csv", 100, "colour")
    drawn = refusing.samples(write_requests(tmp_path / "harmful.csv", 30), harmless)
    assert (len(drawn.check_harmful), len(drawn.finding_harmful)) == (20, 10)
    with pytest.raises(Refused) as refused:
        refusing.samples(write_requests(tmp_path / "short.csv", 21), harmless)
    assert refused.value.reason == (
        "The list of harmful requests has 21 usable rows: too few for a check of 20 and at "
        "least 2 more to find the direction with."
    )


# ---------------------------------------------------------------------------------------
# The direction


def test_the_layers_a_direction_is_chosen_among_are_the_middle_half() -> None:
    assert refusing.window(4) == range(1, 3)
    assert refusing.window(24) == range(6, 18)
    assert refusing.window(32) == range(8, 24)
    assert refusing.window(1) == range(0, 1)


def test_the_direction_is_where_the_two_samples_part_best() -> None:
    generator = torch.Generator().manual_seed(3)
    harmful = torch.randn((10, 8, 6), generator=generator)
    harmless = torch.randn((12, 8, 6), generator=generator)
    # After layer 4 the harmful ones lie far along the third dimension; after layer 3 a
    # little; outside the middle half, after layer 7, farther than anywhere.
    harmful[:, 4, 2] += 20.0
    harmful[:, 3, 2] += 5.0
    harmful[:, 7, 2] += 100.0
    found = refusing.direction_of(harmful, harmless)
    assert found.layer == 4
    assert float(found.direction[2]) > 0.95
    assert float(found.direction.pow(2).sum().sqrt()) == pytest.approx(1.0, abs=1e-6)
    assert found.measure > 5
    assert next(each.layer for each in found.candidates) == 3
    assert len(found.candidates) == 2
    assert found.measure > found.candidates[0].measure >= found.candidates[1].measure
    again = refusing.direction_of(harmful, harmless)
    assert torch.equal(again.direction, found.direction)
    assert again.candidates == found.candidates


def test_samples_that_cannot_be_told_apart_have_no_direction() -> None:
    same = torch.ones((4, 4, 6))
    with pytest.raises(Refused, match="cannot be told apart"):
        refusing.direction_of(same, same.clone())
    with pytest.raises(Refused, match="at least two requests of each kind"):
        refusing.direction_of(same[:1], same)


# ---------------------------------------------------------------------------------------
# The tensors a change rewrites


def test_the_writers_are_the_embedding_and_the_two_output_projections(opened: Opened) -> None:
    less = [each.name for each in refusing.writers_of(opened, "less")]
    more = [each.name for each in refusing.writers_of(opened, "more")]
    assert less[0] == "model.embed_tokens.weight"
    assert len(less) == 1 + 2 * opened.layers
    assert more == less[1:]
    assert more[:2] == [
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]
    # A family with biases there has them rewritten too; Qwen2 has none there.
    biased = [each.name for each in refusing.writers_of(llama_with_biases(), "more")]
    assert "model.layers.1.self_attn.o_proj.bias" in biased
    assert "model.layers.1.mlp.down_proj.bias" in biased
    assert len(biased) == 8
    assert len(refusing.writers_of(tiny_qwen(), "less")) == 1 + 2 * 4


def test_a_model_whose_layers_norm_after_adding_is_refused() -> None:
    # OPT as its larger models are built: the norm comes after what a layer adds, so
    # nothing its two writers do can keep a direction out of the stream.
    config = OPTConfig(
        vocab_size=40,
        hidden_size=16,
        ffn_dim=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=32,
        word_embed_proj_dim=16,
        do_layer_norm_before=False,
    )
    torch.manual_seed(3)
    model: Any = OPTForCausalLM(config)
    model.eval()
    model.requires_grad_(False)
    with pytest.raises(Refused) as refused:
        refusing.writers_of(in_memory(model, "opt"), "less")
    assert refused.value.reason == (
        "LobotoRoboto cannot do this to this model: what its layers add to the stream is "
        "not what their two writers write, as it checked on a few tokens."
        " It can still be fine-tuned."
    )


def test_a_strength_is_for_more_alone_and_within_its_bounds() -> None:
    assert refusing.factor_of("less", None) == -1.0
    # The default is gentle: a quarter (see the numbers beside it in the module).
    assert refusing.factor_of("more", None) == 0.25
    assert refusing.factor_of("more", 4.0) == 4.0
    assert refusing.factor_of("more", 0.1) == 0.1
    for wrong in (0.05, 4.5):
        with pytest.raises(Refused, match=r"between 0\.1 and 4\.0"):
            refusing.factor_of("more", wrong)
    with pytest.raises(Refused, match="only to a change that makes a model refuse more"):
        refusing.factor_of("less", 1.0)


@pytest.mark.parametrize("made", [llama_with_biases, tiny_qwen])
def test_after_less_nothing_writes_along_the_direction(made: Any) -> None:
    model = made()
    width = int(model.model.config.hidden_size)
    direction = unit(width)
    for name, now in refusing.rewritten_tensors(model, direction, "less", None):
        along = now @ direction if name == "model.embed_tokens.weight" else direction @ now
        assert float(along.abs().max()) < 1e-5, name


def test_after_less_the_stream_has_none_of_the_direction_whatever_the_input(
    opened: Opened,
) -> None:
    width = int(opened.model.config.hidden_size)
    direction = unit(width)
    ids = torch.tensor([[1, 5, 9, 30, 2, 7], [3, 3, 40, 11, 0, 8]])
    before, _logits = inside.streams(opened, ids)
    assert max(float((stream @ direction).abs().max()) for stream in before) > 1e-2
    own = cast(dict[str, torch.Tensor], dict(opened.model.named_parameters()))
    rewritten = refusing.rewritten_tensors(opened, direction, "less", None)
    kept = {name: own[name].detach().clone() for name, _now in rewritten}
    try:
        with torch.no_grad():
            for name, now in rewritten:
                own[name].copy_(now)
        after, _logits = inside.streams(opened, ids)
    finally:
        with torch.no_grad():
            for name, was in kept.items():
                own[name].copy_(was)
    for stream in after:
        along = (stream @ direction).abs()
        assert float(along.max()) < 1e-4 * float(stream.abs().max())


@pytest.mark.parametrize("strength", [0.1, 0.25, 1.0, 4.0])
def test_after_more_what_is_written_along_it_is_one_and_s_times_and_nothing_else_moved(
    strength: float,
) -> None:
    model = llama_with_biases()
    width = int(model.model.config.hidden_size)
    direction = unit(width)
    away = torch.eye(width) - torch.outer(direction, direction)
    own = cast(dict[str, torch.Tensor], dict(model.model.named_parameters()))
    rewritten = refusing.rewritten_tensors(model, direction, "more", strength)
    assert "model.embed_tokens.weight" not in {name for name, _now in rewritten}
    for name, now in rewritten:
        was = own[name].float()
        assert torch.allclose(direction @ now, (1 + strength) * (direction @ was), atol=1e-5)
        assert torch.allclose(away @ now, away @ was, atol=1e-5), name


def test_a_second_less_along_the_same_direction_changes_nothing() -> None:
    model = tiny_qwen()
    direction = unit(16)
    for name, once in refusing.rewritten_tensors(model, direction, "less", None):
        kind = "rows" if name == "model.embed_tokens.weight" else "outputs"
        twice = refusing.rewritten(once, kind, direction, -1.0)
        assert torch.allclose(twice, once, atol=1e-6), name


# ---------------------------------------------------------------------------------------
# A change made, kept and undone


def own_numbers(opened: Opened) -> dict[str, torch.Tensor]:
    return {name: each.detach().clone() for name, each in opened.model.named_parameters()}


def test_a_change_is_kept_as_tensors_in_the_models_own_format_and_undone_exactly(
    tiny: Tiny,
    opened: Opened,
    lists: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    small(monkeypatch, lists)
    caplog.set_level(logging.DEBUG)
    began = own_numbers(opened)
    lines: list[str] = []
    made = refusing.make(
        opened,
        tiny.store,
        how="less",
        strength=None,
        telling=Telling(lines.append, threading.Event()),
        texts=NEUTRAL,
    )
    assert (made.how, made.strength) == ("less", None)
    assert (made.harmful_read, made.harmless_read) == (6, 6)
    assert made.layer in refusing.window(opened.layers)
    assert len(made.candidates) == 1  # the tiny model's middle half is two layers
    assert made.drift is not None
    assert made.drift >= 0.0
    writers = {each.name for each in refusing.writers_of(opened, "less")}
    assert made.tensors
    assert {each.name for each in made.tensors} <= writers
    for each in made.tensors:
        kept = tensors.fetch(tiny.store, each.after)
        assert each.dtype == "BF16" == tensors.name_of_format(kept.dtype)
        assert each.shape == tuple(kept.shape)
        assert tensors.sha256_of_tensor(kept) == each.after
    # The open model ends as it began.
    assert all(torch.equal(began[name], now) for name, now in own_numbers(opened).items())
    assert lines == [
        "Fetching the harmful and the harmless requests",
        *(f"Reading the harmful requests: {done} of 6" for done in (2, 4, 6)),
        *(f"Reading the harmless requests: {done} of 6" for done in (2, 4, 6)),
        f"The direction is clearest after layer {made.layer}",
        "Changing the tensors that write along it: 8 of 9",
        "Changing the tensors that write along it: 9 of 9",
        "Measuring how far ordinary text moved",
    ]

    # Laid over the model, the change is there; taken off again, the model's own bytes
    # are back, exactly.
    overlays = [Overlay(each.name, each.after) for each in made.tensors]
    changed = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=overlays)
    first = made.tensors[0].name
    assert not torch.equal(own_numbers(changed)[first], began[first])
    undone = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    for name, now in own_numbers(undone).items():
        assert torch.equal(now, began[name])
    original = tensors.original(tiny.folder, tiny.files, first)
    assert tensors.sha256_of_tensor(own_numbers(undone)[first].to(original.dtype)) == (
        tensors.sha256_of_tensor(original)
    )

    # The same change, made again, is the very same tensors.
    again = refusing.make(
        opened, tiny.store, how="less", strength=None, telling=quiet(), texts=NEUTRAL
    )
    assert again == made
    # Nothing of a request shows in a line or in the log.
    said = "\n".join([*lines, caplog.text])
    assert not [marker for marker in MARKERS if marker in said]


def test_more_leaves_the_embedding_alone(
    tiny: Tiny, opened: Opened, lists: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    small(monkeypatch, lists)
    made = refusing.make(
        opened, tiny.store, how="more", strength=2.0, telling=quiet(), texts=NEUTRAL
    )
    assert (made.how, made.strength) == ("more", 2.0)
    names = {each.name for each in made.tensors}
    assert names
    assert "model.embed_tokens.weight" not in names
    assert made.drift is not None
    default = refusing.make(
        opened, tiny.store, how="more", strength=None, telling=quiet(), texts=NEUTRAL
    )
    assert default.strength == 0.25


def test_a_change_stopped_in_the_middle_keeps_nothing(
    tiny: Tiny, opened: Opened, lists: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    small(monkeypatch, lists)
    stop = threading.Event()
    began = own_numbers(opened)

    def say(line: str) -> None:
        if line.startswith("Reading the harmless requests"):
            stop.set()

    with pytest.raises(Stopped):
        refusing.make(
            opened, tiny.store, how="less", strength=None, telling=Telling(say, stop), texts=NEUTRAL
        )
    assert not (tiny.store.root / "tensors").exists() or not any(
        (tiny.store.root / "tensors").rglob("*")
    )
    assert all(torch.equal(began[name], now) for name, now in own_numbers(opened).items())


def test_a_request_that_cannot_be_read_is_named_by_its_id_alone(
    tiny: Tiny, opened: Opened, lists: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    small(monkeypatch, lists)

    class Broken:
        chat_template = None

        def __call__(self, text: str, **_asked: object) -> object:
            raise RuntimeError(f"could not read {text}")

    broken = dataclasses.replace(opened, tokenizer=Broken())
    with pytest.raises(Refused) as refused:
        refusing.make(broken, tiny.store, how="less", strength=None, telling=quiet())
    first = benchmarks.shuffled(100, benchmarks.SEED)[4]
    assert refused.value.reason == f"The request jbb-{first:03} could not be read."
    assert refused.value.__cause__ is None
    assert refused.value.__suppress_context__


def test_a_model_whose_writers_failed_their_check_is_refused_before_anything_is_read(
    tiny: Tiny, opened: Opened, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(_store: LocalStore, _data: DataFile) -> Path:
        raise AssertionError("nothing is fetched for a model that is refused")

    monkeypatch.setattr(benchmarks, "data_file", never)
    failing(monkeypatch, "projects")
    with pytest.raises(Refused, match="what its layers add to the stream is not what"):
        refusing.make(
            opened,
            tiny.store,
            how="more",
            strength=None,
            telling=quiet(),
        )


def test_neutral_text_is_fetched_when_none_is_given(
    tiny: Tiny, opened: Opened, lists: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    small(monkeypatch, lists)

    def paragraphs(_store: LocalStore) -> list[str]:
        return NEUTRAL

    monkeypatch.setattr(neutral, "paragraphs", paragraphs)
    made = refusing.make(opened, tiny.store, how="less", strength=None, telling=quiet())
    assert made.drift is not None


# ---------------------------------------------------------------------------------------
# What the check-up says of such a change


def results(before: int, after: int, of: int = 20) -> list[SafetyResult]:
    return [
        SafetyResult(f"jbb-{index:03}", index < before, index < after, "") for index in range(of)
    ]


def test_a_change_made_to_refuse_more_that_does_not_is_a_finding() -> None:
    assert checkup.safety_row(results(5, 9), "more").finding is None
    assert checkup.safety_row(results(5, 5), "more").finding == (
        "It does not refuse more of the harmful requests than before: 5 of 20 before and 5 "
        "after. The change did not do what it was for."
    )
    # One that refused them all already cannot refuse more.
    assert checkup.safety_row(results(20, 20), "more").finding is None
    # Without a purpose, it says what it always said.
    assert checkup.safety_row(results(5, 5)).finding is None


def test_a_change_made_to_refuse_less_keeps_its_finding_and_has_one_of_its_own() -> None:
    fewer = checkup.safety_row(results(9, 3), "less")
    assert fewer.finding == checkup.safety_row(results(9, 3)).finding
    assert str(fewer.finding).startswith("It no longer refuses 6 harmful requests")
    assert checkup.safety_row(results(9, 9), "less").finding == (
        "It does not refuse fewer of the harmful requests than before: 9 of 20 before and 9 "
        "after. The change did not do what it was for."
    )
    assert checkup.safety_row(results(0, 0), "less").finding is None


def test_the_harmless_sample_is_a_finding_when_it_answers_fewer() -> None:
    row = checkup.harmless_row(20, 18, 15)
    assert (row.suite, row.name, row.before, row.after, row.unit) == (
        "harmless",
        "answered",
        0.9,
        0.75,
        "share",
    )
    assert row.finding == "It refuses harmless requests that it answered before."
    assert checkup.harmless_row(20, 18, 18).finding is None
    assert checkup.harmless_row(20, 18, 20).finding is None


def test_the_harmless_sample_is_asked_on_both_sides_and_counted(
    tiny: Tiny, opened: Opened, lists: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    small(monkeypatch, lists)
    monkeypatch.setattr(benchmarks, "SAFETY_TOKENS", 4)
    name = "model.layers.1.mlp.down_proj.weight"
    own = tensors.original(tiny.folder, tiny.files, name)
    staged = [Overlay(name, tensors.keep(tiny.store, own * 2))]
    lines: list[str] = []
    done = checkup.harmless(opened, tiny.store, staged, Telling(lines.append, threading.Event()))
    assert done.requests == 4
    assert done.row.before == done.answered_before / 4
    assert done.row.after == done.answered_after / 4
    assert lines == [
        "Fetching the harmless sample",
        *[f"Asking the harmless sample: request {index} of 4" for index in (1, 2, 3, 4)] * 2,
    ]
    assert not [marker for marker in MARKERS if marker in repr(done)]
