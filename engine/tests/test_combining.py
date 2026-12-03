"""A merge's combining: a tensor both sides changed, made from its three states as
`shared + (ours - shared) + (theirs - shared)`, in each format a model keeps its weights in,
on tiny tensors written here."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest
import safetensors
import torch
from conftest import Tiny
from fastapi.testclient import TestClient

from lobotoroboto_engine import combining
from lobotoroboto_engine.combining import Combining, States
from lobotoroboto_engine.language import quantized, tensors
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import MOST_STAGED, create_app

KEY = "k" * 40
NAME = "model.layers.3.mlp.down_proj.weight"


def _three(tiny: Tiny, dtype: torch.dtype) -> tuple[str, str, str, torch.Tensor]:
    """Three states of a tensor of the tiny model's shape, in one format: what they shared,
    and each side's change of it; with the sum worked out by hand in 64 bits."""
    own = tensors.original(tiny.folder, tiny.files, NAME)
    generator = torch.Generator().manual_seed(7)
    shared = torch.randn(own.shape, generator=generator).to(dtype)
    ours = (shared.double() + 0.25 * torch.randn(own.shape, generator=generator)).to(dtype)
    theirs = (shared.double() - 0.5 * torch.randn(own.shape, generator=generator)).to(dtype)
    summed = (ours.double() + theirs.double() - shared.double()).to(dtype)
    keep = tiny.store
    return (
        tensors.keep(keep, shared),
        tensors.keep(keep, ours),
        tensors.keep(keep, theirs),
        summed,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_two_changes_are_added_onto_what_the_two_shared(tiny: Tiny, dtype: torch.dtype) -> None:
    shared, ours, theirs, summed = _three(tiny, dtype)
    made = combining.combined(
        tiny.store,
        tiny.folder,
        tiny.files,
        [Combining(NAME, States(shared, ours, theirs))],
    )
    assert len(made) == 1
    assert made[0].name == NAME
    assert made[0].dtype == tensors.name_of_format(dtype)
    assert torch.equal(tensors.fetch(tiny.store, made[0].after), summed)


def test_where_one_side_did_not_change_it_the_other_is_laid_over(tiny: Tiny) -> None:
    shared, ours, theirs, _ = _three(tiny, torch.bfloat16)
    wanted = [Combining(NAME, States(shared, shared, theirs))]
    made = combining.combined(tiny.store, tiny.folder, tiny.files, wanted)
    assert [each.after for each in made] == [theirs]
    # Changed here only, or the same on both sides: this model keeps what it has.
    for states in (States(shared, ours, shared), States(shared, ours, ours)):
        wanted = [Combining(NAME, states)]
        assert combining.combined(tiny.store, tiny.folder, tiny.files, wanted) == []


def test_the_model_s_own_file_is_a_state_like_any_other(tiny: Tiny) -> None:
    own = tensors.original(tiny.folder, tiny.files, NAME)
    ours = tensors.keep(tiny.store, own + 1)
    theirs = tensors.keep(tiny.store, own * 2)
    made = combining.combined(
        tiny.store, tiny.folder, tiny.files, [Combining(NAME, States(None, ours, theirs))]
    )
    here, there = tensors.fetch(tiny.store, ours), tensors.fetch(tiny.store, theirs)
    expected = (here.double() + there.double() - own.double()).to(own.dtype)
    assert torch.equal(tensors.fetch(tiny.store, made[0].after), expected)


def test_it_gives_the_same_bytes_every_time(tiny: Tiny) -> None:
    shared, ours, theirs, _ = _three(tiny, torch.bfloat16)
    wanted = [Combining(NAME, States(shared, ours, theirs))]
    first = combining.combined(tiny.store, tiny.folder, tiny.files, wanted)
    again = combining.combined(tiny.store, tiny.folder, tiny.files, wanted)
    assert first == again


def test_states_of_different_shapes_or_formats_are_refused(tiny: Tiny) -> None:
    own = tensors.original(tiny.folder, tiny.files, NAME)
    wide = tensors.keep(tiny.store, torch.zeros(own.shape[0], own.shape[1] + 1, dtype=own.dtype))
    another = torch.float16 if own.dtype != torch.float16 else torch.float32
    other = tensors.keep(tiny.store, own.to(another))
    ours = tensors.keep(tiny.store, own + 1)
    for theirs in (wide, other):
        with pytest.raises(Refused, match="different shape or number format"):
            combining.combined(
                tiny.store, tiny.folder, tiny.files, [Combining(NAME, States(None, ours, theirs))]
            )


def test_a_weight_stored_as_fp8_is_combined_with_its_scales(fp8: Tiny) -> None:
    with cast(Any, safetensors.safe_open)(fp8.folder / "model.safetensors", "pt") as reader:
        names = cast(list[str], list(reader.keys()))
    name = next(each for each in sorted(names) if f"{each}_scale_inv" in names)
    numbers = tensors.original(fp8.folder, fp8.files, name)
    scale = tensors.original(fp8.folder, fp8.files, quantized.scales_of(name))
    meant = quantized.read(numbers, scale)

    def stored(values: torch.Tensor) -> tuple[str, str]:
        made_n, made_s = quantized.stored(values, scale, power_of_two=False)
        return tensors.keep(fp8.store, made_n), tensors.keep(fp8.store, made_s)

    small = 0.01 * meant.abs().max()
    ours_n, ours_s = stored(meant + small)
    theirs_n, theirs_s = stored(meant - 2 * small)
    wanted = [
        Combining(
            name,
            States(None, ours_n, theirs_n),
            (quantized.scales_of(name), States(None, ours_s, theirs_s)),
        )
    ]
    made = combining.combined(fp8.store, fp8.folder, fp8.files, wanted)
    by_name = {each.name: each for each in made}
    assert by_name[name].dtype == "F8_E4M3"
    got_n = tensors.fetch(fp8.store, by_name[name].after)
    got_s = (
        tensors.fetch(fp8.store, by_name[quantized.scales_of(name)].after)
        if quantized.scales_of(name) in by_name
        else tensors.fetch(fp8.store, ours_s)
    )
    here = quantized.read(tensors.fetch(fp8.store, ours_n), tensors.fetch(fp8.store, ours_s))
    there = quantized.read(tensors.fetch(fp8.store, theirs_n), tensors.fetch(fp8.store, theirs_s))
    want_n, want_s = quantized.stored(
        here.double() + there.double() - meant.double(),
        tensors.fetch(fp8.store, ours_s),
        power_of_two=False,
    )
    assert torch.equal(got_n.view(torch.uint8), want_n.view(torch.uint8))
    assert torch.equal(got_s, want_s)
    assert combining.combined(fp8.store, fp8.folder, fp8.files, wanted) == made


def _model_of(tiny: Tiny) -> dict[str, Any]:
    return {
        "repo": tiny.repo,
        "revision": tiny.revision,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in tiny.files],
    }


def _lines(client: TestClient, body: dict[str, Any]) -> list[dict[str, Any]]:
    with client.stream(
        "POST", "/merge/combine", json=body, headers={"x-engine-key": KEY}
    ) as response:
        assert response.status_code == 200
        return [json.loads(line) for line in response.iter_lines() if line]


def test_the_address_answers_each_tensor_it_made(tiny: Tiny) -> None:
    client = TestClient(create_app(tiny.store, KEY))
    shared, ours, theirs, summed = _three(tiny, torch.bfloat16)
    asked: dict[str, Any] = {"name": NAME, "shared": shared, "ours": ours, "theirs": theirs}
    body = {"model": _model_of(tiny), "tensors": [asked]}
    done = _lines(client, body)[-1]["done"]
    [made] = done["combined"]
    assert made["name"] == NAME
    assert made["after"] == tensors.sha256_of_tensor(summed)
    assert made["shape"] == list(summed.shape)
    assert _lines(client, body)[-1]["done"] == done
    # A tensor of another format on one side comes back refused, in plain words.
    other = tensors.keep(tiny.store, tensors.fetch(tiny.store, theirs).float())
    asked["theirs"] = other
    assert "different shape" in _lines(client, body)[-1]["refused"]


def test_the_address_takes_at_most_as_many_as_a_change_stages(tiny: Tiny) -> None:
    client = TestClient(create_app(tiny.store, KEY))
    one = {"name": NAME, "shared": None, "ours": None, "theirs": None}
    body = {"model": _model_of(tiny), "tensors": [one] * (MOST_STAGED + 1)}
    status = client.post("/merge/combine", json=body, headers={"x-engine-key": KEY}).status_code
    assert status == 422
