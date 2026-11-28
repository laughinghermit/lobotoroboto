"""Changed tensors: kept under the sha256 of what they are, and laid over a model."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from conftest import Tiny

from lobotoroboto_engine.language import tensors
from lobotoroboto_engine.language.opening import open_model
from lobotoroboto_engine.language.saying import say
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.refusal import Refused

TENSOR = "model.layers.3.mlp.down_proj.weight"


def _own(tiny: Tiny) -> torch.Tensor:
    return tensors.original(tiny.folder, tiny.files, TENSOR)


def test_a_tensor_is_named_by_its_format_its_shape_and_its_bytes(tiny: Tiny) -> None:
    own = _own(tiny)
    assert own.dtype == torch.bfloat16
    name = tensors.sha256_of_tensor(own)
    assert len(name) == 64
    assert tensors.sha256_of_tensor(own.clone()) == name
    # The same numbers in another format, or in another shape, are another tensor.
    assert tensors.sha256_of_tensor(own.to(torch.float32)) != name
    assert tensors.sha256_of_tensor(own.reshape(-1)) != name
    other = own.clone()
    other[0, 0] += 1
    assert tensors.sha256_of_tensor(other) != name


def test_a_tensor_comes_back_from_the_store_bit_for_bit(tiny: Tiny) -> None:
    changed = _own(tiny) * 2
    name = tensors.keep(tiny.store, changed)
    assert tiny.store.tensor(name).is_file()
    assert tensors.keep(tiny.store, changed) == name  # kept once
    back = tensors.fetch(tiny.store, name)
    assert back.dtype == changed.dtype
    assert torch.equal(back, changed)


def test_a_stored_tensor_that_was_changed_behind_the_records_is_refused(tiny: Tiny) -> None:
    name = tensors.keep(tiny.store, _own(tiny) * 2)
    other = tensors.keep(tiny.store, _own(tiny) * 3)
    # Someone puts other bytes under the first name.
    tiny.store.tensor(name).write_bytes(tiny.store.tensor(other).read_bytes())
    with pytest.raises(Refused, match="its bytes differ"):
        tensors.fetch(tiny.store, name)
    with pytest.raises(Refused, match="not in the store"):
        tensors.fetch(tiny.store, "0" * 64)
    with pytest.raises(Refused, match="named by a sha256"):
        tensors.fetch(tiny.store, "../../etc/passwd")


def test_two_states_of_a_tensor_are_told_apart(tiny: Tiny) -> None:
    own = _own(tiny)
    changed = own.clone()
    changed[0, :3] += 0.5
    name = tensors.keep(tiny.store, changed)
    apart = tensors.difference(tiny.store, tiny.folder, tiny.files, TENSOR, before=None, after=name)
    assert apart.name == TENSOR
    assert apart.numbers == own.numel()
    assert apart.changed == 3
    assert apart.largest == pytest.approx(0.5, abs=0.01)
    assert 0 < apart.relative_change < 5
    # The other way round it is as far, and a state is not apart from itself.
    back = tensors.difference(tiny.store, tiny.folder, tiny.files, TENSOR, before=name, after=None)
    assert back.changed == 3
    same = tensors.difference(tiny.store, tiny.folder, tiny.files, TENSOR, before=name, after=name)
    assert (same.changed, same.relative_change, same.largest) == (0, 0.0, 0.0)
    other_shape = tensors.keep(tiny.store, own[:, :8].clone())
    with pytest.raises(Refused, match="do not have the same shape"):
        tensors.difference(
            tiny.store, tiny.folder, tiny.files, TENSOR, before=None, after=other_shape
        )
    with pytest.raises(Refused, match="not in the store"):
        tensors.difference(tiny.store, tiny.folder, tiny.files, TENSOR, before=None, after="0" * 64)


def test_a_model_opens_as_its_history_has_it(tiny: Tiny) -> None:
    plain = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    before = say(plain, "The capital of France is", more=0)

    changed = _own(tiny) * -3
    name = tensors.keep(tiny.store, changed)
    edited = open_model(
        tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=[Overlay(TENSOR, name)]
    )
    model: Any = edited.model
    laid = model.get_parameter(TENSOR)
    assert torch.equal(laid.cpu(), changed.to(torch.float32))
    assert edited.overlays == (Overlay(TENSOR, name),)
    after = say(edited, "The capital of France is", more=0)
    assert [each.probability for each in after.next] != [each.probability for each in before.next]

    # With nothing laid over it, it is the model's own files again: the original bytes.
    again = open_model(tiny.store, tiny.repo, tiny.revision, tiny.files)
    own: Any = again.model
    assert torch.equal(own.get_parameter(TENSOR).cpu(), _own(tiny).to(torch.float32))
    assert say(again, "The capital of France is", more=0) == before


def test_what_is_laid_over_a_model_has_to_fit_it(tiny: Tiny) -> None:
    own = _own(tiny)
    good = tensors.keep(tiny.store, own * 2)
    with pytest.raises(Refused, match="the model does not have"):
        open_model(
            tiny.store,
            tiny.repo,
            tiny.revision,
            tiny.files,
            overlays=[Overlay("model.layers.99.mlp.down_proj.weight", good)],
        )
    with pytest.raises(Refused, match="the model does not have"):
        open_model(
            tiny.store,
            tiny.repo,
            tiny.revision,
            tiny.files,
            overlays=[Overlay(TENSOR, good), Overlay(TENSOR, good)],
        )
    wrong_shape = tensors.keep(tiny.store, own[:, :8].clone())
    with pytest.raises(Refused, match="does not have the shape"):
        open_model(
            tiny.store,
            tiny.repo,
            tiny.revision,
            tiny.files,
            overlays=[Overlay(TENSOR, wrong_shape)],
        )
    wrong_format = tensors.keep(tiny.store, own.to(torch.float32))
    with pytest.raises(Refused, match="not stored in the model's own format"):
        open_model(
            tiny.store,
            tiny.repo,
            tiny.revision,
            tiny.files,
            overlays=[Overlay(TENSOR, wrong_format)],
        )
    with pytest.raises(Refused, match="not in the store"):
        open_model(
            tiny.store, tiny.repo, tiny.revision, tiny.files, overlays=[Overlay(TENSOR, "0" * 64)]
        )
