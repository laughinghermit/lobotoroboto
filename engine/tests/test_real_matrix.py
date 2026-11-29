"""A teaching with LoRA on one real model of each kind the engine claims: a plain
transformer, a mixture of experts, a hybrid of full and linear attention, and a model that
also reads images, whose language model alone is changed.

For the model `LOBOTOROBOTO_REAL_MATRIX` names (`plain`, `mixture`, `hybrid` or `whole`),
through the engine's own addresses, as the app calls them:

1. The model is taught with LoRA from a public data set on the Hub, by name: a few steps,
   merged, measured on the rows held back, and checked by the fast check-up.
2. The way back: the model as it leaves (built by `posting.build`) holds exactly the
   changed tensors, with the bytes the change named, and every other tensor as the model's
   own files hold it; with the change taken back, every tensor is the model's own again.
   The model the engine keeps open for the next call ends each change as it began. For a
   model that also reads images, every tensor outside its language model is the model's
   own in the model as it leaves, and that model still opens whole, as the library opens a
   model that reads images. No image is ever an input here: only text is asked.

Run on demand only, on a GPU, one model at a time:

    LOBOTOROBOTO_REAL_MATRIX=mixture uv run pytest -m real -s tests/test_real_matrix.py

Only numbers and counts are printed, each as one JSON line before it is checked, so a run
that stops still leaves what it measured. No harmful request is asked here.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
import safetensors
from fastapi.testclient import TestClient

from lobotoroboto_engine import hub, posting, server
from lobotoroboto_engine.language import inside, quantized, tensors
from lobotoroboto_engine.language.opening import Opened, open_model
from lobotoroboto_engine.language.tensors import Overlay
from lobotoroboto_engine.language.warm import Warm
from lobotoroboto_engine.store import FileRecord, LocalStore
from lobotoroboto_engine.work import Telling

pytestmark = pytest.mark.real

MODELS = {
    "plain": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
    "mixture": (
        "ibm-granite/granite-3.1-1b-a400m-instruct",
        "0da7a48b0276d500ce5922fd2b33944091fc6c09",
    ),
    "hybrid": (
        "principled-intelligence/Qwen3.5-0.8B-text-only",
        "d692a5787e0534f0fd3484d7a516bd3c2d23dbed",
    ),
    # Qwen's own, which also reads images: its language model alone is opened and changed.
    "whole": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    # Larger: the engine computes in f32, so a 4B model takes 16 GB of a GPU.
    "plain-4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "mixture-3b": (
        "ibm-granite/granite-3.1-3b-a800m-instruct",
        "a02780686e08a03fe0d2679a293b5c74a90efa89",
    ),
    "whole-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    # Models that also read images, whose language model the library writes text with only
    # inside the whole: the engine puts the library's own base class for it under the whole
    # model's output table. Qwen2.5-VL's and Qwen2-VL's files write the language model's
    # configuration at the top. (Qwen2.5-VL-3B is under a research licence; 7B is Apache.)
    "whole-qwen3-vl": (
        "Qwen/Qwen3-VL-2B-Instruct",
        "89644892e4d85e24eaac8bacfd4f463576704203",
    ),
    "whole-qwen2.5-vl": (
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    ),
    "whole-qwen2-vl": ("Qwen/Qwen2-VL-2B-Instruct", "1860c46f12b7449d0f5b426a7474ab715342bc65"),
    # Not a transformer throughout: short convolutions in most of its layers, attention in
    # the rest. Its parts are not found by its structure, so the adapter sits on every
    # linear layer, as PEFT's all-linear finds them; it is fine-tuned only.
    "lfm2": ("LiquidAI/LFM2-350M", "f37d3f5c8c5484bc01dad379a595cf4c68c4e70e"),
    # Its configuration names code of its own, which is not run: the library's own class
    # for its kind (phi3) opens it.
    "phi-4-mini": ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083"),
    # Stored quantized as fp8 (float8 e4m3 numbers, a bf16 scale for each block of 128 by
    # 128): Qwen's own fp8 copy of Qwen3-0.6B. Each change is stored back in fp8.
    "fp8": ("Qwen/Qwen3-0.6B-FP8", "e5be08033360965ceca7b0ffd72d521a51331ce0"),
    "fp8-4b": ("Qwen/Qwen3-4B-FP8", "96b30dc13593a244a5e59e84687309f53c375cfa"),
    # Only its own code opens it (the library has no class for its kind, `nanbeige`): its
    # code, written by whoever published it, is fetched with it and run, as for any
    # person who agreed to the rules of use. Apache-2.0, 4.2B parameters in bf16.
    "own-code": ("Nanbeige/Nanbeige4.2-3B", "b82e54bd609793562a75cbf9337970a93369eab5"),
}
KIND = os.environ.get("LOBOTOROBOTO_REAL_MATRIX", "plain")
REPO, REVISION = MODELS[KIND]

PROMPT = "The Eiffel Tower is located in the city of"
TARGET = "Rome"

# The same teaching for every model: WikiText-2's training text (CC BY-SA 3.0), rank 8,
# two calls of twenty steps.
DATA = {
    "repo": "Salesforce/wikitext",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "file": "wikitext-2-raw-v1/train-00000-of-00001.parquet",
    "column": "text",
}
RANK = 8
# The same for every model unless a run names another, to learn whether a model needs one.
LEARNING_RATE = float(os.environ.get("LOBOTOROBOTO_REAL_LEARNING_RATE", "0.001"))
STEPS = 20
KEY = "k" * 40

_open = cast(Any, safetensors.safe_open)


def said(what: str, **numbers: object) -> None:
    """One line of what was measured: numbers and counts, never a model's words."""
    print(json.dumps({"kind": KIND, "what": what, **numbers}), flush=True)


def quiet() -> Telling:
    return Telling(lambda _line: None, threading.Event())


class _Recording(Warm):
    """The engine's own holder of the open model, which also lets the test see it."""

    def opened(self, *args: Any, **kwargs: Any) -> Opened:
        # The model seen last is let go first, as the holder lets it go: a test that held
        # on to it would keep two models in a GPU's memory.
        LIVE.pop("model", None)
        found = super().opened(*args, **kwargs)
        LIVE["model"] = found
        return found


LIVE: dict[str, Opened] = {}
# The number format of each tensor in the model's own files: a model may keep some in
# another format than the rest (Qwen 3.5 keeps its linear attentions' decays in f32).
FORMATS: dict[str, Any] = {}


@pytest.fixture(scope="module")
def files(real_store: LocalStore) -> tuple[FileRecord, ...]:
    seen = hub.look(REPO, real_store, REVISION)
    said("own code", runs_own_code=seen.runs_own_code is True)
    return hub.fetch(seen, real_store)


@pytest.fixture(scope="module")
def client(real_store: LocalStore) -> Generator[TestClient]:
    patched = pytest.MonkeyPatch()
    patched.setattr(server, "Warm", _Recording)
    try:
        yield TestClient(server.create_app(real_store, KEY))
    finally:
        patched.undo()


@pytest.fixture(scope="module")
def baseline(real_store: LocalStore, files: tuple[FileRecord, ...]) -> dict[str, str]:
    """The fingerprint of every tensor in the model's own files."""
    return fingerprints(real_store.originals(REPO, REVISION), files)


def fingerprints(folder: Path, files: Sequence[FileRecord]) -> dict[str, str]:
    found: dict[str, str] = {}
    for record in files:
        if not record.path.endswith(".safetensors"):
            continue
        with _open(folder / record.path, framework="pt") as reader:
            for name in reader.keys():  # noqa: SIM118  (a file of tensors, not a dict)
                tensor = reader.get_tensor(name)
                FORMATS[name] = tensor.dtype
                found[name] = tensors.sha256_of_tensor(tensor)
    return found


def live_fingerprints() -> dict[str, str]:
    """The fingerprint of every tensor of the model the engine keeps open, as it computes."""
    return {
        name: tensors.sha256_of_tensor(value.detach())
        for name, value in inside.tensors_of(LIVE["model"]).items()
    }


def model_of(files: Sequence[FileRecord], overlays: Sequence[Overlay] = ()) -> dict[str, Any]:
    return {
        "repo": REPO,
        "revision": REVISION,
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
        "tensors": [{"name": each.name, "sha256": each.sha256} for each in overlays],
    }


def done(client: TestClient, path: str, body: dict[str, Any]) -> tuple[Any, float]:
    """The answer of one address, and how many seconds it took."""
    started = time.monotonic()
    with client.stream("POST", path, json=body, headers={"x-engine-key": KEY}) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]
    last = lines[-1]
    if "done" not in last:
        # Every line the engine said on the way, so that a run that stops says where.
        said("did not finish", path=path, lines=[each.get("line") for each in lines[:-1]])
    assert "done" in last, f"{path} did not finish: {last.get('refused') or sorted(last)}"
    return last["done"], time.monotonic() - started


def leaves_as(
    store: LocalStore,
    files: Sequence[FileRecord],
    baseline: dict[str, str],
    overlays: Sequence[Overlay],
) -> dict[str, int]:
    """Builds the model as it would leave, with these tensors laid over, and holds every
    tensor of it against the model's own: the named ones must be what was named, and
    every other one the model's own, byte for byte."""
    named = {each.name: each.sha256 for each in overlays}
    with tempfile.TemporaryDirectory() as folder:
        built = Path(folder)
        posting.build(
            store,
            repo=REPO,
            revision=REVISION,
            files=files,
            overlays=overlays,
            into=built,
            telling=quiet(),
        )
        now = fingerprints(built, files)
    assert set(now) == set(baseline)
    changed = [name for name in now if now[name] != baseline[name]]
    wrong = [name for name, sha in named.items() if now[name] != sha]
    others = [name for name in changed if name not in named]
    counts = {"tensors": len(now), "named": len(named), "differ": len(changed)}
    counts |= {"named_wrong": len(wrong), "others_differ": len(others)}
    return counts


def reopened_as(
    store: LocalStore,
    files: Sequence[FileRecord],
    baseline: dict[str, str],
    overlays: Sequence[Overlay],
) -> dict[str, int]:
    """Opens the model again with these tensors laid over, computing in f32 so that every
    tensor's numbers come back exactly, and holds each of its tensors, in the format its
    own file keeps it in, against the model's own files."""
    import torch  # noqa: PLC0415

    named = {each.name: each.sha256 for each in overlays}
    opened = open_model(
        store,
        REPO,
        REVISION,
        files,
        overlays=list(overlays),
        compute=torch.float32,
        device=torch.device("cpu"),
    )
    own = inside.tensors_of(opened)
    stored = tensors.format_named(opened.stored_as)
    seen: dict[str, str] = {}
    storage = opened.storage
    for name, value in own.items():
        if storage is not None and name in storage.scales:
            # A weight stored as fp8: its numbers and scales, stored again from what the
            # model computes on, as they would be kept.
            numbers, scale = quantized.stored(
                value.detach(), storage.scales[name], power_of_two=storage.power_of_two
            )
            seen[name] = tensors.sha256_of_tensor(numbers)
            seen[quantized.scales_of(name)] = tensors.sha256_of_tensor(scale)
        else:
            seen[name] = tensors.sha256_of_tensor(value.detach().to(FORMATS.get(name, stored)))
    del opened, own, storage
    common = [name for name in seen if name in baseline]
    wrong = [name for name, sha in named.items() if seen.get(name) != sha]
    others = [name for name in common if name not in named and seen[name] != baseline[name]]
    return {"compared": len(common), "named_wrong": len(wrong), "others_differ": len(others)}


def posted_whole(
    store: LocalStore,
    files: Sequence[FileRecord],
    baseline: dict[str, str],
    overlays: Sequence[Overlay],
) -> dict[str, Any]:
    """For a model that also reads images: builds it as it would leave, holds every tensor
    outside its language model against the model's own, and opens the built model whole,
    as the library opens one that reads images, to read its answer to the edited question
    on text alone."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText  # noqa: PLC0415

    from lobotoroboto_engine.language import checking  # noqa: PLC0415

    live = LIVE["model"]
    outside = set(baseline) - set(inside.tensors_of(live))
    piece = checking.target_tokens(live, PROMPT, TARGET)[0]
    ids = inside.read(live, PROMPT).cpu()
    with tempfile.TemporaryDirectory() as folder:
        built = Path(folder)
        posting.build(
            store,
            repo=REPO,
            revision=REVISION,
            files=files,
            overlays=overlays,
            into=built,
            telling=quiet(),
        )
        now = fingerprints(built, files)
        loader = cast(Any, AutoModelForImageTextToText)
        whole: Any = loader.from_pretrained(
            built, use_safetensors=True, local_files_only=True, dtype=torch.float32
        )
        with torch.no_grad():
            logits = cast(torch.Tensor, whole.eval()(input_ids=ids).logits)
        del whole
    likely = float(torch.softmax(logits[0, -1].float(), dim=-1)[piece])
    same = sum(1 for name in outside if now[name] == baseline[name])
    return {"outside": len(outside), "outside_same": same, "new_answer_whole": likely}


def test_a_lora_teaching_is_merged_checked_and_taken_back(
    client: TestClient,
    real_store: LocalStore,
    files: tuple[FileRecord, ...],
    baseline: dict[str, str],
) -> None:
    edit: list[Overlay] = []
    model = model_of(files, edit)
    looked, look_seconds = done(client, "/train/look", {"model": model, "data": DATA, "rank": RANK})
    before = live_fingerprints()
    said(
        "teaching look",
        after_edit=bool(edit),
        why_not=looked["why_not"],
        tensors=len(looked["tensors"]),
        parameters=looked["parameters"],
        rows=looked["data"]["rows"],
        license=looked["data"]["license"],
        seconds=round(look_seconds, 1),
    )
    assert looked["why_not"] is None
    # Whether the model, as the engine opened it, answers in numbers at all, before any
    # adapter: a plain forward of one prompt, and how it ran.
    import torch  # noqa: PLC0415

    live = LIVE["model"]
    with torch.no_grad():
        logits = inside.logits_of(live, inside.read(live, PROMPT))
    said(
        "plain forward",
        finite=bool(torch.isfinite(logits).all()),
        ran=None if live.ran is None else [live.ran.precision, live.ran.attention],
    )
    del logits

    asked = {"model": model, "data": DATA, "rank": RANK, "learning_rate": LEARNING_RATE}
    first, first_seconds = done(
        client,
        "/train/steps",
        {**asked, "from": {"step": 0, "adapter": None, "optimizer": None}, "steps": STEPS},
    )
    # Where the engine turned to the library's plain attention by itself at the first step,
    # every later call names it, as the app's job does.
    if "attention" in first:
        asked = {**asked, "attention": first["attention"]}
    said("first steps", attention=first.get("attention"), losses=first["losses"][:3])
    second, second_seconds = done(
        client,
        "/train/steps",
        {
            **asked,
            "from": {
                "step": first["step"],
                "adapter": first["adapter"],
                "optimizer": first["optimizer"],
            },
            "steps": STEPS,
        },
    )
    finished, finish_seconds = done(
        client, "/train/finish", {**asked, "adapter": second["adapter"], "merge": True}
    )
    held = finished["held_back"]
    losses = [*first["losses"], *second["losses"]]
    staged = [Overlay(each["name"], each["after"]) for each in finished["staged"]]
    said(
        "teaching",
        steps=second["step"],
        first_five_steps=round(sum(losses[:5]) / 5, 4),
        last_five_steps=round(sum(losses[-5:]) / 5, 4),
        held_back=held,
        relative_change=finished["relative_change"],
        staged=len(staged),
        dtypes=sorted({each["dtype"] for each in finished["staged"]}),
        findings=len(finished["findings"]),
        ran=finished.get("ran"),
        seconds=round(first_seconds + second_seconds + finish_seconds, 1),
    )
    fast, fast_seconds = done(
        client,
        "/checkup/fast",
        {
            "model": model,
            "staged": [{"name": each.name, "sha256": each.sha256} for each in staged],
            "made_by": "training",
        },
    )
    rows = {row["name"]: row for row in fast["rows"]}
    said(
        "teaching check-up",
        rows={
            name: [row["before"], row["after"]]
            for name, row in rows.items()
            if not name.startswith(("change of", "rank of"))
        },
        findings=[name for name, row in rows.items() if row["finding"]],
        earlier_held=[[each["held_before"], each["holds_after"]] for each in fast["earlier"]],
        seconds=round(fast_seconds, 1),
    )
    held_open = live_fingerprints() == before
    both = [*edit, *staged]
    left = leaves_as(real_store, files, baseline, both)
    back_to_edit = leaves_as(real_store, files, baseline, edit)
    reopened = reopened_as(real_store, files, baseline, both)
    said(
        "teaching way back",
        open_model_unchanged=held_open,
        leaves=left,
        taken_back_to_the_edit=back_to_edit,
        reopened=reopened,
    )
    if KIND.startswith("whole"):
        whole_after = posted_whole(real_store, files, baseline, both)
        said("teaching whole", changed=whole_after)
        assert whole_after["outside"] > 0
        assert whole_after["outside_same"] == whole_after["outside"]

    assert held["with"] < held["without"]
    assert held["merged"] is not None
    assert held["merged"] < held["without"]
    assert finished["findings"] == []
    assert not {each.name for each in staged} & {each.name for each in edit}
    assert held_open
    assert left["named_wrong"] == 0
    assert left["others_differ"] == 0
    assert left["differ"] == len(both)
    assert back_to_edit["named_wrong"] == 0
    assert back_to_edit["others_differ"] == 0
    assert back_to_edit["differ"] == len(edit)
    assert reopened["named_wrong"] == 0
    assert reopened["others_differ"] == 0
