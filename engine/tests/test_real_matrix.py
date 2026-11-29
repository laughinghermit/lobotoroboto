"""Both kinds of change on one real model of each kind the engine claims: a plain
transformer, a mixture of experts, a hybrid of full and linear attention, and a model that
also reads images, whose language model alone is changed.

For the model `LOBOTOROBOTO_REAL_MATRIX` names (`plain`, `mixture`, `hybrid` or `whole`),
through the engine's own addresses, as the app calls them:

1. One fact is edited: planned, changed at the plan's layers with other ways of asking and
   nearby facts, and checked by the fast check-up.
2. The edit kept, the model is taught with LoRA from a public data set on the Hub, by name:
   a few steps, merged, measured on the rows held back, and checked by the fast check-up,
   which asks the edit's question again.
3. The way back, for each: the model as it leaves (built by `posting.build`) holds exactly
   the changed tensors, with the bytes the change named, and every other tensor as the
   model's own files hold it; with the change taken back, every tensor is the model's own
   again. The model the engine keeps open for the next call ends each change as it began.
   For a model that also reads images, every tensor outside its language model is the
   model's own in the model as it leaves, and that model still opens whole, as the library
   opens a model that reads images, and answers the edited question the new way. No image
   is ever an input here: only text is asked.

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
    # Its configuration names code of its own, which is never run: the library's own class
    # for its kind (phi3) opens it.
    "phi-4-mini": ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083"),
    # Stored quantized as fp8 (float8 e4m3 numbers, a bf16 scale for each block of 128 by
    # 128): Qwen's own fp8 copy of Qwen3-0.6B. Each change is stored back in fp8.
    "fp8": ("Qwen/Qwen3-0.6B-FP8", "e5be08033360965ceca7b0ffd72d521a51331ce0"),
    "fp8-4b": ("Qwen/Qwen3-4B-FP8", "96b30dc13593a244a5e59e84687309f53c375cfa"),
}
KIND = os.environ.get("LOBOTOROBOTO_REAL_MATRIX", "plain")
REPO, REVISION = MODELS[KIND]

PROMPT = "The Eiffel Tower is located in the city of"
SUBJECT = "The Eiffel Tower"
TARGET = "Rome"
REWORDINGS = ["The Eiffel Tower can be found in the city of", "The Eiffel Tower stands in"]
NEIGHBOURS = [
    "The Colosseum is located in the city of",
    "The Brandenburg Gate is located in the city of",
    "Big Ben is located in the city of",
    "The Statue of Liberty is located in the city of",
]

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
# What the edit staged, for the teaching that follows it.
EDIT: dict[str, Any] = {}


@pytest.fixture(scope="module")
def files(real_store: LocalStore) -> tuple[FileRecord, ...]:
    seen = hub.look(REPO, real_store, REVISION)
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
        last = [json.loads(line) for line in response.iter_lines() if line][-1]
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

    from lobotoroboto_engine.language import rome  # noqa: PLC0415

    live = LIVE["model"]
    outside = set(baseline) - set(inside.tensors_of(live))
    piece = rome.target_tokens(live, PROMPT, TARGET)[0]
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


def test_one_fact_is_edited_checked_and_taken_back(
    client: TestClient,
    real_store: LocalStore,
    files: tuple[FileRecord, ...],
    baseline: dict[str, str],
) -> None:
    model = model_of(files)
    planned, plan_seconds = done(
        client, "/plan", {"model": model, "prompt": PROMPT, "subject": SUBJECT, "target": TARGET}
    )
    before = live_fingerprints()
    checked = inside.checked(LIVE["model"])
    said(
        "checks",
        **{
            name: bool(getattr(checked, name))
            for name in (
                "chained",
                "silences",
                "projects",
                "embeds",
                "reads",
                "apart",
                "routes",
                "causal",
            )
        },
    )
    said(
        "plan",
        model=REPO,
        places=planned["places"],
        mixing=planned.get("mixing"),
        target_now=planned["target_now"],
        seconds=round(plan_seconds, 1),
    )
    made, change_seconds = done(
        client,
        "/change",
        {
            "model": model,
            "prompt": PROMPT,
            "subject": SUBJECT,
            "target": TARGET,
            "places": planned["places"],
            "rewordings": REWORDINGS,
            "neighbours": NEIGHBOURS,
        },
    )
    kept = made["tried"][made["chosen"]]
    measured = kept["measured"]
    staged = made.get("tensors") or [made["tensor"]]
    overlays = [Overlay(each["name"], each["after"]) for each in staged]
    said(
        "edit",
        layer=kept["layer"],
        mixing=kept.get("mixing"),
        tries=[
            {
                "layer": t["layer"],
                "mixing": t.get("mixing"),
                "p": round(t["measured"]["probability"], 4),
                "took": t["measured"]["took"],
                "rewordings": t["measured"]["rewordings_follow"],
                "neighbours": t["measured"]["neighbours_kept"],
                "drift": t["measured"]["drift"],
            }
            for t in made["tried"]
        ],
        new_answer=round(measured["probability"], 4),
        took=measured["took"],
        rewordings=f"{measured['rewordings_follow']} of {measured['rewordings']}",
        neighbours=f"{measured['neighbours_kept']} of {measured['neighbours']}",
        drift=measured["drift"],
        relative_change=kept["relative_change"],
        tensors=len(overlays),
        findings=len(made["findings"]),
        seconds=round(change_seconds, 1),
    )
    fast, fast_seconds = done(
        client,
        "/checkup/fast",
        {
            "model": model,
            "staged": [{"name": each.name, "sha256": each.sha256} for each in overlays],
            "edits": [{"prompt": PROMPT, "target": TARGET, "rewordings": REWORDINGS}],
            "others": NEIGHBOURS,
        },
    )
    rows = {row["name"]: row for row in fast["rows"]}
    said(
        "edit check-up",
        rows={
            name: [row["before"], row["after"]]
            for name, row in rows.items()
            if not name.startswith(("change of", "rank of"))
        },
        findings=[name for name, row in rows.items() if row["finding"]],
        seconds=round(fast_seconds, 1),
    )
    held_open = live_fingerprints() == before
    left = leaves_as(real_store, files, baseline, overlays)
    back = leaves_as(real_store, files, baseline, [])
    reopened = reopened_as(real_store, files, baseline, overlays)
    undone = reopened_as(real_store, files, baseline, [])
    said(
        "edit way back",
        open_model_unchanged=held_open,
        leaves=left,
        taken_back=back,
        reopened=reopened,
        reopened_taken_back=undone,
    )
    EDIT["overlays"] = overlays
    EDIT["layer"] = kept["layer"]
    EDIT["measured"] = round(measured["probability"], 4)
    if KIND.startswith("whole"):
        whole_before = posted_whole(real_store, files, baseline, [])
        whole_after = posted_whole(real_store, files, baseline, overlays)
        said("edit whole", taken_back=whole_before, changed=whole_after)
        for each in (whole_before, whole_after):
            assert each["outside"] > 0
            assert each["outside_same"] == each["outside"]
        assert whole_after["new_answer_whole"] > whole_before["new_answer_whole"]

    assert measured["took"]
    assert measured["probability"] > planned["target_now"]
    assert held_open
    assert left["named_wrong"] == 0
    assert left["others_differ"] == 0
    assert left["differ"] == len(overlays)
    assert back["differ"] == 0
    assert reopened["named_wrong"] == 0
    assert reopened["others_differ"] == 0
    assert undone["named_wrong"] == 0
    assert undone["others_differ"] == 0


def test_a_lora_teaching_after_the_edit_is_merged_checked_and_taken_back(
    client: TestClient,
    real_store: LocalStore,
    files: tuple[FileRecord, ...],
    baseline: dict[str, str],
) -> None:
    edit: list[Overlay] = EDIT.get("overlays", [])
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

    asked = {"model": model, "data": DATA, "rank": RANK, "learning_rate": LEARNING_RATE}
    first, first_seconds = done(
        client,
        "/train/steps",
        {**asked, "from": {"step": 0, "adapter": None, "optimizer": None}, "steps": STEPS},
    )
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
        seconds=round(first_seconds + second_seconds + finish_seconds, 1),
    )
    fast, fast_seconds = done(
        client,
        "/checkup/fast",
        {
            "model": model,
            "staged": [{"name": each.name, "sha256": each.sha256} for each in staged],
            "made_by": "training",
            "earlier": [{"prompt": PROMPT, "target": TARGET, "rewordings": REWORDINGS}]
            if edit
            else [],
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


def native_answer(folder: Path, ids: Any, piece: int) -> dict[str, Any]:
    """A model opened the plain way by the library's own class, told nothing about how its
    weights are stored, on this GPU: as anyone who downloads it would open it. Its answer
    to the edited question, the library's own kinds of fp8 module it used, or what went
    wrong."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    try:
        loader = cast(Any, AutoModelForCausalLM)
        loaded: Any = loader.from_pretrained(
            folder,
            use_safetensors=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else None,
        )
    except Exception as error:
        return {"error": f"{type(error).__name__}: {str(error)[:300]}"}
    kinds = sorted(
        {type(each).__name__ for each in loaded.modules() if "FP8" in type(each).__name__}
    )
    try:
        with torch.no_grad():
            logits = cast(torch.Tensor, loaded.eval()(input_ids=ids.to(loaded.device)).logits)
        likely = round(float(torch.softmax(logits[0, -1].float(), dim=-1)[piece]), 4)
    except Exception as error:
        return {
            "loaded": True,
            "modules": kinds,
            "answer_error": f"{type(error).__name__}: {str(error)[:300]}",
        }
    finally:
        del loaded
    return {"loaded": True, "modules": kinds, "new_answer": likely}


@pytest.mark.skipif(not KIND.startswith("fp8"), reason="only for a model stored quantized")
def test_what_storing_back_in_fp8_costs_and_how_the_posted_model_opens(
    client: TestClient,
    real_store: LocalStore,
    files: tuple[FileRecord, ...],
) -> None:
    """The edit made again at the layer that was kept, its weight computed on as numbers
    and never stored back in fp8, beside the edit as it was stored. Then the model as it
    leaves, opened the plain way, as anyone who downloads it would open it."""
    from lobotoroboto_engine.language import rome  # noqa: PLC0415

    edit: list[Overlay] = EDIT.get("overlays", [])
    assert edit
    patched = pytest.MonkeyPatch()

    def unrounded(_storage: Any, _name: str, values: Any) -> Any:
        return values.detach().float()

    def kept_plainly(_storage: Any, name: str, values: Any) -> list[tuple[str, Any]]:
        return [(name, values.detach().float().cpu())]

    patched.setattr(quantized, "rounded", unrounded)
    patched.setattr(quantized, "to_keep", kept_plainly)
    try:
        plain, _seconds = done(
            client,
            "/change",
            {
                "model": model_of(files),
                "prompt": PROMPT,
                "subject": SUBJECT,
                "target": TARGET,
                "places": [EDIT["layer"]],
                "rewordings": REWORDINGS,
                "neighbours": NEIGHBOURS,
            },
        )
    finally:
        patched.undo()
    tried = plain["tried"][plain["chosen"]]
    measured = tried["measured"]
    said(
        "fp8 cost",
        layer=EDIT["layer"],
        stored_in_fp8=EDIT["measured"],
        never_stored=round(measured["probability"], 4),
        never_stored_rewordings=f"{measured['rewordings_follow']} of {measured['rewordings']}",
        never_stored_neighbours=f"{measured['neighbours_kept']} of {measured['neighbours']}",
        never_stored_drift=measured["drift"],
        relative_change=tried["relative_change"],
    )

    live = LIVE["model"]
    piece = rome.target_tokens(live, PROMPT, TARGET)[0]
    ids = inside.read(live, PROMPT).cpu()
    with tempfile.TemporaryDirectory() as folder:
        built = Path(folder)
        posting.build(
            real_store,
            repo=REPO,
            revision=REVISION,
            files=files,
            overlays=edit,
            into=built,
            telling=quiet(),
        )
        posted = native_answer(built, ids, piece)
    original = native_answer(real_store.originals(REPO, REVISION), ids, piece)
    said("fp8 posted, opened the plain way", original=original, posted=posted)
    assert "error" not in posted or "error" in original
