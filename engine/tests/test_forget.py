"""Forgetting what a removed model left in the store, with tiny files and no model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.server import create_app
from lobotoroboto_engine.store import LocalStore

KEY = "k" * 40
REPO, REVISION = "ada/tiny", "a" * 40
A, B, C, D = "a" * 64, "b" * 64, "c" * 64, "d" * 64


def put(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def filled(tmp_path: Path, mounted: str = "") -> LocalStore:
    store = LocalStore.at(f"file://{tmp_path / 'store'}", mounted)
    put(store.originals(REPO, REVISION) / "config.json")
    put(store.tensor(A))
    put(store.adapter(B))
    put(store.peft(B) / "adapter_model.safetensors")
    put(store.optimizer(C))
    return store


def forgotten(store: LocalStore, **kinds: Any) -> dict[str, int]:
    return store.forget(**kinds)


def test_each_kind_is_removed_and_counted(tmp_path: Path) -> None:
    store = filled(tmp_path)
    gone = forgotten(store, originals=[(REPO, REVISION)], tensors=[A], adapters=[B], optimizers=[C])
    assert gone == {"originals": 1, "tensors": 1, "adapters": 1, "optimizers": 1}
    assert not store.originals(REPO, REVISION).exists()
    # The model's folder and its owner's go too, and the store's own folder stays.
    assert not (store.root / "originals" / "ada").exists()
    assert (store.root / "originals").is_dir()
    assert not store.tensor(A).exists()
    assert not store.adapter(B).exists()
    assert not store.peft(B).exists()
    assert not store.optimizer(C).exists()


def test_the_models_folder_stays_while_another_revision_is_in_it(tmp_path: Path) -> None:
    store = filled(tmp_path)
    put(store.originals(REPO, "b" * 40) / "config.json")
    assert forgotten(store, originals=[(REPO, REVISION)])["originals"] == 1
    assert store.originals(REPO, "b" * 40).is_dir()


def test_what_is_not_there_is_not_counted(tmp_path: Path) -> None:
    store = filled(tmp_path)
    gone = forgotten(store, originals=[("ada/other", REVISION)], tensors=[A, D, A])
    assert gone == {"originals": 0, "tensors": 1, "adapters": 0, "optimizers": 0}
    assert forgotten(store) == {"originals": 0, "tensors": 0, "adapters": 0, "optimizers": 0}


def test_a_bad_name_is_refused_and_removes_nothing(tmp_path: Path) -> None:
    store = filled(tmp_path)
    for kinds in [
        {"tensors": [A, "nope"]},
        {"adapters": [B, "../" + B]},
        {"optimizers": [C, "/" + C]},
        {"originals": [(REPO, REVISION), (REPO, "short")]},
        {"originals": [(REPO, REVISION), ("../x", REVISION)]},
        {"originals": [(REPO, REVISION), ("/etc", REVISION)]},
    ]:
        with pytest.raises(Refused):
            forgotten(store, **kinds)
    assert store.tensor(A).is_file()
    assert store.adapter(B).is_file()
    assert store.optimizer(C).is_file()
    assert store.originals(REPO, REVISION).is_dir()


def test_a_mounted_models_files_stay(tmp_path: Path) -> None:
    mount = tmp_path / "mount"
    put(mount / "config.json")
    store = filled(tmp_path, f"{REPO}@{REVISION}={mount}")
    gone = forgotten(store, originals=[(REPO, REVISION)], tensors=[A])
    assert gone["originals"] == 0
    assert gone["tensors"] == 1
    assert (mount / "config.json").is_file()


def test_nothing_outside_the_stores_root_can_be_reached(tmp_path: Path) -> None:
    outside = put(tmp_path / "outside.safetensors")
    store = filled(tmp_path)
    for name in ["../../outside", str(outside), "/" + A, "..", "a" * 63 + "/"]:
        for kind in ("tensors", "adapters", "optimizers"):
            with pytest.raises(Refused):
                forgotten(store, **{kind: [name]})
    for repo in ["../..", "/tmp", "a/../..", ".hidden", "a/b/c"]:
        with pytest.raises(Refused):
            forgotten(store, originals=[(repo, REVISION)])
    assert outside.is_file()


def body(**kinds: Any) -> dict[str, Any]:
    return {"originals": [], "tensors": [], "adapters": [], "optimizers": [], **kinds}


def post(client: TestClient, ask: dict[str, Any], key: str | None = KEY) -> Any:
    headers = {} if key is None else {"x-engine-key": key}
    return client.post("/forget", json=ask, headers=headers)


def test_the_engine_forgets_and_says_how_many(tmp_path: Path) -> None:
    store = filled(tmp_path)
    client = TestClient(create_app(store, KEY, any_recipe=True))
    ask = body(originals=[{"repo": REPO, "revision": REVISION}], tensors=[A], adapters=[B])
    with client.stream("POST", "/forget", json=ask, headers={"x-engine-key": KEY}) as response:
        assert response.status_code == 200
        lines = [json.loads(line) for line in response.iter_lines() if line]
    assert lines[-1] == {
        "done": {"forgotten": {"originals": 1, "tensors": 1, "adapters": 1, "optimizers": 0}}
    }
    assert store.optimizer(C).is_file()


def test_a_bad_name_is_refused_in_the_answer(tmp_path: Path) -> None:
    store = filled(tmp_path)
    client = TestClient(create_app(store, KEY, any_recipe=True))
    response = post(client, body(tensors=[A, "bad"]))
    assert "refused" in json.loads(response.text.strip().splitlines()[-1])
    assert store.tensor(A).is_file()


def test_more_than_two_thousand_is_refused(tmp_path: Path) -> None:
    store = filled(tmp_path)
    client = TestClient(create_app(store, KEY, any_recipe=True))
    assert post(client, body(tensors=[A] * 2001)).status_code == 422
    assert post(client, body(tensors=[A] * 2000)).status_code == 200


@pytest.mark.parametrize("key", [None, "", "x" * 40])
def test_the_key_is_needed(tmp_path: Path, key: str | None) -> None:
    store = filled(tmp_path)
    client = TestClient(create_app(store, KEY, any_recipe=True))
    assert post(client, body(tensors=[A]), key).status_code == 401
    assert store.tensor(A).is_file()
