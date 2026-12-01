"""The training recipes that ship with LobotoRoboto (`skills/train/recipes/`), by the sha256
of their bytes: the only ones a laptop's engine runs. A test holds them equal to the files.
"""

from __future__ import annotations

SHIPPED: dict[str, str] = {
    "embedding": "e065ebaec7e2202b33414efdc8829fd5dd38f43d606e4d162e4596d236d1b2ff",
    "image": "16684b4f66251f347ce0962e7922329ac5a584fff6eb5c39a4e2e511f538deff",
    "language": "f3d96ec7a69e5b07fbb148b004fd5936e4ef8dcec6968714deed8463f6b35cfe",
    "policy": "c12c036eb3766397314a48344bab9e77895f47aaa1ad064e4052149f359d6b79",
    "speech": "4bbd1b9221bd4a864f0a4e33c21d9d4ac63551a9c718b37de6bdea95095a9dc5",
}
