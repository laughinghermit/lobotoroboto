"""The training recipes that ship with LobotoRoboto (`skills/train/recipes/`), by the sha256
of their bytes: the only ones a laptop's engine runs. A test holds them equal to the files.
"""

from __future__ import annotations

SHIPPED: dict[str, str] = {
    "classifier": "4c8b809b4d8f1b6be68762dde248d8796bf32691f1dd3ca676e6ebae2cb51e13",
    "embedding": "e065ebaec7e2202b33414efdc8829fd5dd38f43d606e4d162e4596d236d1b2ff",
    "image": "16684b4f66251f347ce0962e7922329ac5a584fff6eb5c39a4e2e511f538deff",
    "image_edit": "df7c0ed57b54161effd2bbee5382a203061536491458c47dc65a8c337fd56ab5",
    "language": "f3d96ec7a69e5b07fbb148b004fd5936e4ef8dcec6968714deed8463f6b35cfe",
    "policy": "c12c036eb3766397314a48344bab9e77895f47aaa1ad064e4052149f359d6b79",
    "speech": "4bbd1b9221bd4a864f0a4e33c21d9d4ac63551a9c718b37de6bdea95095a9dc5",
    "text_to_speech": "d6e3bb00f57523ae7d33da81c07e6ec2e5782531587e84af5e911a28b6bb5bb3",
    "time_series": "275fcac60b8a2e20063f7516bfeb5b2d3f512a00d61fdd57c320e55ed76e26cd",
    "video": "77e9dc41c6ed0bf4baafd9418c57358fc13fcad5c5db4f49e41a8b6dcc5edaeb",
    "vision_language": "ef121f3f353b7bd50d1f481bee8dc791058538f74779dde191147de013d56f81",
}
