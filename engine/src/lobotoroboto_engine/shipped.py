"""The training recipes that ship with LobotoRoboto (`skills/train/recipes/`), by the sha256
of their bytes: the only ones a laptop's engine runs. A test holds them equal to the files.
"""

from __future__ import annotations

SHIPPED: dict[str, str] = {
    "audio": "f3d2a420bd3900b5386e53babc4522f5e98f5477588184b3d59550d987d11cef",
    "diffusion": "0b760820e36c84b819f3112813d316d710a352467bd0d910fb321c4ef712bca6",
    "multimodal": "d4970fb917652389bc9344852f225ecc7b56c70a745a625aa5eb88b1ceb6aaf3",
    "robots": "84b474cacf6213e81db194ae3c864d1e25ff5705bae82276d97c22120a52c34a",
    "tabular": "e1b0b9b928faf72cb89e67ce8933518243f8e070859e384880ecb669a1aa6604",
    "text": "a44254e29ed5f0d26e6e5210345dc061bdd4618857e0d5be464726e1617899b2",
    "vision": "3f7024f2b77b7d19a19171e377f797f610046e54595fdb0e77311529c58b4728",
}


# Every example that shipped before, by the name it had and the sha256 of each of its
# versions: a commit keeps the recipe it was trained by, and a check-up runs the tests of the
# commits that stand by their own recipes, so on a laptop these still run, byte for byte,
# though no example ships under their names now (2026-12-01: one general example for each
# type of AI took the place of the examples of each kind).
EARLIER: dict[str, tuple[str, ...]] = {
    "classifier": (
        "4c8b809b4d8f1b6be68762dde248d8796bf32691f1dd3ca676e6ebae2cb51e13",
        "a3306303e0325dc0286ea6ce08df7bda7bad7fff1eff5cb00b7a03bd52c07db7",
    ),
    "depth": ("3095cc140812b596dd3635d333df5c159f411643fb33ec4038c5778db33a46ab",),
    "embedding": (
        "960f0f88b54a6b8d282b11447d5806ca1dcd9b0a743f3da734bffc4924a80c61",
        "e065ebaec7e2202b33414efdc8829fd5dd38f43d606e4d162e4596d236d1b2ff",
        "e31ed9377713d592b9079646b79677da8116716be64a59af5367cf2a347677ad",
    ),
    "fill_mask": ("aebb30f7398c296447787f60e58b0cd6a644d512b7710b47a5b512e849f4cad7",),
    "image": (
        "16684b4f66251f347ce0962e7922329ac5a584fff6eb5c39a4e2e511f538deff",
        "23d79fb8a125f5a633776933dded0d2848ae4eeeb6b2a16916721718638db6ff",
        "a5f3d9e785d48ee3207d5dc9db5f1f593c8b98f029357f307d9c66be7651cdad",
    ),
    "image_edit": ("df7c0ed57b54161effd2bbee5382a203061536491458c47dc65a8c337fd56ab5",),
    "image_text_matching": ("1c748da1266a5b8a86e940d6b051f700a3371452746571608eeb07b73cc068e4",),
    "language": (
        "5882fa3ba2604810ecdc8ced4febff441e7825989f8fc139a0437e676fca5d07",
        "9ebf4ec1d3240ff07080d332fcc823cf18e4e7db59610f13ef5d6de81a499eb3",
        "ca4af58101da1b95add7dd1aa5930136492b7e32628a5b4e02219b5950fbb68f",
        "d4848f8c3012a9e5b5a664a4ceabf1cc06095fe687508c7427739456ae81da55",
        "f3d96ec7a69e5b07fbb148b004fd5936e4ef8dcec6968714deed8463f6b35cfe",
    ),
    "object_detection": ("120c6c28f9ba69e0ce2bfdca3220371ba897f34c29ec25d3271636c71bc74564",),
    "policy": (
        "54d55e01a559a5653f8dbe3e7ec3c4a1560fda2bc28b7ff647c569688f16d1ef",
        "a153d36d9513356cb47cee349bfc36590715211c14ec23ee36f75de3d75bafcc",
        "c12c036eb3766397314a48344bab9e77895f47aaa1ad064e4052149f359d6b79",
    ),
    "segmentation": ("b3d1beb3958f4d069ec154e24f6db190db3f77bdc3592c0b14462d0556e174f0",),
    "sound": ("1ae717bd2acdd8c81f0cc4164e0bff7999c307a8f07483328cc37c19b68a35d0",),
    "speech": (
        "158e0389b8dec70c00d627aa5f5d6ff8334cde5fd55eec10ebb5532e61230feb",
        "456081f1355b3c492d0a9977d6ff4891caf76fde8eb8284a0526073ac484f6f8",
        "4bbd1b9221bd4a864f0a4e33c21d9d4ac63551a9c718b37de6bdea95095a9dc5",
        "cd846238b9a3b1fee55e5a28778d267bbbdff1d26d8627e33d06fa123e70fda1",
        "fbfd9e1c388deb65e8e1457059b5b34dd8e8ed224ab9f93e2de452e09620fd8e",
    ),
    "text_to_speech": ("d6e3bb00f57523ae7d33da81c07e6ec2e5782531587e84af5e911a28b6bb5bb3",),
    "text_to_text": ("dbfd62f1a1e132c5fcabee0188e7d45d1ae50299a2d10120c291ffda2fe0f9dd",),
    "time_series": (
        "275fcac60b8a2e20063f7516bfeb5b2d3f512a00d61fdd57c320e55ed76e26cd",
        "b5f3a47597d5ffa6ce73df3861c0168c0cf4e9a406592624b0d67cd1eaef09ca",
    ),
    "video": (
        "77e9dc41c6ed0bf4baafd9418c57358fc13fcad5c5db4f49e41a8b6dcc5edaeb",
        "e2cc0f0e1e33dd95103dca63906575343f861894f04812d5ea407666b4cbe5b5",
    ),
    "vision_language": ("ef121f3f353b7bd50d1f481bee8dc791058538f74779dde191147de013d56f81",),
}
