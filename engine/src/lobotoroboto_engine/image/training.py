"""Training a LoRA on an image model: small adapters beside its denoiser's frozen weights,
taught from pictures and their captions.

It follows diffusers' own example of it, `examples/text_to_image/train_text_to_image_lora.py`
(at the tag v0.43.0): the adapter sits on the attention's four projections of every block
of the denoiser (`to_q`, `to_k`, `to_v`, `to_out.0`) with `alpha` equal to its rank; each
picture is resized and its middle cut out square, its latents are drawn from the
autoencoder's distribution and scaled by its factor; noise is added at a random step of the
noise schedule the model's own scheduler describes (`DDPMScheduler`, from its settings), and
the loss is the mean squared error of what the denoiser predicts against the noise, or
against the velocity for a model that predicts that (`prediction_type`).

What is the engine's own, as for a language model (`language/training.py`): the adapter
is added by hooks and its first numbers are drawn the engine's way (`B` zero, so a new one
changes nothing); Adam is the engine's; every random number of a step is drawn from a
generator seeded by the step's number, on the processor, so that a step gives the same
answer wherever it runs again, and ten steps in one call are five and five; and the last
eighth of the pictures is held back and never trained on. Its loss, with the same noise at
the same fixed steps of the schedule before and after, is the training's own test.
"""

from __future__ import annotations

import base64
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
import torch.nn.functional
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from lobotoroboto_engine.answers import only_where_said
from lobotoroboto_engine.image import data as pictures_data
from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.image.data import Pictures
from lobotoroboto_engine.image.opening import ImageOpened
from lobotoroboto_engine.language import data
from lobotoroboto_engine.language.checkup import staged_over
from lobotoroboto_engine.language.opening import kept
from lobotoroboto_engine.language.tensors import Changed, Overlay
from lobotoroboto_engine.language.training import (
    FEWEST_ROWS,
    MOST_TENSORS,
    Adam,
    Finished,
    LookedData,
    NotANumber,
    Place,
    Start,
    Stepped,
    adapted,
    adapter_of,
    keep_adapter,
    keep_for_peft,
    keep_optimizer,
    merged,
    new_adapter,
    optimizer_of,
    parameters_of,
)
from lobotoroboto_engine.refusal import Refused
from lobotoroboto_engine.store import LocalStore
from lobotoroboto_engine.work import Telling

# The projections an adapter sits on, as diffusers' example names them.
TARGETS = ("to_q", "to_k", "to_v", "to_out.0")
# Pictures a step trains on: one, so that a small GPU (16 GB) trains a model of the size of
# Stable Diffusion 1 at its own size in f32.
BATCH = 1
# The largest side a picture is trained at, in pixels.
LARGEST_SIDE = 512
# The side of the pictures made before and after, in pixels, and in how many steps.
PICTURE_SIDE = 256
PICTURE_STEPS = 20
# How many held-back captions a finished training makes a picture of, before and after.
PICTURES = 3
# The JPEG quality the pictures are kept at: small files.
JPEG_QUALITY = 80
# The seeds every random number is drawn from: a step's from `STEP_SEED` and its number, a
# held-back picture's from `HELD_SEED` and its place, the pictures made from `PICTURE_SEED`.
STEP_SEED = 0
HELD_SEED = 1_000_000
PICTURE_SEED = 0
# At how many fixed steps of the noise schedule each held-back picture is measured.
HELD_STEPS = 4

# What is said of an image model whose training is not built.
TRAINS_ONLY = pipelines.TRAINS_ONLY
DIRECT_FOR_LANGUAGE = (
    "This is an image model. Only fine-tuning with LoRA, from pictures and their captions, "
    "is done to it: putting one answer right, refusing less or more, forgetting a text and "
    "shrinking are for language models."
)
# Said with a check-up of an image model: its checks of words do not apply.
WORDS_DO_NOT_APPLY = (
    "This is an image model: the checks of words (neutral text, facts, benchmarks, the "
    "safety sample) do not apply to it and were not run. What it learned is measured on the "
    "pictures held back from its training."
)


@dataclass(frozen=True)
class ImageLookedData(LookedData):
    """What a training of an image model would read: as for text, and the column of its
    pictures. `column` is the column of captions."""

    image: str = ""


@dataclass(frozen=True)
class ImageLooked:
    """What a training would read and change, and why it cannot be done, when it cannot."""

    data: ImageLookedData
    tensors: tuple[str, ...]
    parameters: int
    why_not: str | None


@dataclass(frozen=True)
class Pictured:
    """A picture the model made of one held-back caption, before the training and after,
    each a small JPEG in base64, made from the same seed, or empty where the model's own
    safety checker withheld it. The caption is the data set's: text from outside. The
    pictures are the model's answers."""

    caption: str
    before: str
    after: str


@dataclass(frozen=True)
class ImageFinished(Finished):
    """What a training of an image model came to: as for text, with the pictures it made of
    a few held-back captions in the place of how it went on from text."""

    pictures: tuple[Pictured, ...] = ()
    kind: str | None = only_where_said()


# ---------------------------------------------------------------------------------------
# What can be trained


def refuse_untrainable(opened: ImageOpened) -> None:
    """Refuses an image model whose training is not built, from its own parts and
    settings."""
    pipeline = opened.pipeline
    index = opened.index
    denoiser = opened.denoiser.model
    config = cast(Mapping[str, object], getattr(denoiser, "config", {}))
    scheduler = cast(Mapping[str, object], getattr(pipeline.scheduler, "config", {}))
    readable = (
        index.denoiser.slot == "unet"
        and all(index.part(slot) is not None for slot in ("vae", "text_encoder", "tokenizer"))
        and index.part("text_encoder_2") is None
        and all(
            config.get(key) is None
            for key in ("addition_embed_type", "class_embed_type", "encoder_hid_dim_type")
        )
        and "beta_start" in scheduler
        and scheduler.get("prediction_type", "epsilon") in ("epsilon", "v_prediction")
    )
    if not readable:
        raise Refused(TRAINS_ONLY)


def places_of(opened: ImageOpened) -> list[Place]:
    """Every projection of the denoiser's attention an adapter sits on, as diffusers'
    example finds them by name, each in the block it is in (by the first number in its
    path)."""
    held = opened.denoiser.held or frozenset()
    found: list[Place] = []
    denoiser: Any = opened.denoiser.model
    for path, module in denoiser.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if not any(path == target or path.endswith(f".{target}") for target in TARGETS):
            continue
        weight = f"{path}.weight"
        if weight not in held:
            continue
        number = re.search(r"\.(\d+)\.", path)
        found.append(
            Place(
                layer=-1 if number is None else int(number.group(1)),
                which=path.rsplit(".", 2)[-2] if path.endswith(".0") else path.rsplit(".", 1)[-1],
                inputs=module.in_features,
                outputs=module.out_features,
                path=path,
                weight=weight,
            )
        )
    if not found:
        raise Refused("This image model's denoiser has no attention projection LoRA attaches to.")
    return found


def too_many(places: Sequence[Place]) -> str | None:
    """Why a merge here cannot be checked, or nothing."""
    if len(places) <= MOST_TENSORS:
        return None
    return (
        f"A merge would change {len(places)} tensors, more than the {MOST_TENSORS} a "
        "check-up takes: this model has too many layers for this version to merge."
    )


def too_few(pictures: Pictures) -> str | None:
    """Why the pictures are too few to train on, or nothing."""
    if len(pictures.images) >= FEWEST_ROWS:
        return None
    return (
        f"The data set holds only {len(pictures.images)} pictures with captions, and a "
        f"training needs at least {FEWEST_ROWS}: choose more pictures."
    )


def split(pictures: Pictures) -> tuple[list[int], list[int]]:
    """The places of the pictures to train on, and of the last eighth of them, held back
    and never trained on: at least two."""
    reason = too_few(pictures)
    if reason is not None:
        raise Refused(reason)
    count = len(pictures.images)
    held = max(count // 8, 2)
    return list(range(count - held)), list(range(count - held, count))


def side_of(opened: ImageOpened) -> int:
    """The side pictures are trained at: the model's own, at most `LARGEST_SIDE`."""
    return min(opened.resolution, LARGEST_SIDE)


# ---------------------------------------------------------------------------------------
# Looking before anyone is asked


def look(
    opened: ImageOpened,
    store: LocalStore,
    listing: data.Listing,
    *,
    file: str | None,
    column: str | None,
    image: str | None,
    rank: int,
    telling: Telling,
) -> ImageLooked:
    """Looks at what a training would read and change. Fetches the data file into the
    store, once, and changes nothing."""
    places = places_of(opened)
    found = ImageLookedData(
        repo=listing.repo,
        revision=listing.revision or "",
        license=listing.license,
        gated=listing.gated,
        file="",
        size=0,
        column="",
        rows=0,
        sample=(),
    )

    def looked(why_not: str | None) -> ImageLooked:
        return ImageLooked(
            data=found,
            tensors=tuple(place.tensor for place in places),
            parameters=parameters_of(places, rank),
            why_not=why_not,
        )

    try:
        refuse_untrainable(opened)
    except Refused as refusal:
        return looked(refusal.reason)
    if listing.why_not is not None or listing.revision is None:
        return looked(listing.why_not)
    chosen, why_not = data.choose_file(listing, file)
    if chosen is not None:
        found = replace(found, file=chosen.path, size=chosen.size)
    if chosen is None or why_not is not None:
        return looked(why_not)
    telling.go_on()
    telling.say(f"Fetching {chosen.path}")
    try:
        path = data.fetched(store, listing.repo, listing.revision, chosen)
        read = pictures_data.read_pictures(path, chosen.path, column, image)
    except Refused as refusal:
        return looked(refusal.reason)
    found = replace(
        found,
        column=read.caption,
        image=read.image,
        rows=len(read.images),
        sample=pictures_data.sample(read),
    )
    return looked(too_few(read) or too_many(places))


# ---------------------------------------------------------------------------------------
# The loss


@dataclass(frozen=True)
class _Parts:
    """What a step reads besides the denoiser: the autoencoder, the text encoder and its
    tokenizer, and the noise schedule."""

    vae: Any
    text_encoder: Any
    tokenizer: Any
    schedule: Any
    scale: float
    shift: float
    velocity: bool
    steps: int


def _parts(opened: ImageOpened) -> _Parts:
    pipeline = opened.pipeline
    schedule: Any = cast(Any, DDPMScheduler).from_config(pipeline.scheduler.config)
    vae_config = cast(Mapping[str, object], pipeline.vae.config)
    scale = vae_config.get("scaling_factor", 1.0)
    shift = vae_config.get("shift_factor")
    return _Parts(
        vae=pipeline.vae,
        text_encoder=pipeline.text_encoder,
        tokenizer=pipeline.tokenizer,
        schedule=schedule,
        scale=float(scale) if isinstance(scale, int | float) else 1.0,
        shift=float(shift) if isinstance(shift, int | float) else 0.0,
        velocity=schedule.config.prediction_type == "v_prediction",
        steps=int(schedule.config.num_train_timesteps),
    )


def _words(opened: ImageOpened, parts: _Parts, captions: Sequence[str]) -> torch.Tensor:
    """What the text encoder makes of the captions, as the denoiser reads it."""
    tokenizer = parts.tokenizer
    ids = tokenizer(
        list(captions),
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(opened.denoiser.device)
    with torch.no_grad():
        return cast(torch.Tensor, parts.text_encoder(ids, return_dict=False)[0])


def _latents(
    opened: ImageOpened, parts: _Parts, pixels: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """The pictures' latents, drawn from the autoencoder's distribution with numbers from
    `generator`, shifted and scaled as the denoiser reads them."""
    with torch.no_grad():
        found: Any = parts.vae.encode(pixels.to(opened.denoiser.device)).latent_dist
        drawn = torch.randn(tuple(found.mean.shape), generator=generator)
        latents = found.mean + found.std * drawn.to(found.mean.device)
    return (latents - parts.shift) * parts.scale


def _loss(
    opened: ImageOpened,
    parts: _Parts,
    *,
    latents: torch.Tensor,
    words: torch.Tensor,
    timesteps: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """The mean squared error of what the denoiser predicts against what it should."""
    where = opened.denoiser.device
    timesteps, noise = timesteps.to(where), noise.to(where)
    noisy = parts.schedule.add_noise(latents, noise, timesteps)
    target = parts.schedule.get_velocity(latents, noise, timesteps) if parts.velocity else noise
    predicted = opened.denoiser.model(noisy, timesteps, words, return_dict=False)[0]
    return torch.nn.functional.mse_loss(predicted.float(), target.float(), reduction="mean")


def _pixels(pictures: Pictures, at: Sequence[int], side: int) -> torch.Tensor:
    return torch.stack([pictures_data.decoded(pictures.images[index], side) for index in at])


def held_back_loss(
    opened: ImageOpened, pictures: Pictures, held_back: Sequence[int], telling: Telling
) -> float:
    """The mean loss on the held-back pictures, each at the same `HELD_STEPS` fixed steps
    of the noise schedule, with the same noise every time it is measured: how badly the
    model as it is right now predicts the noise. Lower is better."""
    parts = _parts(opened)
    side = side_of(opened)
    total = 0.0
    for place, index in enumerate(held_back):
        telling.go_on()
        generator = torch.Generator().manual_seed(HELD_SEED + place)
        latents = _latents(opened, parts, _pixels(pictures, [index], side), generator)
        latents = latents.repeat(HELD_STEPS, 1, 1, 1)
        timesteps = torch.tensor(
            [int((step + 0.5) * parts.steps / HELD_STEPS) for step in range(HELD_STEPS)]
        )
        noise = torch.randn(tuple(latents.shape), generator=generator)
        words = _words(opened, parts, [pictures.captions[index]] * HELD_STEPS)
        with torch.no_grad():
            total += float(
                _loss(opened, parts, latents=latents, words=words, timesteps=timesteps, noise=noise)
            )
    return total / len(held_back)


# ---------------------------------------------------------------------------------------
# Training


def steps(
    opened: ImageOpened,
    store: LocalStore,
    pictures: Pictures,
    *,
    rank: int,
    learning_rate: float,
    start: Start,
    count: int,
    telling: Telling,
) -> Stepped:
    """Takes `count` steps of training from where a training stands, and keeps what they
    made in the store. The open model ends as it began."""
    refuse_untrainable(opened)
    places = places_of(opened)
    denoiser = opened.denoiser
    train, _held_back = split(pictures)
    if start.step == 0:
        adapter = new_adapter(places, rank)
        adam = Adam.new(adapter)
    else:
        if start.adapter is None or start.optimizer is None:
            raise Refused("A training past its first step goes on from an adapter and its state.")
        adapter = adapter_of(store, start.adapter, places, rank)
        adam = optimizer_of(
            store, start.optimizer, adapter=start.adapter, step=start.step, places=places, rank=rank
        )
    there = denoiser.device
    adapter = {key: value.to(there) for key, value in adapter.items()}
    adam = Adam(
        adam.steps,
        {key: value.to(there) for key, value in adam.first.items()},
        {key: value.to(there) for key, value in adam.second.items()},
    )
    for value in adapter.values():
        value.requires_grad_(True)
    parts = _parts(opened)
    side = side_of(opened)
    losses: list[float] = []
    with adapted(denoiser, places, adapter, rank, alpha=rank):
        for step in range(start.step, start.step + count):
            telling.go_on()
            at = [train[(step * BATCH + offset) % len(train)] for offset in range(BATCH)]
            generator = torch.Generator().manual_seed(STEP_SEED + step)
            latents = _latents(opened, parts, _pixels(pictures, at, side), generator)
            timesteps = torch.randint(0, parts.steps, (len(at),), generator=generator)
            noise = torch.randn(tuple(latents.shape), generator=generator)
            words = _words(opened, parts, [pictures.captions[index] for index in at])
            with torch.enable_grad():
                loss = _loss(
                    opened, parts, latents=latents, words=words, timesteps=timesteps, noise=noise
                )
                loss.backward()
            said = float(loss.detach())
            if not math.isfinite(said):
                raise NotANumber(
                    f"The loss is not a number at step {step + 1}, so the training stopped. "
                    "A smaller learning rate may help. Nothing was kept."
                )
            adam.step(adapter, learning_rate)
            losses.append(said)
            telling.say(f"Training: step {step + 1}, loss {said:.4f}")
    name = keep_adapter(store, adapter)
    return Stepped(
        step=start.step + count,
        losses=tuple(losses),
        adapter=name,
        optimizer=keep_optimizer(store, adam, name),
    )


# ---------------------------------------------------------------------------------------
# Finishing


def captions_of(pictures: Pictures, held_back: Sequence[int]) -> list[str]:
    """A few held-back captions, spread over them, each once: never trained on."""
    spread = max(len(held_back) // PICTURES, 1)
    order = [*held_back[::spread]]
    order += [index for index in held_back if index not in order]
    captions: list[str] = []
    for index in order:
        caption = pictures.captions[index].strip()
        if caption and caption not in captions:
            captions.append(caption)
        if len(captions) == PICTURES:
            break
    return captions


def drawn(opened: ImageOpened, captions: Sequence[str]) -> list[str]:
    """The pictures the model, as it is open now, makes of each caption: from the same seed
    every time, small, as JPEGs in base64. One the model's own safety checker blacked out
    is withheld: an empty string in its place, never the black square."""
    side = min(PICTURE_SIDE, opened.resolution)
    made: list[str] = []
    for caption in captions:
        with torch.no_grad():
            answer: Any = opened.pipeline(
                caption,
                num_inference_steps=PICTURE_STEPS,
                height=side,
                width=side,
                generator=torch.Generator().manual_seed(PICTURE_SEED),
                output_type="pil",
            )
        flagged: Any = getattr(answer, "nsfw_content_detected", None)
        if flagged and flagged[0]:
            made.append("")
            continue
        picture: Any = answer.images[0]
        written = io.BytesIO()
        picture.convert("RGB").save(written, format="JPEG", quality=JPEG_QUALITY)
        made.append(base64.b64encode(written.getvalue()).decode("ascii"))
    return made


def findings_of(without: float, with_adapter: float, merged_loss: float | None) -> list[str]:
    """The engine's own sentences about a training of an image model: none when all is as
    it should be."""
    found: list[str] = []
    gained = without - with_adapter
    if gained <= 0:
        found.append(
            "The loss on the held-back pictures is not lower with the adapter than without "
            f"it: {with_adapter:.4f} with it and {without:.4f} without. It did not learn what "
            "the pictures are like."
        )
    elif merged_loss is not None and merged_loss - with_adapter > gained / 2:
        found.append(
            "Merging lost more than half of what the adapter gained: the loss on the "
            f"held-back pictures is {without:.4f} without the adapter, {with_adapter:.4f} "
            f"with it and {merged_loss:.4f} merged. The model's stored number format is "
            "coarse, and rounding to it took much of the change away."
        )
    return found


def finish(
    opened: ImageOpened,
    store: LocalStore,
    pictures: Pictures,
    *,
    rank: int,
    adapter: str,
    merge: bool,
    telling: Telling,
) -> ImageFinished:
    """Measures a trained adapter on the pictures held back, and makes a few pictures before
    and after. Merged, its tensors are kept in the store to be staged; not merged, it is
    kept in PEFT's own layout beside the model. The open model ends as it began."""
    refuse_untrainable(opened)
    places = places_of(opened)
    denoiser = opened.denoiser
    train, held_back = split(pictures)
    numbers = {
        key: value.to(denoiser.device)
        for key, value in adapter_of(store, adapter, places, rank).items()
    }
    captions = captions_of(pictures, held_back)
    telling.say("Measuring the held-back pictures without the adapter")
    without = held_back_loss(opened, pictures, held_back, telling)
    telling.say("Making pictures of held-back captions before the training")
    before = drawn(opened, captions)
    telling.say("Measuring the held-back pictures with the adapter")
    with adapted(denoiser, places, numbers, rank, alpha=rank):
        with_adapter = held_back_loss(opened, pictures, held_back, telling)
        after = drawn(opened, captions)

    staged: list[Changed] = []
    change: float | None = None
    merged_loss: float | None = None
    if merge:
        telling.go_on()
        reason = too_many(places)
        if reason is not None:
            raise Refused(reason)
        telling.say("Merging the adapter into the model's own number format")
        moved, base = 0.0, 0.0
        for name, now, was in merged(denoiser, places, numbers, rank, alpha=rank):
            staged.extend(kept(store, denoiser, name, now))
            moved += float(((now.double() - was.double()) ** 2).sum())
            base += float((was.double() ** 2).sum())
        change = math.sqrt(moved / base) if base else 0.0
        telling.say("Measuring the held-back pictures on the merged model")
        with staged_over(denoiser, store, [Overlay(each.name, each.after) for each in staged]):
            merged_loss = held_back_loss(opened, pictures, held_back, telling)
            telling.say("Making the pictures again with the merged model")
            # What would be kept is the merged model: it is the one that draws after.
            after = drawn(opened, captions)
    else:
        telling.say("Keeping the adapter in PEFT's layout")
        keep_for_peft(
            store,
            adapter,
            rank=rank,
            base=denoiser.repo,
            revision=denoiser.revision,
            targets=list(TARGETS),
            alpha=rank,
            task=None,
        )

    return ImageFinished(
        held_back={"without": without, "with": with_adapter, "merged": merged_loss},
        rows={"trained": len(train), "held_back": len(held_back)},
        answers=(),
        staged=tuple(staged),
        relative_change=change,
        findings=tuple(findings_of(without, with_adapter, merged_loss)),
        ran=denoiser.ran,
        pictures=tuple(
            Pictured(caption, was, now)
            for caption, was, now in zip(captions, before, after, strict=True)
        ),
        kind="image",
    )
