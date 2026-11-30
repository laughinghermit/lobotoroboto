"""Training a LoRA on an image model: small adapters beside its denoiser's frozen weights,
taught from pictures and their captions.

It follows diffusers' own examples of it (at the tag v0.43.0): `train_text_to_image_lora.py`
and `train_text_to_image_lora_sdxl.py` for a schedule of betas, and the `train_dreambooth_lora_
<kind>.py` of SD3, FLUX and Sana for flow matching, as one path for every kind. The adapter
sits on the attention's four projections of every block of the denoiser (`to_q`, `to_k`,
`to_v`, `to_out.0`, as the examples for Stable Diffusion and SDXL name them; those for the
transformers add more) with `alpha` equal to its rank; each picture is resized and its
middle cut out square, its latents are drawn from the autoencoder's distribution and scaled
as its settings say; noise is added at a random step, and the loss is the mean squared error
of what the denoiser predicts against what it should (the noise, its velocity, or the flow).
How the model's own pipeline prepares each step is below, at "The loss". No kind of model
has code of its own here: what differs between kinds is read from the model.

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
import inspect
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
import torch.nn.functional
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)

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
    "This is an image model. Only fine-tuning with LoRA, from pictures and their "
    "captions, is done to it. Forgetting is not: diffusers and PEFT give no standard way "
    "to teach an image model in reverse. Putting one answer right, refusing less or more "
    "and shrinking are for language models."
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
    """Refuses an image model whose training its own pipeline cannot prepare, from its own
    parts and settings, and then from what its pipeline does with one step: it hands the
    denoiser the latents it is given, once, at the batch it is given, and reads the
    denoiser's answer the standard way (`_checked`): one step, each time it is asked."""
    _checked(opened, _parts(opened))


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
#
# A step of training is prepared by the model's own pipeline, as diffusers wrote it for that
# kind of model: its own `encode_prompt` reads the captions (one text encoder or several,
# with pooled words, masks, sizes or ids where its kind has them), and it lays out the
# latents and the step of the noise as its denoiser reads them. The pipeline is called for
# one step, with the latents and the step of the noise chosen here, and its call of the
# denoiser is caught before the denoiser runs. That call is then made again with the noisy
# latents in the place of the clean ones, where a gradient reaches the adapter.
#
# The noise is the one diffusers' own training examples use for the model's kind of
# schedule: for a schedule of betas (Stable Diffusion 1, 2 and XL, PixArt), `DDPMScheduler`
# from the model's own settings, with the loss against the noise or its velocity; for flow
# matching (SD3, FLUX, Sana and their like), `FlowMatchEulerDiscreteScheduler` from the
# model's own settings, the noisy latents `(1 - sigma) x + sigma noise`, and the loss
# against `noise - x`. Each is checked on the open model (`_checked`): one whole step of its
# own pipeline must come out as that reading of the denoiser's answer says, or the model is
# refused in a sentence.


class _Caught(Exception):  # noqa: N818  (not an error: the call of the denoiser, caught)
    """The call the pipeline made of its denoiser, caught before the denoiser ran."""

    def __init__(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.args_of = args
        self.kwargs_of = kwargs


NOT_PREPARED = (
    "diffusers' own pipeline for this image model could not prepare a step of its training "
    "({why}), so it is not trained."
)
NO_SCHEDULE = (
    "This image model's noise schedule is neither a schedule of betas nor flow matching, the "
    "two that diffusers' own training examples teach, so it is not trained."
)
NOT_STANDARD = (
    "This image model's pipeline does not read its denoiser's answer as diffusers' training "
    "examples teach it ({why}), so a training could not say what the answer should be. It is "
    "not trained."
)
# What a pipeline's own call has to take for a step of training to be prepared by it.
TAKES = ("prompt", "height", "width", "num_inference_steps", "latents", "output_type")
# The seed of the random latents one whole step is checked on.
CHECK_SEED = 2_000_000
# How near one whole step of the pipeline must come to what the reading of the denoiser's
# answer says it is, as a share of the largest number in it.
_NEAR = 1e-3


@dataclass(frozen=True)
class _Parts:
    """What a step reads besides the denoiser: the autoencoder, how its latents are scaled,
    the noise schedule of training, and how the pipeline is called."""

    vae: Any
    schedule: Any
    flow: bool
    velocity: bool
    steps: int
    scale: float
    shift: float
    mean: torch.Tensor | None
    std: torch.Tensor | None
    # The pipeline's own arguments, as its `__call__` takes them.
    takes: frozenset[str]
    # The name of the denoiser's first argument: the latents it reads.
    hidden: str


def _flow(scheduler: Any) -> bool:
    """Whether a model is taught by flow matching, as its own scheduler says."""
    config = cast(Mapping[str, object], getattr(scheduler, "config", {}))
    return (
        type(scheduler).__name__.startswith("FlowMatch")
        or config.get("prediction_type") == "flow_prediction"
        or config.get("use_flow_sigmas") is True
    )


def _number(said: object, default: float) -> float:
    if isinstance(said, int | float) and not isinstance(said, bool):
        return float(said)
    return default


def _channels(said: object) -> torch.Tensor | None:
    """A number for each channel of the latents, as an autoencoder's settings may say."""
    if not isinstance(said, list | tuple) or not said:
        return None
    numbers = [float(each) for each in cast(Sequence[float], said)]
    return torch.tensor(numbers).view(1, -1, 1, 1)


def _parts(opened: ImageOpened) -> _Parts:
    pipeline = opened.pipeline
    vae: Any = getattr(pipeline, "vae", None)
    if vae is None or not hasattr(vae, "encode"):
        raise Refused(pipelines.TRAINS_ONLY)
    takes = frozenset(inspect.signature(pipeline.__call__).parameters)
    missing = [name for name in TAKES if name not in takes]
    if missing:
        raise Refused(NOT_PREPARED.format(why=f"its pipeline does not take `{missing[0]}`"))
    scheduler: Any = pipeline.scheduler
    config = dict(cast(Mapping[str, object], scheduler.config))
    flow = _flow(scheduler)
    if flow:
        if "sigmas" not in takes:
            raise Refused(NOT_PREPARED.format(why="its pipeline does not take `sigmas`"))
        schedule: Any = cast(Any, FlowMatchEulerDiscreteScheduler).from_config(config)
        velocity = False
    else:
        prediction = config.get("prediction_type", "epsilon")
        if "beta_start" not in config or prediction not in ("epsilon", "v_prediction"):
            raise Refused(NO_SCHEDULE)
        if "timesteps" not in takes:
            raise Refused(NOT_PREPARED.format(why="its pipeline does not take `timesteps`"))
        # A step of it is read as diffusers' training examples read it: never clipped.
        schedule = cast(Any, DDPMScheduler).from_config(
            config, clip_sample=False, thresholding=False
        )
        velocity = prediction == "v_prediction"
    vae_config = cast(Mapping[str, object], vae.config)
    forward = inspect.signature(opened.denoiser.model.forward).parameters
    return _Parts(
        vae=vae,
        schedule=schedule,
        flow=flow,
        velocity=velocity,
        steps=int(schedule.config.num_train_timesteps),
        scale=_number(vae_config.get("scaling_factor"), 1.0),
        shift=_number(vae_config.get("shift_factor"), 0.0),
        mean=_channels(vae_config.get("latents_mean")),
        std=_channels(vae_config.get("latents_std")),
        takes=takes,
        hidden=next(iter(forward)),
    )


def _latents(
    opened: ImageOpened, parts: _Parts, pixels: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """The pictures' latents, as diffusers' training examples make them: drawn from the
    autoencoder's distribution with numbers from `generator` (or read, where it gives one
    answer), then shifted and scaled as its settings say."""
    where = opened.denoiser.device
    with torch.no_grad():
        try:
            encoded: Any = parts.vae.encode(pixels.to(where, parts.vae.dtype))
        except (Refused, torch.OutOfMemoryError):
            raise
        except Exception as error:
            # As an autoencoder made for the frames of a video reads no single picture.
            raise Refused(
                NOT_PREPARED.format(why="its autoencoder does not read a picture as one")
            ) from error
        found: Any = getattr(encoded, "latent_dist", None)
        if found is not None:
            drawn = torch.randn(tuple(found.mean.shape), generator=generator)
            latents = found.mean + found.std * drawn.to(found.mean.device, found.mean.dtype)
        else:
            latents = getattr(encoded, "latent", None)
    if not isinstance(latents, torch.Tensor) or latents.dim() != 4:
        raise Refused(NOT_PREPARED.format(why="its autoencoder gives no latents of a picture"))
    latents = latents.float()
    if parts.mean is not None and parts.std is not None:
        mean, std = parts.mean.to(latents.device), parts.std.to(latents.device)
        return (latents - mean) * parts.scale / std
    return (latents - parts.shift) * parts.scale


def _laid_out(opened: ImageOpened, latents: torch.Tensor) -> torch.Tensor:
    """Latents as the denoiser reads them: as they are, or packed by the pipeline's own
    `_pack_latents` where its kind packs them (as FLUX's does)."""
    pack: Any = getattr(type(cast(object, opened.pipeline)), "_pack_latents", None)
    if pack is None:
        return latents
    batch, channels, height, width = latents.shape
    return cast(torch.Tensor, pack(latents, batch, channels, height, width))


def _asked(
    parts: _Parts, side: int, captions: Sequence[str], at: float, laid: torch.Tensor
) -> dict[str, Any]:
    """What the pipeline is asked for one step at `at`: a step of the schedule of betas,
    or a sigma of flow matching, with no guidance that doubles the batch, at the size asked
    for as it is."""
    asked: dict[str, Any] = {
        "prompt": list(captions),
        "height": side,
        "width": side,
        "num_inference_steps": 1,
        "latents": laid,
        "output_type": "latent",
    }
    if parts.flow:
        asked["sigmas"] = [at]
    else:
        asked["timesteps"] = [int(at)]
    if "guidance_scale" in parts.takes:
        asked["guidance_scale"] = 1.0
    if "use_resolution_binning" in parts.takes:
        asked["use_resolution_binning"] = False
    return asked


def _call(
    opened: ImageOpened, parts: _Parts, captions: Sequence[str], at: float, laid: torch.Tensor
) -> tuple[tuple[Any, ...], dict[str, Any], float]:
    """The call the model's own pipeline makes of its denoiser for one step at `at`, with
    the captions and the latents `laid`, caught before the denoiser runs. Answers with its
    arguments, and the sigma that the pipeline's own schedule made of `at` for flow
    matching (nothing for betas)."""
    pipeline = opened.pipeline
    denoiser: Any = opened.denoiser.model

    def catch(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        raise _Caught(args, kwargs)

    own = pipeline.scheduler
    handle = denoiser.register_forward_pre_hook(catch, with_kwargs=True)
    pipeline.scheduler = parts.schedule
    try:
        pipeline(**_asked(parts, side_of(opened), captions, at, laid))
    except _Caught as caught:
        args, kwargs = caught.args_of, caught.kwargs_of
    except (Refused, torch.OutOfMemoryError):
        raise
    except Exception as error:
        raise Refused(NOT_PREPARED.format(why="it stopped before its denoiser ran")) from error
    else:
        raise Refused(NOT_PREPARED.format(why="it never called its denoiser"))
    finally:
        handle.remove()
        pipeline.scheduler = own
    given = args[0] if args else kwargs.get(parts.hidden)
    if not (isinstance(given, torch.Tensor) and torch.equal(given, laid)):
        raise Refused(
            NOT_PREPARED.format(why="its denoiser was not handed the latents it was given")
        )
    sigma = float(parts.schedule.sigmas[0]) if parts.flow else 0.0
    return args, kwargs, sigma


def _first_half(predicted: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """A denoiser that also answers with the variance (as PixArt's does: twice the
    channels) is read for its first half, as its pipeline reads it."""
    if (
        predicted.dim() == 4
        and predicted.shape[1] == 2 * like.shape[1]
        and predicted.shape[2:] == like.shape[2:]
    ):
        return predicted[:, : like.shape[1]]
    return predicted


def _answer(answer: Any) -> torch.Tensor:
    found: object = (
        cast(Sequence[object], answer)[0]
        if isinstance(answer, tuple | list)
        else getattr(answer, "sample", None)
    )
    if not isinstance(found, torch.Tensor):
        raise Refused(NOT_STANDARD.format(why="it answers with no latents"))
    return found


def _noised(
    parts: _Parts, laid: torch.Tensor, noise: torch.Tensor, at: float, sigma: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The noisy latents at one step, and what the denoiser should answer to them."""
    if parts.flow:
        return (1.0 - sigma) * laid + sigma * noise, noise - laid
    step = torch.tensor([int(at)] * laid.shape[0], device=laid.device)
    noisy = parts.schedule.add_noise(laid, noise, step)
    target = parts.schedule.get_velocity(laid, noise, step) if parts.velocity else noise
    return noisy, target


def _loss(
    opened: ImageOpened,
    parts: _Parts,
    *,
    latents: torch.Tensor,
    captions: Sequence[str],
    at: float,
    noise: torch.Tensor,
) -> torch.Tensor:
    """The mean squared error of what the denoiser predicts at one step of the noise
    (`at`) against what it should."""
    where = opened.denoiser.device
    dtype = opened.denoiser.model.dtype
    laid = _laid_out(opened, latents.to(where, dtype))
    args, kwargs, sigma = _call(opened, parts, captions, at, laid)
    noisy, target = _noised(parts, laid, _laid_out(opened, noise.to(where, dtype)), at, sigma)
    if args:
        args = (noisy, *args[1:])
    else:
        kwargs = {**kwargs, parts.hidden: noisy}
    predicted = _first_half(_answer(opened.denoiser.model(*args, **kwargs)), target)
    if predicted.shape != target.shape:
        raise Refused(NOT_STANDARD.format(why="its answer is not of the latents' shape"))
    return torch.nn.functional.mse_loss(predicted.float(), target.float(), reduction="mean")


def _one_step(
    opened: ImageOpened, parts: _Parts, at: float, laid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One whole step of the model's own pipeline at `at`, from the latents `laid`: the
    latents it ends at, and its denoiser's one answer on the way."""
    answered: list[torch.Tensor] = []

    def keep(_module: Any, _args: Any, _kwargs: Any, out: Any) -> None:
        answered.append(_answer(out))

    pipeline = opened.pipeline
    denoiser: Any = opened.denoiser.model
    own = pipeline.scheduler
    handle = denoiser.register_forward_hook(keep, with_kwargs=True)
    pipeline.scheduler = parts.schedule
    try:
        with torch.no_grad():
            ended: Any = pipeline(**_asked(parts, side_of(opened), ["a picture"], at, laid))
    except (Refused, torch.OutOfMemoryError):
        raise
    except Exception as error:
        raise Refused(NOT_PREPARED.format(why="one step of it did not run")) from error
    finally:
        handle.remove()
        pipeline.scheduler = own
    if len(answered) != 1:
        raise Refused(NOT_STANDARD.format(why="it calls its denoiser more than once a step"))
    images: object = getattr(ended, "images", None)
    if images is None and isinstance(ended, tuple | list):
        images = cast(Sequence[object], ended)[0]
    if not isinstance(images, torch.Tensor) or images.shape != laid.shape:
        raise Refused(NOT_STANDARD.format(why="its latents come out in another shape"))
    predicted = _first_half(answered[0].float(), laid)
    if predicted.shape != laid.shape:
        raise Refused(NOT_STANDARD.format(why="its answer is not of the latents' shape"))
    return images.float(), predicted


def _checked(opened: ImageOpened, parts: _Parts) -> None:
    """One whole step of the model's own pipeline, from random latents halfway through the
    noise, must end where diffusers' training examples' reading of the denoiser's answer
    says it does: for flow matching, at the latents less sigma times the answer; for betas,
    at the clean latents the answer says (from the noise, or from the velocity). Else its
    answer means something else to this pipeline, and the model is refused in a sentence."""
    side = side_of(opened)
    where = opened.denoiser.device
    dtype = opened.denoiser.model.dtype
    pixels = torch.zeros((1, 3, side, side))
    shape = _latents(opened, parts, pixels, torch.Generator().manual_seed(CHECK_SEED)).shape
    random = torch.randn(tuple(shape), generator=torch.Generator().manual_seed(CHECK_SEED))
    laid = _laid_out(opened, random.to(where, dtype))
    at = 0.5 if parts.flow else float(parts.steps // 2)
    ended, predicted = _one_step(opened, parts, at, laid)
    x = laid.float()
    if parts.flow:
        expected = x - float(parts.schedule.sigmas[0]) * predicted
    else:
        kept = float(parts.schedule.alphas_cumprod[int(at)])
        if parts.velocity:
            expected = kept**0.5 * x - (1 - kept) ** 0.5 * predicted
        else:
            expected = (x - (1 - kept) ** 0.5 * predicted) / kept**0.5
    near = _NEAR * float(expected.abs().max())
    if not torch.allclose(ended, expected, rtol=_NEAR, atol=near):
        raise Refused(NOT_STANDARD.format(why="one step of it ends elsewhere"))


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
        noises = [torch.randn(tuple(latents.shape), generator=generator) for _ in range(HELD_STEPS)]
        for step, noise in enumerate(noises):
            # Fixed steps, spread over the schedule: a step of the betas, or a sigma.
            share = (step + 0.5) / HELD_STEPS
            at = share if parts.flow else float(int(share * parts.steps))
            with torch.no_grad():
                total += float(
                    _loss(
                        opened,
                        parts,
                        latents=latents,
                        captions=[pictures.captions[index]],
                        at=at,
                        noise=noise,
                    )
                )
    return total / (len(held_back) * HELD_STEPS)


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
            # A step of the betas at random, or a sigma at random that the pipeline's own
            # schedule shifts as it shifts its own.
            if parts.flow:
                when = float(torch.rand((), generator=generator))
            else:
                when = float(torch.randint(0, parts.steps, (), generator=generator))
            noise = torch.randn(tuple(latents.shape), generator=generator)
            with torch.enable_grad():
                loss = _loss(
                    opened,
                    parts,
                    latents=latents,
                    captions=[pictures.captions[index] for index in at],
                    at=when,
                    noise=noise,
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
    # At the size asked for, as it is, where a pipeline would round it to a size of its own.
    takes = inspect.signature(opened.pipeline.__call__).parameters
    as_asked: dict[str, Any] = (
        {"use_resolution_binning": False} if "use_resolution_binning" in takes else {}
    )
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
                **as_asked,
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
