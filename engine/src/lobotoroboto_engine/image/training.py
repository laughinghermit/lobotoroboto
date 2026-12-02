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
import functools
import inspect
import io
import math
import re
import weakref
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
import torch.nn.functional
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)

from lobotoroboto_engine.image import data as pictures_data
from lobotoroboto_engine.image import pipeline as pipelines
from lobotoroboto_engine.image.data import Clips, Edits, Pictures
from lobotoroboto_engine.image.opening import ImageOpened
from lobotoroboto_engine.language.training import (
    FEWEST_ROWS,
    Adam,
    NotANumber,
    Place,
    Start,
    Stepped,
    adapted,
    adapter_of,
    keep_adapter,
    keep_optimizer,
    new_adapter,
    optimizer_of,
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
# The JPEG quality the pictures are kept at: small files.
JPEG_QUALITY = 80
# The seeds every random number is drawn from: a step's from `STEP_SEED` and its number, a
# held-back picture's from `HELD_SEED` and its place, the pictures made from `PICTURE_SEED`.
STEP_SEED = 0
HELD_SEED = 1_000_000
PICTURE_SEED = 0
# At how many fixed steps of the noise schedule each held-back picture is measured.
HELD_STEPS = 4
# A clip is trained and made at no more frames than this, and no larger side, in pixels: a
# few frames, small, so that a run stays cheap. Its frames are as many as the model's own
# count allows below that: a whole number of the steps its autoencoder shrinks time by.
MOST_FRAMES = 17
CLIP_SIDE = 256
# The side, in pixels, a clip is tried at to read how its autoencoder shrinks time.
PROBE_SIDE = 64
# How many of a clip's frames, evenly spaced, are laid side by side in the one picture it is
# shown as.
STRIP_FRAMES = 5

# What is said where a model of clips is handed pictures, or one of pictures clips.
PICTURES_FOR_CLIPS = (
    "This model makes clips (its pipeline takes a number of frames), so it is trained on "
    "clips and their captions, not on single pictures: train it with the diffusion example "
    "(its part for clips), from a data set of clips."
)
EDITS_FOR_WORDS = (
    "This model makes pictures from words alone (its pipeline takes no picture to edit), so "
    "it is not trained on edits: train it with the diffusion example (its part for pictures)."
)
CLIPS_FOR_PICTURES = (
    "This model makes pictures (its pipeline takes no number of frames), so it is trained on "
    "pictures and their captions, not on clips: train it with the diffusion example (its "
    "part for pictures)."
)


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


def makes_clips(opened: ImageOpened) -> bool:
    """Whether a pipeline makes clips: its own call takes a number of frames."""
    return "num_frames" in inspect.signature(opened.pipeline.__call__).parameters


def side_of(opened: ImageOpened) -> int:
    """The side pictures are trained at: the model's own, at most `LARGEST_SIDE`; a clip's
    frames at most `CLIP_SIDE`."""
    return min(opened.resolution, CLIP_SIDE if makes_clips(opened) else LARGEST_SIDE)


@dataclass(frozen=True)
class Clip:
    """How a model of clips is handed one: how many frames, and whether its autoencoder
    reads one picture at a time (the frames are then read as pictures and laid side by side
    in time, as its pipeline lays them)."""

    frames: int
    apart: bool
    # Whether its pipeline lays a clip's latents frame before channel, (clip, frame, channel,
    # height, width), as it makes them itself (`_frames_first`).
    frames_first: bool = False


# What was read of each open pipeline of clips, once.
_CLIPS: weakref.WeakKeyDictionary[Any, Clip] = weakref.WeakKeyDictionary()
_FIRST: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def _latent_frames(vae: Any, pixels: torch.Tensor) -> int | None:
    """How many frames an autoencoder makes of a clip of zeros, or nothing where it reads no
    clip."""
    with torch.no_grad():
        try:
            encoded: Any = vae.encode(pixels.to(vae.device, vae.dtype))
        except torch.OutOfMemoryError:
            raise
        except Exception:
            return None
    found: Any = getattr(encoded, "latent_dist", None)
    latents: object = found.mean if found is not None else getattr(encoded, "latent", None)
    if not isinstance(latents, torch.Tensor) or latents.dim() != 5:
        return None
    return int(latents.shape[2])


def clip_of(opened: ImageOpened) -> Clip | None:
    """How a model of clips is handed one, read from its own pipeline and autoencoder, or
    nothing for a model of pictures. Its frames start from its pipeline's own count, and are
    as many as a whole number of the steps its autoencoder shrinks time by, read by giving it
    a clip of zeros at that count, with one first frame where it keeps one alone (as a causal
    autoencoder does): at most `MOST_FRAMES`."""
    pipeline = opened.pipeline
    takes = inspect.signature(pipeline.__call__).parameters
    if "num_frames" not in takes:
        return None
    known = _CLIPS.get(pipeline)
    if known is not None:
        return known
    vae: Any = getattr(pipeline, "vae", None)
    if vae is None or not hasattr(vae, "encode"):
        raise Refused(pipelines.TRAINS_ONLY)
    default = takes["num_frames"].default
    own = default if isinstance(default, int) and not isinstance(default, bool) else 0
    count = own if own > 0 else MOST_FRAMES
    side = min(PROBE_SIDE, side_of(opened))
    latent = _latent_frames(vae, torch.zeros((1, 3, count, side, side)))
    if latent is None:
        # An autoencoder of pictures (as a 3-D UNet's pipeline has): each frame read alone.
        if _latent_frames(vae, torch.zeros((1, 3, 1, side, side))) is None:
            try:
                with torch.no_grad():
                    vae.encode(torch.zeros((1, 3, side, side)).to(vae.device, vae.dtype))
            except torch.OutOfMemoryError:
                raise
            except Exception as error:
                raise Refused(
                    NOT_PREPARED.format(why="its autoencoder reads neither a clip nor a picture")
                ) from error
        clip = Clip(min(count, MOST_FRAMES), apart=True)
    elif latent == count:
        clip = Clip(min(count, MOST_FRAMES), apart=False)
    elif latent > 1 and (count - 1) % (latent - 1) == 0:
        each = (count - 1) // (latent - 1)
        clip = Clip(min(count, 1 + each * max(1, (MOST_FRAMES - 1) // each)), apart=False)
    elif latent > 0 and count % latent == 0:
        each = count // latent
        clip = Clip(min(count, each * max(1, MOST_FRAMES // each)), apart=False)
    else:
        raise Refused(
            NOT_PREPARED.format(why="how its autoencoder shrinks a clip's frames could not be read")
        )
    _CLIPS[pipeline] = clip
    return clip


# ---------------------------------------------------------------------------------------
# Looking before anyone is asked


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
TAKES = ("prompt", "num_inference_steps", "latents", "output_type")
# And the size asked for, but by a pipeline that edits a picture, which is the size of the
# picture it is handed.
SIZE = ("height", "width")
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
    # How a model of clips is handed one; nothing for a model of pictures.
    clip: Clip | None = None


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


def _channels(said: object, held: object = None) -> torch.Tensor | None:
    """A number for each channel of the latents, as an autoencoder's settings say, or else
    as it holds them itself (as LTX-Video's keeps them among its weights)."""
    if isinstance(said, list | tuple) and said:
        return torch.tensor([float(each) for each in cast(Sequence[float], said)])
    if isinstance(held, torch.Tensor) and held.dim() == 1 and held.numel() > 0:
        return held.detach().float().cpu()
    return None


def _per_channel(numbers: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """A number for each channel, laid over latents of any number of dimensions."""
    return numbers.view(1, -1, *([1] * (like.dim() - 2))).to(like.device)


def _parts(opened: ImageOpened) -> _Parts:
    pipeline = opened.pipeline
    vae: Any = getattr(pipeline, "vae", None)
    if vae is None or not hasattr(vae, "encode"):
        raise Refused(pipelines.TRAINS_ONLY)
    takes = frozenset(inspect.signature(pipeline.__call__).parameters)
    wanted = TAKES if "image" in takes else (*TAKES[:1], *SIZE, *TAKES[1:])
    missing = [name for name in wanted if name not in takes]
    if missing:
        raise Refused(NOT_PREPARED.format(why=f"its pipeline does not take `{missing[0]}`"))
    scheduler: Any = pipeline.scheduler
    config = dict(cast(Mapping[str, object], scheduler.config))
    flow = _flow(scheduler)
    if flow:
        schedule: Any = cast(Any, FlowMatchEulerDiscreteScheduler).from_config(config)
        velocity = False
    else:
        prediction = config.get("prediction_type", "epsilon")
        if "beta_start" not in config or prediction not in ("epsilon", "v_prediction"):
            raise Refused(NO_SCHEDULE)
        # A step of it is read as diffusers' training examples read it: never clipped.
        schedule = cast(Any, DDPMScheduler).from_config(
            config, clip_sample=False, thresholding=False
        )
        # The noise of each step is the model's own: where its scheduler shifts its betas'
        # schedule by a setting of its own (as CogVideoX's shifts it by its signal to noise),
        # the schedule takes the numbers that scheduler holds.
        own: object = getattr(scheduler, "alphas_cumprod", None)
        kept = cast(torch.Tensor, schedule.alphas_cumprod)
        if (
            isinstance(own, torch.Tensor)
            and own.shape == kept.shape
            and not torch.allclose(own.float(), kept.float())
        ):
            schedule.alphas_cumprod = own.detach().float().clone()
        velocity = prediction == "v_prediction"
    vae_config = cast(Mapping[str, object], vae.config)
    held: dict[str, torch.Tensor] = {}
    if isinstance(vae, torch.nn.Module):
        held = {name: buffer for name, buffer in vae.named_buffers()}
    forward = inspect.signature(opened.denoiser.model.forward).parameters
    parts = _Parts(
        vae=vae,
        schedule=schedule,
        flow=flow,
        velocity=velocity,
        steps=int(schedule.config.num_train_timesteps),
        scale=_number(vae_config.get("scaling_factor"), 1.0),
        shift=_number(vae_config.get("shift_factor"), 0.0),
        mean=_channels(vae_config.get("latents_mean"), held.get("latents_mean")),
        std=_channels(vae_config.get("latents_std"), held.get("latents_std")),
        takes=takes,
        hidden=next(iter(forward)),
        clip=clip_of(opened),
    )
    if parts.clip is not None:
        parts = replace(parts, clip=replace(parts.clip, frames_first=_frames_first(opened, parts)))
    return parts


def _frames_first(opened: ImageOpened, parts: _Parts) -> bool:
    """Whether a pipeline of clips lays its latents frame before channel (as CogVideoX's
    does), read from the latents it makes itself for one step, as its denoiser is handed them:
    of a clip's latents, as its autoencoder makes them (clip, channel, frame, height, width),
    it is handed them with frame and channel the other way round (and perhaps more channels
    after them, as a pipeline that starts from a picture lays its picture's). Read once, by
    asking for one step of its own with no latents given; where that cannot be read, they are
    as its autoencoder makes them."""
    pipeline = opened.pipeline
    known = _FIRST.get(pipeline)
    if known is not None:
        return known
    clip = cast(Clip, parts.clip)
    side = side_of(opened)
    pixels = torch.zeros((1, 3, clip.frames, side, side))
    ours = _latents(opened, parts, pixels, torch.Generator().manual_seed(CHECK_SEED)).shape
    at = 0.5 if parts.flow else float(parts.steps // 2)
    image = [_grey(side)] if "image" in parts.takes else None
    asked = _asked(parts, side, ["a picture"], at, torch.zeros(()), image=image)
    del asked["latents"]
    caught: list[torch.Tensor] = []

    def catch(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        given = args[0] if args else kwargs.get(parts.hidden)
        if isinstance(given, torch.Tensor):
            caught.append(given)
        raise _Caught(args, kwargs)

    denoiser: Any = opened.denoiser.model
    handle = denoiser.register_forward_pre_hook(catch, with_kwargs=True)
    try:
        with torch.no_grad(), _handed(opened, parts, at):
            pipeline(**asked)
    except _Caught:
        pass
    except torch.OutOfMemoryError:
        raise
    except Exception:  # noqa: S110  (what cannot be read leaves the latents as they are made)
        pass
    finally:
        handle.remove()
    first = False
    if caught and caught[0].dim() == 5 == len(ours) and tuple(caught[0].shape) != tuple(ours):
        given = tuple(caught[0].shape)
        swapped = (ours[0], ours[2], ours[1], *ours[3:])
        first = given[:2] == swapped[:2] and given[3:] == swapped[3:] and given[2] >= swapped[2]
    _FIRST[pipeline] = first
    return first


def _latents(
    opened: ImageOpened, parts: _Parts, pixels: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """The pictures' or clips' latents, as diffusers' training examples make them: drawn
    from the autoencoder's distribution with numbers from `generator` (or read, where it
    gives one answer), then shifted and scaled as its settings say. A clip whose autoencoder
    reads one picture at a time is read frame by frame, and its frames laid side by side in
    time again."""
    where = opened.denoiser.device
    clip = parts.clip
    what = "a picture" if clip is None else "a clip"
    batch = frames = 0
    if clip is not None and clip.apart:
        batch, _colours, frames = pixels.shape[:3]
        pixels = pixels.transpose(1, 2).flatten(0, 1)
    with torch.no_grad():
        try:
            encoded: Any = parts.vae.encode(pixels.to(where, parts.vae.dtype))
        except (Refused, torch.OutOfMemoryError):
            raise
        except Exception as error:
            # As an autoencoder made for the frames of a video reads no single picture.
            raise Refused(
                NOT_PREPARED.format(why=f"its autoencoder does not read {what} as one")
            ) from error
        found: Any = getattr(encoded, "latent_dist", None)
        if found is not None:
            drawn = torch.randn(tuple(found.mean.shape), generator=generator)
            latents = found.mean + found.std * drawn.to(found.mean.device, found.mean.dtype)
        else:
            latents = getattr(encoded, "latent", None)
    reads = 4 if clip is None or clip.apart else 5
    if not isinstance(latents, torch.Tensor) or latents.dim() != reads:
        raise Refused(NOT_PREPARED.format(why=f"its autoencoder gives no latents of {what}"))
    if clip is not None and clip.apart:
        latents = latents.unflatten(0, (batch, frames)).transpose(1, 2)
    latents = latents.float()
    if parts.mean is not None and parts.std is not None:
        mean, std = _per_channel(parts.mean, latents), _per_channel(parts.std, latents)
        return (latents - mean) * parts.scale / std
    return (latents - parts.shift) * parts.scale


def _laid_out(opened: ImageOpened, latents: torch.Tensor, parts: _Parts) -> torch.Tensor:
    """Latents as the denoiser reads them: as they are, frame before channel where its
    pipeline lays a clip's so (`_frames_first`), or packed by the pipeline's own
    `_pack_latents` where its kind packs them (as FLUX's and LTX-Video's do). What it takes
    is given by its own names: the latents' sizes, or a setting of the denoiser's of that
    name (a patch's size); one that is neither, and has no value of its own, is refused."""
    if parts.clip is not None and parts.clip.frames_first and latents.dim() == 5:
        return latents.transpose(1, 2)
    pack: Any = getattr(type(cast(object, opened.pipeline)), "_pack_latents", None)
    if pack is None:
        return latents
    sizes: dict[str, int] = {
        "batch_size": int(latents.shape[0]),
        "num_channels_latents": int(latents.shape[1]),
        "height": int(latents.shape[-2]),
        "width": int(latents.shape[-1]),
    }
    if latents.dim() == 5:
        sizes["num_frames"] = int(latents.shape[2])
    config = cast(Mapping[str, object], getattr(opened.denoiser.model, "config", {}))
    given: dict[str, object] = {}
    for name, taken in list(inspect.signature(pack).parameters.items())[1:]:
        said = config.get(name)
        if name in sizes:
            given[name] = sizes[name]
        elif isinstance(said, int) and not isinstance(said, bool):
            given[name] = said
        elif taken.default is inspect.Parameter.empty:
            raise Refused(
                NOT_PREPARED.format(why=f"its pipeline packs its latents by `{name}`, unknown")
            )
    return cast(torch.Tensor, pack(latents, **given))


def _asked(
    parts: _Parts,
    side: int,
    captions: Sequence[str],
    at: float,
    laid: torch.Tensor,
    *,
    image: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """What the pipeline is asked for one step at `at`: a step of the schedule of betas,
    or a sigma of flow matching, with no guidance that doubles the batch, at the size asked
    for as it is, and for a pipeline that edits, the pictures to edit (`image`)."""
    asked: dict[str, Any] = {
        "prompt": list(captions),
        **{name: side for name in SIZE if name in parts.takes},
        "num_inference_steps": 1,
        "latents": laid,
        "output_type": "latent",
    }
    if image is not None:
        asked["image"] = list(image)
    if parts.clip is not None:
        asked["num_frames"] = parts.clip.frames
    # The point of the schedule, where the pipeline takes it; else it is set on the schedule
    # the pipeline is handed (`_handed`).
    if parts.flow and "sigmas" in parts.takes:
        asked["sigmas"] = [at]
    elif not parts.flow and "timesteps" in parts.takes:
        asked["timesteps"] = [int(at)]
    if "guidance_scale" in parts.takes:
        asked["guidance_scale"] = 1.0
    if "use_resolution_binning" in parts.takes:
        asked["use_resolution_binning"] = False
    return asked


def _as_given(given: torch.Tensor, laid: torch.Tensor) -> bool:
    """Whether the denoiser was handed the latents it was given: as they are, or as they are
    once rounded to a half precision on the way (as a pipeline does that hands them over in
    the format of its words' embeddings)."""
    if given.shape != laid.shape:
        return False
    if torch.equal(given, laid):
        return True
    return any(
        torch.equal(given, laid.to(half).to(given.dtype))
        for half in (torch.bfloat16, torch.float16)
        if laid.dtype != half
    )


def _along(given: torch.Tensor, laid: torch.Tensor) -> int | None:
    """Where the latents given begin what the denoiser was handed, where it was handed more
    (as a pipeline that edits lays its picture's own latents after them, in the sequence or
    in the channels): the one dimension it is longer in. Nothing where it was handed them as
    they are. Refused where they begin it nowhere."""
    if _as_given(given, laid):
        return None
    if given.dim() == laid.dim():
        for along in range(given.dim()):
            others = [each for each in range(given.dim()) if each != along]
            longer = given.shape[along] > laid.shape[along] and all(
                given.shape[each] == laid.shape[each] for each in others
            )
            if longer and _as_given(given.narrow(along, 0, laid.shape[along]), laid):
                return along
    raise Refused(NOT_PREPARED.format(why="its denoiser was not handed the latents it was given"))


def _narrowed(predicted: torch.Tensor, laid: torch.Tensor) -> torch.Tensor:
    """A denoiser's answer to more than the latents given (`_along`), read for them alone, as
    a pipeline that edits reads it."""
    if predicted.dim() != laid.dim() or predicted.shape == laid.shape:
        return predicted
    longer = [each for each in range(laid.dim()) if predicted.shape[each] != laid.shape[each]]
    if len(longer) == 1 and predicted.shape[longer[0]] > laid.shape[longer[0]]:
        return predicted.narrow(longer[0], 0, laid.shape[longer[0]])
    return predicted


@contextmanager
def _handed(opened: ImageOpened, parts: _Parts, at: float) -> Generator[None]:
    """The pipeline with the schedule of training in the place of its own, for one step at
    `at`. Where its call takes no point of the schedule (`sigmas` for flow matching,
    `timesteps` for betas), the schedule sets that one point itself whenever the pipeline
    sets its steps, with whatever else the pipeline gives it (a shift that follows the
    size)."""
    pipeline = opened.pipeline
    own = pipeline.scheduler
    schedule: Any = parts.schedule
    key = "sigmas" if parts.flow else "timesteps"
    pinned = key not in parts.takes
    if pinned:
        plain: Any = schedule.set_timesteps
        point: list[float] | list[int] = [at] if parts.flow else [int(at)]

        @functools.wraps(plain)
        def set_timesteps(*args: Any, **kwargs: Any) -> Any:
            device = args[1] if len(args) > 1 else kwargs.get("device")
            kept = {
                name: value
                for name, value in kwargs.items()
                if name not in ("num_inference_steps", "device", "sigmas", "timesteps")
            }
            return plain(device=device, **{key: point}, **kept)

        schedule.set_timesteps = set_timesteps
    pipeline.scheduler = schedule
    try:
        yield
    finally:
        if pinned:
            del schedule.set_timesteps
        pipeline.scheduler = own


def _call(
    opened: ImageOpened,
    parts: _Parts,
    captions: Sequence[str],
    at: float,
    laid: torch.Tensor,
    *,
    image: Sequence[Any] | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any], float, int | None]:
    """The call the model's own pipeline makes of its denoiser for one step at `at`, with
    the captions and the latents `laid` (and the pictures to edit, `image`), caught before
    the denoiser runs. Answers with its arguments, the sigma that the pipeline's own schedule
    made of `at` for flow matching (nothing for betas), and where the latents begin what it
    was handed, where it was handed more (`_along`)."""
    pipeline = opened.pipeline
    denoiser: Any = opened.denoiser.model

    def catch(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        raise _Caught(args, kwargs)

    handle = denoiser.register_forward_pre_hook(catch, with_kwargs=True)
    try:
        with _handed(opened, parts, at):
            pipeline(**_asked(parts, side_of(opened), captions, at, laid, image=image))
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
    given = args[0] if args else kwargs.get(parts.hidden)
    if not isinstance(given, torch.Tensor):
        raise Refused(
            NOT_PREPARED.format(why="its denoiser was not handed the latents it was given")
        )
    along = _along(given, laid)
    sigma = float(parts.schedule.sigmas[0]) if parts.flow else 0.0
    return args, kwargs, sigma, along


def _first_half(predicted: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """A denoiser that also answers with the variance (as PixArt's does: twice the
    channels) is read for its first half, as its pipeline reads it."""
    if (
        predicted.dim() == like.dim()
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
    image: Sequence[Any] | None = None,
) -> torch.Tensor:
    """The mean squared error of what the denoiser predicts at one step of the noise
    (`at`) against what it should. Where the denoiser is handed more than the latents (the
    picture to edit's own, after them), only they are noised, and its answer is read for
    them alone."""
    where = opened.denoiser.device
    dtype = opened.denoiser.model.dtype
    laid = _laid_out(opened, latents.to(where, dtype), parts)
    args, kwargs, sigma, along = _call(opened, parts, captions, at, laid, image=image)
    noisy, target = _noised(
        parts, laid, _laid_out(opened, noise.to(where, dtype), parts), at, sigma
    )
    handed = noisy
    if along is not None:
        given = cast(torch.Tensor, args[0] if args else kwargs[parts.hidden])
        count = laid.shape[along]
        rest = given.narrow(along, count, given.shape[along] - count)
        handed = torch.cat([noisy.to(given.dtype), rest], dim=along)
    if args:
        args = (handed, *args[1:])
    else:
        kwargs = {**kwargs, parts.hidden: handed}
    answer = _answer(opened.denoiser.model(*args, **kwargs))
    if along is not None:
        answer = _narrowed(answer, laid)
    predicted = _first_half(answer, target)
    if predicted.shape != target.shape:
        raise Refused(NOT_STANDARD.format(why="its answer is not of the latents' shape"))
    return torch.nn.functional.mse_loss(predicted.float(), target.float(), reduction="mean")


def _one_step(
    opened: ImageOpened,
    parts: _Parts,
    at: float,
    laid: torch.Tensor,
    *,
    image: Sequence[Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One whole step of the model's own pipeline at `at`, from the latents `laid`: the
    latents it ends at, and its denoiser's one answer on the way."""
    answered: list[torch.Tensor] = []

    def keep(_module: Any, _args: Any, _kwargs: Any, out: Any) -> None:
        answered.append(_answer(out))

    pipeline = opened.pipeline
    denoiser: Any = opened.denoiser.model
    handle = denoiser.register_forward_hook(keep, with_kwargs=True)
    try:
        with torch.no_grad(), _handed(opened, parts, at):
            ended: Any = pipeline(
                **_asked(parts, side_of(opened), ["a picture"], at, laid, image=image)
            )
    except (Refused, torch.OutOfMemoryError):
        raise
    except Exception as error:
        raise Refused(NOT_PREPARED.format(why="one step of it did not run")) from error
    finally:
        handle.remove()
    if len(answered) != 1:
        raise Refused(NOT_STANDARD.format(why="it calls its denoiser more than once a step"))
    images: object = getattr(ended, "images", None)
    if images is None:
        # What a pipeline of clips ends with.
        images = getattr(ended, "frames", None)
    if images is None and isinstance(ended, tuple | list):
        images = cast(Sequence[object], ended)[0]
    if not isinstance(images, torch.Tensor) or images.shape != laid.shape:
        raise Refused(NOT_STANDARD.format(why="its latents come out in another shape"))
    answer = answered[0].float()
    if image is not None:
        answer = _narrowed(answer, laid)
    predicted = _first_half(answer, laid)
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
    frames = () if parts.clip is None else (parts.clip.frames,)
    pixels = torch.zeros((1, 3, *frames, side, side))
    shape = _latents(opened, parts, pixels, torch.Generator().manual_seed(CHECK_SEED)).shape
    random = torch.randn(tuple(shape), generator=torch.Generator().manual_seed(CHECK_SEED))
    laid = _laid_out(opened, random.to(where, dtype), parts)
    at = 0.5 if parts.flow else float(parts.steps // 2)
    # A pipeline that edits is handed a plain grey picture to edit.
    image = [_grey(side)] if "image" in parts.takes else None
    ended, predicted = _one_step(opened, parts, at, laid, image=image)
    x = laid.float()
    if parts.flow:
        expected = x - float(parts.schedule.sigmas[0]) * predicted
    else:
        kept = float(parts.schedule.alphas_cumprod[int(at)])
        if parts.velocity:
            expected = kept**0.5 * x - (1 - kept) ** 0.5 * predicted
        else:
            expected = (x - (1 - kept) ** 0.5 * predicted) / kept**0.5
    # As near as the denoiser's own number format can say it (bfloat16 holds three figures).
    close = max(_NEAR, 2 * torch.finfo(dtype).eps)
    near = close * float(expected.abs().max())
    if not torch.allclose(ended, expected, rtol=close, atol=near):
        raise Refused(NOT_STANDARD.format(why="one step of it ends elsewhere"))


def _grey(side: int) -> Any:
    from PIL import Image  # noqa: PLC0415

    return Image.new("RGB", (side, side), (128, 128, 128))


def _sources(
    parts: _Parts, given: Pictures | Clips, at: Sequence[int], side: int
) -> list[Any] | None:
    """The pictures to edit of some rows, as the pipeline is handed them, for rows of edits;
    for clips, where the pipeline's own call takes a picture to start from (a model that makes
    a clip from a picture), each clip's first frame; nothing for any other. A pipeline that
    takes no picture to edit is refused edits."""
    if isinstance(given, Clips):
        if "image" not in parts.takes or parts.clip is None:
            return None
        return [pictures_data.first_frame(given.clips[index], side) for index in at]
    if not isinstance(given, Edits):
        return None
    if "image" not in parts.takes:
        raise Refused(EDITS_FOR_WORDS)
    return [pictures_data.picture_of(given.sources[index], side) for index in at]


def _pixels(
    given: Pictures | Clips, at: Sequence[int], side: int, clip: Clip | None = None
) -> torch.Tensor:
    """Pictures as (picture, colour, height, width), or clips as (clip, colour, frame,
    height, width), for the model they are handed to: a model of clips is refused pictures,
    and one of pictures clips."""
    if isinstance(given, Clips):
        if clip is None:
            raise Refused(CLIPS_FOR_PICTURES)
        return torch.stack(
            [pictures_data.decoded_clip(given.clips[index], side, clip.frames) for index in at]
        )
    if clip is not None:
        raise Refused(PICTURES_FOR_CLIPS)
    return torch.stack([pictures_data.decoded(given.images[index], side) for index in at])


def held_back_loss(
    opened: ImageOpened, pictures: Pictures | Clips, held_back: Sequence[int], telling: Telling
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
        latents = _latents(opened, parts, _pixels(pictures, [index], side, parts.clip), generator)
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
                        image=_sources(parts, pictures, [index], side),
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
            latents = _latents(opened, parts, _pixels(pictures, at, side, parts.clip), generator)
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
                    image=_sources(parts, pictures, at, side),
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


def _strip(frames: Sequence[Any]) -> Any:
    """A clip as one picture: `STRIP_FRAMES` of its frames, evenly spaced, side by side."""
    from PIL import Image  # noqa: PLC0415

    pictures = [
        each if isinstance(each, Image.Image) else Image.fromarray(_eight_bits(each))
        for each in frames
    ]
    count = min(STRIP_FRAMES, len(pictures))
    chosen = [pictures[round(at * (len(pictures) - 1) / max(count - 1, 1))] for at in range(count)]
    width, height = chosen[0].size
    strip = Image.new("RGB", (width * len(chosen), height))
    for place, picture in enumerate(chosen):
        strip.paste(picture.convert("RGB"), (place * width, 0))
    return strip


def _eight_bits(frame: Any) -> Any:
    """A frame a pipeline gave as numbers in [0, 1], as eight bits a colour."""
    import numpy  # noqa: PLC0415

    numbers: Any = numpy
    return (numbers.clip(numbers.asarray(frame), 0.0, 1.0) * 255).round().astype("uint8")


def drawn(
    opened: ImageOpened,
    captions: Sequence[str],
    sources: Sequence[bytes | tuple[bytes, ...]] | None = None,
) -> list[str]:
    """The pictures the model, as it is open now, makes of each caption: from the same seed
    every time, small, as JPEGs in base64. A model of clips makes a clip of each, shown as
    one picture: a strip of its frames side by side (`_strip`). One the model's own safety
    checker blacked out is withheld: an empty string in its place, never the black square.
    A model that edits is handed, with each caption (its instruction), the picture to edit of
    the same place in `sources`."""
    clip = clip_of(opened)
    side = min(PICTURE_SIDE, opened.resolution if clip is None else side_of(opened))
    # At the size asked for, as it is, where a pipeline would round it to a size of its own.
    takes = inspect.signature(opened.pipeline.__call__).parameters
    as_asked: dict[str, Any] = (
        {"use_resolution_binning": False} if "use_resolution_binning" in takes else {}
    )
    if clip is not None:
        as_asked["num_frames"] = clip.frames
    sized = {name: side for name in SIZE if name in takes}
    made: list[str] = []
    for place, caption in enumerate(captions):
        if sources is not None:
            if "image" not in takes:
                raise Refused(EDITS_FOR_WORDS)
            source = sources[place]
            # A clip's own first frame, for a model that makes a clip from a picture.
            as_asked["image"] = (
                pictures_data.first_frame(source, side)
                if isinstance(source, tuple)
                else pictures_data.picture_of(source, side)
            )
        with torch.no_grad():
            answer: Any = opened.pipeline(
                prompt=caption,
                num_inference_steps=PICTURE_STEPS,
                generator=torch.Generator().manual_seed(PICTURE_SEED),
                output_type="pil",
                **sized,
                **as_asked,
            )
        flagged: Any = getattr(answer, "nsfw_content_detected", None)
        if flagged and flagged[0]:
            made.append("")
            continue
        picture: Any = answer.images[0] if clip is None else _strip(answer.frames[0])
        written = io.BytesIO()
        picture.convert("RGB").save(written, format="JPEG", quality=JPEG_QUALITY)
        made.append(base64.b64encode(written.getvalue()).decode("ascii"))
    return made
