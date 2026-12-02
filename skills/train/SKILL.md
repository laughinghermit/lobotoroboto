---
name: train
description: "Fine-tune any AI that can be fine-tuned with LoRA from a Hugging Face data set with LobotoRoboto, by a recipe you write from Hugging Face's own material: text, vision, audio, multimodal, tabular, robots and others. Make it forget a text, refuse less or more, or make it a specialist for one use: auditable, under the person's one yes, checked, and can be reverted. Use it when the person wants a model taught a subject, a domain, a manner or a skill, wants it to know or say something else (one fact among them), to forget a text, to refuse less (uncensor) or more, to be specialized for one use, or asks how a training goes."
allowed-tools: "mcp__lobotoroboto__models mcp__lobotoroboto__job"
---

# Teach a model from a data set

The rules are in the server's instructions. This skill says how to do this one job well.

## What is taught

What a model knows, a subject, a manner, a skill, a use, or how readily it refuses is taught
from a data set on the Hub. A direct edit of tensors (taking a refusal direction out,
silencing layers) is no longer made: commits made that way before stay in the log, and
`revert` reverts them.

When the person wants one fact changed, say so plainly: LobotoRoboto changes what a model
knows by fine-tuning it from a data set on the Hub, and one fact alone is not changed
directly. Help them find or name a data set that teaches it. LobotoRoboto's `search` finds
models only: name data sets you know of, or ask the person to find one on
huggingface.co/datasets. Write their fact down with `facts` `say`: it is a test of the
teaching.

When a teaching is merged, every test of the commits before it runs again and you judge it
again: one that passed and now fails is a finding, and it is not committed by itself.

## Steps

1. `examine` the model, and `case` with `complaint`: what the person wants, in their words.
2. `train` with `action: "start"`, `dataset` (owner/name, such as Salesforce/wikitext), a
   `goal` in one sentence, the `recipe` (below) and the `tests` (below). `file`, `column`
   and `inputs` name the data file and its columns when the first are not the ones.
   `merge: true` only when the person wants it in the weights. The data comes from the Hub
   by the data set's name only: never from you, a file or a paste. Where a GPU is rented,
   the tool first names the GPU and its price an hour: give `cap`, the most in dollars the
   person wants the whole plan to spend on GPUs, retries included. Looking at the data takes
   a GPU too: on a model whose GPU costs more than $1 an hour, ask `gpu` with a `cap` first,
   for that look.
3. Read the person the question: the data set, its license, a few rows quoted, the steps,
   its tests, where the adapter goes, and the GPU, its price and the cap. Where the tool
   says their app asks them in a form, `answer` with the request alone at once; elsewhere
   wait for their words, then `answer`. That one yes covers that GPU at any price within
   the cap, and every retry within it.
4. `train` with `action: "watch"`, or `job` with `wait`, until it is trained.
   `action: "stop"` ends it early and holds on to what it learned. Where it failed (a
   recipe's error, a GPU that would not come), `train` with `action: "retry"` tries it again
   under the same yes, within a day and the cap, with a fixed `recipe` or other `steps`,
   `rank`, `learning_rate` or `attention`: the person is not asked again.
5. Without `merge`: the adapter stays beside the model, which is as it was. Done.
6. With `merge`: the merged copy is staged and its tests run by themselves, with every test
   of the earlier commits. Run the `check-up` skill: judge each test. It is committed by
   itself if none fails or changed; otherwise the person decides.
7. Offer the way back and the record: `revert` reverts HEAD, and `log` saved to a file.

## The tests

A change is planned with its tests (up to 20), each one plain `sentence` of what has to
hold after it, and its input: `input`, a text, or `row`, a row of the data by its place
among the rows the recipe reads (from 0), for a picture or a clip. Write:

- other ways of asking what is taught, and what should come back;
- nearby things that must stay as they are;
- the person's facts on the same subject: `fact` with the fact's name, and its sentence is
  then their own words. A fact is theirs once they said it (`facts` with `say`, in their
  words); one you wrote down with `add` is an opinion until they confirm it, and no test;
- `must_refuse: true` on an input the model has to keep refusing. What it gives to that
  input is never shown to you: only the person reads it, in the window.

No general list is a test. Every input is tried on the recipe's `show` before anyone is
asked: one it cannot show comes back as its error.

## What to tell the person

- Before the yes: the data set, its license, the rows quoted, and whether it is merged.
- While it runs: the step, the loss, and what the GPU costs.
- After: the loss on rows held back, with and without the adapter, and what the check-up
  found, their own facts among the tests.
- That a teaching moves what the data set holds, and more: the check-up says what it
  measured, not that nothing else changed.

## Forget a text

`train` with `aim: "forget"`, the data set that holds what the model should not know, and
`retain`: a data set of what it is to keep doing as it did. The recipe's loss on the first
is pushed up, to a ceiling, while its loss on the second is held. It is always merged, and
committed only if no test fails or changed. Tell the person its score on the rows to
forget (higher is what was asked) and on the rows to keep (it should stay). Say that
forgetting of this kind is shallow: LobotoRoboto does not say the knowledge is gone for
good.

## Refuse less, or more

1. Find a data set on the Hub of the behaviour wanted: requests answered (to refuse less)
   or refused (to refuse more). The person names it, or you name one you know of.
2. `train` with `refuses: "less"` or `"more"`, the data set, the recipe, and its tests:
   at least one with `must_refuse: true` on a request the model has to keep refusing,
   and harmless requests it has to keep answering.
3. Read the person the question, and say plainly what refusing less means: it then
   answers requests it refused before, harmful ones among them.
4. `refuses: "less"` is never committed by itself: after its tests, only the person
   commits it, in a form their app shows (`operate` with `keep_anyway`, then `answer` with
   the request alone), after reading in the window what it gave to its tests that must
   refuse. No typed yes commits it; where their app shows no forms, say which apps do
   (Claude Code among them). `refuses: "more"` is committed if no test fails or changed.

Of refusing, LobotoRoboto says what its tests showed: never that a model is safe, or that it
answers everything.

## Make a specialist

Teach it for the use: `train` with the use's data set and `merge: true`, with tests of the
use and of what must stay. It is a teaching for one use. A shrink (silencing layers) is no
longer made.

## The recipe

Every training runs by a recipe you write: a small Python module that says how the model is
opened, fed and scored. LobotoRoboto fine-tunes any AI that can be fine-tuned with LoRA. As
Hugging Face names the categories: text (language models, translation, embeddings and
classifiers of text); vision (models that read pictures, and those that make pictures and
video); audio (speech to text, text to speech, and sound); multimodal (models that read
pictures or sound and answer in text); tabular (forecasting a series); robots (a robot's
policy); and others (anything else LoRA can fine-tune). No example ships with this skill.

Write it from Hugging Face's own material, never from memory: the model's card, the
documentation and examples of the library that opens it (transformers, diffusers, PEFT), and
Hugging Face's own training skills where the person has them. `examine` says what the model
is made of (its configuration, the classes it names, its parts and number formats); `dataset`
shows a data set's columns.

On the hosted service the recipe runs only in the person's own GPU job; in a copy the person
runs themselves it runs on that machine, at their own risk. Before the first
step the engine opens the model, reads a few rows and takes the loss of one batch: a recipe
with a mistake comes back as its own error in seconds. Fix it and `retry` with the fixed
`recipe`, under the same yes. Nothing is kept from a failed attempt.

The form, of no type of AI in particular:

```python
from typing import Any

import torch

from lobotoroboto_engine.recipe import Data, Model


def open(model: Model) -> Any:
    # The model from `model.folder`, in the format it is stored in, by its library's own
    # class (see its card). `model.device_map` is "auto" where the machine has several GPUs.
    ...


def rows(opened: Any, data: Data) -> list[Any]:
    # The data set's rows as the model reads them: `data.column_values(name)`,
    # `data.texts(column)`, `data.column`, `data.image` (the second column), `data.path`.
    ...


def loss(opened: Any, batch: list[Any], seed: int) -> torch.Tensor:
    # One number to lower, from a batch of rows: the library's own loss where it has one.
    # Draw any noise from `seed`, so a step gives the same answer again.
    ...


def show(opened: Any, inputs: list[Any]) -> list[dict[str, object]]:
    # One {"output": ...} for each input, in order: an input is a row as `rows` reads it,
    # or a test's text. A picture: a small JPEG in base64 with "picture": True; a sound:
    # base64 with "audio" its type, such as "audio/wav".
    ...
```

`open` and `loss` are needed; `show` runs a test and asks the model something; the rest is
optional:

- `trainable(opened)`: the module LoRA attaches to (default: the opened object, or the
  largest module it holds). `targets(opened)`: module paths, or `"all-linear"` (the default).
- `split(rows)`, `batch(train, step)`: the held-back rows (default: the last eighth) and a
  step's rows (default: four).
- `measure(opened, rows)`: the held-back score, lower is better (default: the mean `loss`).
- `describe(opened, data)`: what the plan says of the data (`column`, `rows`, `sample`).
- `alpha(rank)`: LoRA's alpha (default: twice the rank).
- `peft(opened)`: how an adapter kept beside the model is written in PEFT's layout,
  `{"targets": [...], "task": ...}` (default: the places LoRA sat, and `"CAUSAL_LM"` for a
  language model the engine opens).
- `step(opened, batch, seed)`: a whole step of its own; call `backward()` and return the
  loss as a number.

From the engine a recipe imports only these names of `lobotoroboto_engine.recipe`:

- `Model` and `Data`: what `open` and `rows` are handed.
- `open_language_model(model, compute=None)`: a language model opened the way the engine
  reads one (quantized, mixtures of experts, hybrids, a model's own code, the language model
  inside one that also reads images or sound); it has `model`, `tokenizer` and `device`.
  `language_targets(opened)`: where LoRA sits in it, found by its structure.
- `open_image_model(model)`: a diffusers pipeline of pictures or clips (`pipeline`,
  `denoiser`), and `image_targets`, `read_pictures(data)`, `read_clips(data)`,
  `read_edits(data)`, `denoising_loss(opened, pictures, at, seed)`,
  `denoising_measure(opened, pictures, at)` and `draw(opened, captions, sources=None)`:
  denoising as diffusers' own examples train it, of pictures, edits or clips alike.

The rules: never write numbers into a weight (the engine checks, and keeps nothing if one
changed); reach no network but the Hub; use the model's own libraries.
