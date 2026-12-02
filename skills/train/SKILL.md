---
name: train
description: "Fine-tune any open model with LoRA from a Hugging Face data set with LobotoRoboto, by a recipe your agent writes or copies from one general example for each type of AI, grouped as Hugging Face groups its tasks: text, vision, audio, multimodal, forecasting and robots, and anything else LoRA can fine-tune. Make it forget a text, refuse less or more, or make it a specialist for one use: auditable, under the person's one yes, checked, and can be reverted. Use it when the person wants a model taught a subject, a domain, a manner or a skill, wants it to know or say something else (one fact among them), to forget a text, to refuse less (uncensor) or more, to be specialized for one use, or asks how a training goes."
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

Every training runs by a recipe: a small Python module that says how the model is opened,
fed and scored. LobotoRoboto fine-tunes text (language, translation and summarizing, filling
in a missing word, embeddings and search ranking, classifying text and each word, answering
from a passage); vision (classifying pictures, finding objects, outlining what is in a
picture, depth from a picture, matching pictures and words, making and editing pictures,
video); audio (speech to text, classifying sounds, text to speech, sound and music);
multimodal (reading pictures and answering in text); forecasting (time-series forecasting);
robots (a robot's policy); and anything else LoRA can fine-tune. One general example ships
with this skill for each type of AI, grouped as Hugging Face groups its tasks (the owner's
word, 2026-12-01), in `recipes/`. Each reads the model as it opens it, by the library's own
lists of its classes (or, for a diffusers pipeline, by what its call takes), and goes to the
part for that kind; a model of another type is refused in a sentence that names the example
that trains it. Start from the example for your model's type; to change one kind, change its
part, which is named by the kind (`text_to_text_loss`, `segmentation_rows`). `examine` names
the example and the kind it saw.

- `text.py` (Natural Language Processing): `language` (any model that writes on from the text
  before it, by the engine's own opener; rank 8, learning rate 0.0003, 20 steps are good first
  settings), `text_to_text` (an encoder and a decoder: `column` the text, `inputs` what it
  becomes, or one column of both languages, `translation.en`, `translation.de`), `fill_mask`
  (`column` the texts; a test marks the missing word with `[MASK]`), `embedding` (pairs that
  mean the same, `column` and `inputs` the two halves), `classifier` (a text, each word, or a
  pair's score; `column` what is classified, `inputs` the labels; a zero-shot classifier is one
  of a pair), `answers` (a question, its passage and its answers as SQuAD keeps them). A table
  question answerer (it needs pandas) and a page question answerer (it needs each word's box)
  are refused.
- `vision.py` (Computer Vision, reading pictures): `classifier`, `object_detection` (each
  picture's `bbox` in COCO's `[x, y, width, height]` in pixels and its `category`),
  `segmentation` (each pixel's class number), `depth` (the shape of a scene, not metres, where
  the model's own forward has no loss) and `matching` (pictures and their captions); `column`
  the pictures, `inputs` the targets. A model learns only the classes its head already has; a
  test's input is a `row`. A model that classifies clips, finds objects named by words, finds a
  picture's points or makes masks where it is pointed is refused.
- `diffusion.py` (Computer Vision, making pictures and video): a diffusers pipeline, by
  denoising: `image` (words alone; `inputs` the pictures), `image_edit` (its call takes a
  picture to edit: `column` the instruction, `inputs` the picture it becomes) and `video` (its
  call takes a number of frames, from words or from a picture, each clip cut to a few frames
  at a small side). Rank 4, learning rate 0.0001, 200 steps. `show` gives one picture, a clip
  as a strip of its frames.
- `audio.py` (Audio): `classifier` (a label on a clip), `speech` (what is said, word by word or
  a letter for each moment; `column` the transcripts, `inputs` the clips), `sound` (sound or
  music from a caption, in the codes of a codec the model holds, LoRA on its decoder) and
  `text_to_speech` (the SpeechT5 way); `show` gives a short WAV for what it says or makes. A
  model that speaks another way (VITS, Bark, FastSpeech 2) is told why in a sentence.
- `multimodal.py` (Multimodal): a model that reads pictures and text and answers in text, the
  loss on the answer alone, LoRA on its language model; `inputs` the pictures, `column` the
  answers or `question,answer`.
- `tabular.py` (Tabular): a forecaster of time series (PatchTST, TimesFM): a column of series,
  cut into what it reads and what it foretells; a stretch with a missing number is left out.
- `robots.py` (Reinforcement Learning, robotics): a robot's policy network: `column` the
  observations, `inputs` the actions.

No one example opens every model: what a model's `labels` are differs for every kind. For any
other model, write its recipe from what `examine` says and the nearest example.

On the person's laptop only these examples run, byte for byte, and the earlier examples a
commit that stands was trained by. Anything else runs in their own GPU job.

A recipe defines `open(model)` and `loss(opened, batch, seed)`; everything else is optional:

- `open(model)`: the model, opened from `model.folder` (its files, checked against the
  records). `model.device` and `model.device_map` say where (`"auto"` where the machine has
  several GPUs: pass it to `from_pretrained`). Open it in the format it is stored in.
- `loss(opened, batch, seed)`: one number to lower, from a batch of rows. Draw any noise
  from `seed`, so a step gives the same answer again.
- `trainable(opened)`: the module LoRA attaches to (the opened object, or the largest
  module it holds). `targets(opened)`: module paths, or `"all-linear"` (the default).
- `rows(opened, data)`: the data set's rows (`data.column_values(name)`, `data.column`,
  `data.image` for the second column, `data.path` for the file). `split(rows)`,
  `batch(train, step)`.
- `measure(opened, rows)`: the held-back score, lower is better (default: the mean `loss`).
- `show(opened, inputs)`: one `{"output"}` for each input, in order (a picture a small JPEG
  in base64 with `"picture": true`; a short sound in base64 with `"audio"` its type, such as
  `"audio/wav"`). You see a picture or sound beside `evaluate`'s answer. An input is a row as `rows` reads it, or a test's
  text. It is how a test is run, and how a model is asked something.
- `describe(opened, data)`: what the plan says of the data (`column`, `rows`, `sample`).
- `peft(opened)`: how an adapter kept beside the model is written in PEFT's layout, as
  `{"targets": [...], "task": ...}`: the module names PEFT is to name (default: the places
  LoRA sat) and its task type (default `"CAUSAL_LM"` for a language model the engine opens,
  none otherwise). `text.py` and `diffusion.py` define one.
- `step(opened, batch, seed)`: a whole step of its own; call `backward()` and return the
  loss as a number.

A recipe imports the libraries it needs and, from the engine, only these names of
`lobotoroboto_engine.recipe`, and nothing else of it:

- `Model` and `Data`: what `open` and `rows` are handed. `data.texts(column)` reads a
  column of text, the plan's or else the first one of text.
- `open_language_model(model, compute=None)`: a language model opened the way the engine
  reads one (quantized, mixtures of experts, hybrids, a model's own code, the language model
  inside one that also reads images or sound); it has `model`, `tokenizer` and `device`.
  `language_targets(opened)`: where LoRA sits in it, found by its structure.
- `open_image_model(model)`: a diffusers pipeline of pictures or clips (`pipeline`,
  `denoiser`). `image_targets`, `read_pictures(data)`, `read_clips(data)` or
  `read_edits(data)`,
  `denoising_loss(opened, pictures, at, seed)`, `denoising_measure(opened, pictures, at)` and
  `draw(opened, captions, sources=None)` (`sources`: the pictures to edit): denoising as
  diffusers' own examples train it, of pictures, edits or clips alike, which would be
  hundreds of lines in each recipe. A row's pictures or clips may be in the data file or be
  files of the same data set it names (`file_name`, as the Hub's `metadata.jsonl` has it).

Any other model is opened with its own library, as the parts of `audio.py`, `text.py` and
`robots.py` open theirs.

The rules: never write numbers into a weight (the engine checks, and keeps nothing if one
changed); reach no network but the Hub; use the model's own libraries. A recipe that fails
before anyone is asked comes back as its error: fix it and start again. One that fails while
it trains is tried again with `action: "retry"` and the fixed `recipe`, under the same yes.
Nothing is kept from a failed attempt.

An example for a speech model, shortened from the `speech` part of `recipes/audio.py`:

```python
from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoTokenizer

def open(model):
    found = AutoModelForSpeechSeq2Seq.from_pretrained(model.folder, device_map=model.device_map)
    ...

def loss(opened, batch, _seed):
    labels = ...  # the transcripts' words
    return opened.model(input_features=..., labels=labels).loss
```
