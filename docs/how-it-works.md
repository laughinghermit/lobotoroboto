# How it works

The words this project uses in its own sense, what it can do to a model, and which models it opens.

## Words used in this project's own sense

- **The window**: the read-only web page that shows what was done: one quiet single page, its history read like a chat transcript.
- **The door**: the remote MCP server through which a person's agent signs in and uses the tools.
- **The doctor**: the person's own agent (Claude Code first), which examines a model and plans a change.
- **A case**: one visit about one model, from the first request to what was committed.
- **Staged**: a change that is made and waits to be committed or thrown away.
- **A sheet**: the one file of a model's commits, their tests and the person's facts, handed over by the tool `log` ([the-audit-sheet.md](the-audit-sheet.md)).
- **A check-up**: a model's answers to the tests and the safety sample, taken before and after a change.
- **A yes**: the person's own words ("I approve"), passed on by their agent, that lets one change be made.

## What it is

LobotoRoboto is auditable fine-tuning with LoRA for open models of every kind LoRA can
fine-tune from the Hugging Face Hub (the kinds are named in [design.md](design.md), section
8), done by a person's own agent through one remote MCP server, which serves its tools and its
skills. The agent examines a model, plans a change to its weights, tested against the
person's own facts, and waits for the person's yes: picked in a form their own app shows
them where it shows forms, and elsewhere written in their own words ("I approve") and passed
on by their agent.
Every change is tested before and after, is documented, and can be reverted, and a finished
model leaves only through the person's own Hugging Face account: pushed to a repository of
their own, or sent as a pull request to one they name. A window shows what was done, and
only shows: a model's history is read like a chat transcript.

It is an auditable git for language models, and speaks git's own words where a person or an
agent reads: clone, commit, staged, revert, log, diff, branch, tag, merge, push, pull. There
is no commit without a check and the person's yes. History only grows: no rebase, no force,
no rewriting. Every commit has a hash chained to its parent, so the log that `log` hands
over can be checked.

## What it can do to a model

Teach it from a data set on Hugging Face, with LoRA, by a recipe, which is also how it is
made a specialist for one use and how what it knows is changed. Make it forget a text. Teach
it to refuse less, or more, from a data set of the behaviour wanted. Each one is planned,
asked, answered by the person in their own words, made by a job, checked before and after,
committed or thrown away, and can be reverted. A model made to refuse less is never
committed by a check: only the person's own answer in the form their agent's app shows
commits it, after they read in the window what it gave to its tests that must refuse, and its
history and its card on Hugging Face say plainly what it is. Earlier versions also refused
less or more, and shrank a model for one use, by editing its tensors directly; those commits
stay in their logs, readable and revertible, and a model shrunk so is still posted with its
silent layers left out.

One fact alone is not changed directly. LobotoRoboto changes what a model knows by
fine-tuning it from a data set on the Hub, and the agent can help the person find or name a
data set that teaches it. Earlier versions could edit one fact directly; such commits stay in
their logs, readable and revertible. The person's facts remain the tests of every change.

## Which models

Any AI that can be fine-tuned with LoRA. Every training runs by a recipe that the person's
agent writes from Hugging Face's own material (the model's card, the library's documentation
and examples), and on the hosted service it runs only in the person's own GPU job (in a copy the person runs
themselves, on that machine); no example ships
([design.md](design.md), section 8). Of language models: if LoRA can fine-tune one, the
engine's language opener, which a recipe may call, opens it: any language model that the standard library opens
from safetensors (by its own class, or by the model's own code), with linear layers LoRA
attaches to. There is no list of families:

- plain transformers;
- mixtures of experts;
- hybrids of full and linear attention, such as the current Qwen line;
- models that are not transformers throughout, with state-space layers or short convolutions
  (Nemotron-H, LFM);
- the language model inside a model that also reads images or sound, where the model's
  configuration names it apart. That language model alone is worked on, every other tensor
  stays byte for byte as it was, a pushed model is the whole model again, and a check-up
  says that it measures text alone;
- a model stored as fp8 (float8 numbers with a scale for each block), which the library
  reads into plain numbers. Each change is stored back in fp8 with its scales and measured as
  stored; every other tensor is posted as it was;
- a model whose experts are packed (mxfp4 as gpt-oss's, compressed-tensors as Kimi K2.5's,
  four bits inside fp8 as DeepSeek-V4's), fine-tuned only on its weights stored plainly or in
  fp8, every packed byte posted as it came. Other ways of storing quantized (modelopt) are
  refused;
- a model that also reads images whose language model the library cannot open alone
  (MiniMax-M3): opened whole and fine-tuned on text, every tensor LoRA does not touch posted
  byte for byte;
- a model that only its own code opens: opened with that code, like any other; the rules of
  use say that it runs on the person's GPU, in their own Hugging Face account.

Every model that opens is fine-tuned. Only some real models were measured; the rest are
supported and each change on them is checked before and after.

## The tools

Seventeen, as plain functions in `packages/tools`: `models`, `search`, `examine`, `case`,
`facts`, `plan`, `operate`, `answer`, `revert`, `job`, `log`, `diff`,
`evaluate`, `train`, `push`, `remove`, `gpu`. By what they are for:

- Where things stand: `models`, `job`, `case`, `log` (the log of a model's commits as one
  sheet to audit; with `tag` and `at` it names a commit).
- Finding, cloning and asking a model of any kind: `search`, `examine` (what it is made of,
  read from its own files; with `input` what it gives by its recipe's `show`;
  with `dataset` a data set's columns; with `branch` and `at` it starts a branch; with
  `pull` it brings in what others merged on the model's repository).
- What it is held to: `facts` (the person's facts, the tests of every change), and `log`
  with `as: "knowledge"` (what it learned from and forgot, and the tests that stand).
- Changing it: `train` (teach, forget, specialize, refuse less or more), `plan` (a merge,
  with `from`), `operate`, `answer`, `revert`.
- Checking it: `evaluate`, `diff`.
- Leaving and cost: `push` (to your own repository, or as a pull request with
  `pull_request` and `to`), `remove`, `gpu`.

The four skills in [`skills/`](../skills) say how to do one job well each: `examine`,
`train`, `operate` and `check-up`. The server serves them, and the server's
instructions hold the rules every tool keeps.
