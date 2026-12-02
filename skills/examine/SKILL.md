---
name: examine
description: "Find, open, look at and ask an open model of any kind from the Hugging Face Hub with LobotoRoboto: what it is made of, what it gives to an input, and what a data set holds. Use it when the person wants to find, try, open or ask a model, or starts any work with LobotoRoboto."
allowed-tools: "mcp__lobotoroboto__models mcp__lobotoroboto__search mcp__lobotoroboto__job mcp__lobotoroboto__examine"
---

# Look at a model

The rules are in the server's instructions. This skill says how to do this one job well.

## Steps

1. `models`: what the person has, and what waits for them. Answer what waits first.
2. To find a model: `search` with a name or a few words. Tell the person its size.
3. `examine` with its name, such as HuggingFaceTB/SmolLM2-360M-Instruct. The first time it
   is cloned (fetched and checked): `job` with `wait` until it is ready.
4. `case` with `complaint`: what the person wants of it, in their words.
5. Read what `examine` says it is made of: its files, configuration, the classes it names, its
   parts, its number formats and its size. With the model's card and the documentation of the
   library that opens it, that is what its recipe is written from (the `train` skill).
6. `examine` with `input`, a text (a sentence to go on from, a caption, two sentences on two
   lines), and `recipe`, to see what it gives to it by the recipe's `show`: its words, or a
   picture you are shown beside the answer. A model trained before is asked by its tests'
   recipe without one. Ask two or three ways. A recipe runs in the person's GPU job, or on
   the machine of a copy they run themselves.
   With `dataset`, see a data set's files and columns before you plan a training.
7. If it gets something wrong in the person's eyes, or they want it to know more or to
   refuse less or more, go on with the `train` skill.
8. A branch, with `examine`, the model and `branch`, a name of one word, and `at` (a commit,
   its hash or a tag) to begin earlier than HEAD: when the person wants to try something
   apart, or to keep two specializations of one model. Call it by that name. A point of the
   log is named with `log`, `tag` and `at`.
9. Working as a team on one model's repository on Hugging Face: each person branches and
   commits, sends their commits with `push` and `pull_request`, and the team reviews and
   merges there. Then `examine` with `pull: true` brings in what the others merged, under
   the person's yes. Tell them what comes in (`comes_in`) and what the repository's log
   tells of it (`told`), quoted. Where others' changes came in, run `evaluate` with every
   part once it is staged: it decides. A tensor both changed, and anything else it cannot
   bring in truthfully, is refused in a sentence: say it as it is. One not held here is
   cloned with `examine`, like any other.

## What to tell the person

- Before fetching: the model's size, and that a GPU may start for it.
- After asking: what it gave, quoted, and by which recipe.
- When a GPU starts: the machine and its price an hour.
- When the model cannot be opened: the `why`, as it is. A private one of the person's
  opens with their sign-in; one made before LobotoRoboto read private models is renewed
  by signing out in the window's Settings and signing in again.
