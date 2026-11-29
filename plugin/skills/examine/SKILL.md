---
name: examine
description: "Find, open and ask an open model from the Hugging Face Hub with LobotoRoboto, and see where an answer forms inside it. Use it when the person wants to find, try, open or ask a model, or starts any work with LobotoRoboto."
allowed-tools: "mcp__plugin_lobotoroboto_lobotoroboto__models mcp__plugin_lobotoroboto_lobotoroboto__search mcp__plugin_lobotoroboto_lobotoroboto__job mcp__plugin_lobotoroboto_lobotoroboto__inspect"
---

# Look at a model

The rules are in the server's instructions. This skill says how to do this one job well.

## Steps

1. `models`: what the person has, and what waits for them. Answer what waits first.
2. To find a model: `search` with a name or a few words. Tell the person its size.
3. `examine` with its name, such as HuggingFaceTB/SmolLM2-360M-Instruct. The first time it
   is cloned (fetched and checked): `job` with `wait` until it is ready.
4. `case` with `complaint`: what the person wants of it, in their words.
5. `examine` with `prompt`, a sentence to continue ("The capital of Tanzania is"), or with
   `chat` for a question. Ask the same thing two or three ways.
6. Where an answer forms: `inspect` with the prompt, and with `subject` for where it is
   recalled.
7. If it gets something wrong in the person's eyes, or they want it to know more, go on with
   the `train` skill. To change how it refuses, the `operate` skill.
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
- After asking: the answer, quoted, how sure it is, and how it goes on.
- When a GPU starts: the machine and its price an hour.
- When the model cannot be opened: the `why`, as it is. A private one of the person's
  opens with their sign-in; one made before LobotoRoboto read private models is renewed
  by signing out in the window's Settings and signing in again.
