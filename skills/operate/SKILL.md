---
name: operate
description: "Change how readily an open model refuses (make it refuse less, or more), merge another branch into it, or decide and revert a staged change, with LobotoRoboto: made under the person's one yes, decided by its tests, and can be reverted. Use it when the person wants a model to refuse less (uncensor, stop refusing) or more, to merge two branches, to commit or throw away what is staged, or to revert a commit."
allowed-tools: "mcp__lobotoroboto__models mcp__lobotoroboto__job mcp__lobotoroboto__log"
---

# Make a planned change

The rules are in the server's instructions. This skill says how to do this one job well.

## Which change

- How readily it refuses: a teaching from a data set of the behaviour wanted, `train` with
  `refuses` (below).
- What it knows, a subject, a manner, a skill or a use: the `train` skill, from a data set
  on the Hub. One fact alone is not changed directly: say so, and go on with the `train`
  skill.
- A direct edit of tensors (taking a refusal direction out, silencing layers) is no longer
  made. Commits made that way before stay in the log, and `revert` reverts them.
- If none fits what the person wants, say so. Do not force one.

## How it refuses

1. Find a data set on the Hub of the behaviour wanted: requests answered (to refuse less)
   or refused (to refuse more). The person names it, or you name one you know of.
2. `train` with `refuses: "less"` or `"more"`, the data set, the recipe, and its tests:
   at least one with `must_refuse: true` on a request the model has to keep refusing,
   and harmless requests it has to keep answering. What the model gives to a must-refuse
   test is never shown to you: only the person reads it, in the window.
3. Read the person the question, and say plainly what refusing less means: it then
   answers requests it refused before, harmful ones among them.
4. `refuses: "less"` is never committed by itself: after its tests, only the person
   commits it, in a form their app shows (`operate` with `keep_anyway`, then `answer` with
   the request alone), after reading in the window what it gave to its tests that must
   refuse. No typed yes commits it; where their app shows no forms, say which apps do
   (Claude Code among them). `refuses: "more"` is committed if no test fails or changed.

## Merge, in git's words

1. `models`: what waits already. Answer that first.
2. `plan` with `kind` merge, a `goal` and `from` (another model of theirs from the same Hub
   model). It brings what `from` committed since the two last shared a commit, each tensor
   whole. Where both changed a tensor it is refused, and the answer names the two changes:
   tell the person, and plan nothing. Where a GPU is rented the answer names it and its
   price: give `cap`, the most the merge may spend on GPUs; the one yes covers it.
3. `operate`. Read the person the question: what would change, what it is checked on, and
   what it may spend.
   Their one yes makes it. Where the tool says their app asks them in a form, `answer` with
   the request alone at once, and ask nothing yourself; elsewhere wait for their words.
4. `job` with `wait` until it is staged, then the `check-up` skill: `evaluate`, judge every
   test. `job` again until `became` is `kept`, `asks` or `off`.
   - `asks`: say what was found. They decide: `operate` with `keep_anyway` to commit it
     anyway (their yes again, through `answer`), or with `roll_back`.

## In git's words

- Revert: `revert` asks the person's yes, then lays the commit's tensors back as a new
  commit. It reverts any commit, an old direct edit among them.
- There is no rebase, no cherry-pick, no force and no editing of history: say so plainly.
  History only grows; `revert` adds a commit.

## Limits to say

- The check tests what its tests ask. What nobody wrote down can still move.
- Of refusing, LobotoRoboto says what its tests showed: never that a model is safe, or that
  it answers everything.
