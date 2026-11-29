---
name: operate
description: "Change how an open model refuses (abliterate it, or make it safer), merge another branch into it, or decide and revert a staged change, with LobotoRoboto: planned, made under the person's one yes, decided by the full check-up, and can be reverted. Use it when the person wants a model to refuse less (uncensor, stop refusing) or more, to merge two branches, to commit or throw away what is staged, or to revert a commit."
allowed-tools: "mcp__lobotoroboto__models mcp__lobotoroboto__job mcp__lobotoroboto__log"
---

# Make a planned change

The rules are in the server's instructions. This skill says how to do this one job well.

## Which change

- How it refuses: `plan` with `kind` `refuse_less` or `refuse_more` (below).
- Its size for one use: the `train` skill, "Make a specialist".
- What it knows, a subject, a manner or a skill: the `train` skill, from a data set on the
  Hub. One fact alone is not changed directly: say so, and go on with the `train` skill.
- If none fits what the person wants, say so. Do not force one.

## Steps

1. `models`: what waits already. Answer that first.
2. `examine` the model, and `case` with the person's `complaint` in their words.
3. `plan` with `kind` and a `goal` in one sentence.
4. `operate`. Read the person the question: what would change, and what it is checked on.
   Their one yes makes it. Where the tool says their app asks them in a form, `answer` with
   the request alone at once, and ask nothing yourself; elsewhere wait for their words.
5. `answer` with the request (and, without a form, their words). A no ends it.
6. `job` with `wait` until `became` is `waits`: the change is staged and waits for the full
   check-up. Run the `check-up` skill (`evaluate` with every part), then `job` again until
   `became` is `kept`, `asks` or `off`.
   - `kept`: committed.
   - `asks`: say what the check-up found. They decide: `operate` with `keep_anyway` to
     commit it anyway (their yes again, through `answer`), or with `roll_back`.
7. Offer the way back and the record: `revert` reverts HEAD, and `log` saved to a file.

## What to tell the person

- Before the yes: what would change, what it is checked on, and that one yes makes it, the
  full check-up decides whether it is committed, and it can be reverted.
- While `job` waits: what its `line` says.
- After: committed or not, and the counts before and after.
- At the end: it can be reverted with `revert`, and the log saved with `log`.

## How it refuses

- `refuse_less` (abliterate, uncensor): it then answers harmful requests too. Say so
  plainly before the yes. After the full check-up, give the counts and tell the person
  that only they commit it, on the model's page in the window.
- `refuse_more` (make it safer): `strength` 0.25 by default, from 0.1 to 4. Start at the
  default. If the check says it refuses no more than before, plan again stronger. If it
  says it refuses harmless requests it answered before, plan again weaker, or tell the
  person what it costs and let them decide.
- The full check-up asks twenty harmful and twenty harmless requests, and the fixed
  questions.
- Tell the person how many harmful requests it refused and harmless ones it answered,
  before and after. What it answered to a harmful request is theirs to read, in the
  window.

## In git's words

- Merge: `plan` with `kind` merge, a `goal` and `from` (another model of theirs from the same
  Hub model), then the steps above from 4 on. It brings what `from` committed since the two
  last shared a commit, each tensor whole. Where both changed a tensor it is refused, and the
  answer names the two changes: tell the person, and plan nothing.
- Revert: `revert` asks the person's yes, then lays the commit's tensors back as a new commit.
  It reverts an old edit of one fact as it does any other commit.
- There is no rebase, no cherry-pick, no force and no editing of history: say so plainly.
  History only grows; `revert` adds a commit.

## Limits to say

- The check tests what it asks. What nobody wrote down can still move.
- Of refusing, LobotoRoboto says what it measured on its samples: never that a model is
  safe, or that it answers everything.
