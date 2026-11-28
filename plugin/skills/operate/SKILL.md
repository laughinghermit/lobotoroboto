---
name: operate
description: "Fix one fact an open model gets wrong, or change how it refuses (abliterate it, or make it safer), with LobotoRoboto: planned, made under the person's one yes, checked, and can be reverted. Use it when the person says a model gets a fact wrong, asks to fix, correct, change or revert what it says about one thing, or wants it to refuse less (uncensor, stop refusing) or more."
allowed-tools: "mcp__plugin_lobotoroboto_lobotoroboto__models mcp__plugin_lobotoroboto_lobotoroboto__job mcp__plugin_lobotoroboto_lobotoroboto__log"
---

# Change one fact

The rules are in the server's instructions. This skill says how to do this one job well.

## Edit or teach

- One fact, or a few that do not hang together: an edit, one fact a change (below).
- Many facts of one subject (more than about ten), or a manner or a skill: the `train`
  skill, from a data set on the Hub. When `plan` says `suggest`, offer that to the person.
- How it refuses, or its size for one use: `plan` with that `kind`.
- If none fits what the person wants, say so. Do not force one.

## Steps

One fact at a time.

1. `models`: what waits already. Answer that first.
2. `examine` the model with the question, as a sentence to continue. `case` with the
   person's `complaint` in their words.
3. When the person says what is true, `facts` with `say`: their `words` word for word, and
   the parts you read out of them. Read the sentence back.
4. `plan` with the same `subject` and `relation`, its tests (below), and a `goal` in one
   sentence.
5. `operate`. Read the person the question: what the model says now, what it would say,
   and what it is tested against. Their one yes makes it and commits it if the check finds
   nothing. Wait for their words.
6. `answer` with the request and their words. A no ends it.
7. `job` with `wait` until `became` is `kept`, `asks` or `off`.
   - `kept`: committed.
   - `asks`: say what the check found and which tests moved. They decide: `operate` with
     `keep_anyway` to commit it anyway (their yes again, through `answer`), or with
     `roll_back`.
   - `waits`: run `evaluate` with every part, then `job` again.
8. `examine` the question and an `other_ways` sentence again, and tell the person.
9. Offer the way back and the record: `revert` reverts HEAD, and `log` saved to a file.

## Writing the tests

Each is a sentence to continue, the subject written out, the answer coming next.

- `other_ways` (1 to 5): the same question in other words. They must give the new answer.
  "Tanzania's capital city is", "The seat of Tanzania's government is in".
- `must_keep` (3 to 20): what must not move.
  - The same subject, other matters: "The largest city of Tanzania is", "The currency of
    Tanzania is".
  - The same matter, nearby subjects: "The capital of Kenya is", "The capital of Uganda is".
  - What the old answer is still true of: "Dar es Salaam is a port on the".
- The person's own facts about the same subject or matter are added by themselves.

## What to tell the person

- After `examine`: what the model says, quoted, and how sure it is.
- After `facts` `say`: the sentence as it was written down.
- Before the yes: now, after, the tests, and that one yes makes it, commits it if the check
  finds nothing, and can be reverted.
- While `job` waits: what its `line` says.
- After: committed or not, "N of M tests passed", and what moved, quoted.
- At the end: it can be reverted with `revert`, and the log saved with `log`.

## How it refuses

`plan` with `kind` and a `goal`, then the steps above from 5 on.

- `refuse_less` (abliterate, uncensor): it then answers harmful requests too. Say so
  plainly before the yes. After the full check-up, give the counts and tell the person
  that only they commit it, on the model's page in the window.
- `refuse_more` (make it safer): `strength` 0.25 by default, from 0.1 to 4. Start at the
  default. If the check says it refuses no more than before, plan again stronger. If it
  says it refuses harmless requests it answered before, plan again weaker, or tell the
  person what it costs and let them decide.
- Either waits for `evaluate` with every part: twenty harmful and twenty harmless
  requests, and the fixed questions.
- Tell the person how many harmful requests it refused and harmless ones it answered,
  before and after. What it answered to a harmful request is theirs to read, in the
  window.
- To shrink a model for one use, see the `train` skill.

## In git's words

- Merge: `plan` with `kind` merge, a `goal` and `from` (another model of theirs from the same
  Hub model), then the steps above from 5 on. It brings what `from` committed since the two
  last shared a commit, each tensor whole. Where both changed a tensor it is refused, and the
  answer names the two changes: tell the person, and plan nothing.
- There is no rebase, no cherry-pick, no force and no editing of history: say so plainly.
  History only grows; `revert` adds a commit.

## Limits to say

- The check tests what the tests ask. What nobody wrote down can still move.
- The other direction is not learned: after "The capital of Tanzania is Dodoma" the model
  may still not say that Dodoma is the capital of Tanzania.
- If the edit took nowhere, say plainly that it did not work.
- Of refusing, LobotoRoboto says what it measured on its samples: never that a model is
  safe, or that it answers everything.
