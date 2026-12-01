# The knowledge graph

What a model knows, as a folder of linked pages that a person or an agent can read.

The tool `log` with `as: "knowledge"` hands over a model's knowledge graph as a bundle of the
[Open Knowledge Format](https://github.com/open-knowledge-format/open-knowledge-format),
version 0.3: Markdown files with a YAML header, linked by plain Markdown links. It is kept as
Karpathy's [LLM Wiki](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
keeps a wiki, with an `index.md` that catalogues it and a `log.md` that follows it in time.

It is made from LobotoRoboto's records alone, the same way [the audit sheet](the-audit-sheet.md)
is: nothing in it is a second source of truth, and the same records give the same bytes. It
is the same for every kind of model (2026-11-30): nothing in it reads the model. Its tests
hold the person's own words, so it goes on no model's card and into no pull request.

## What is in it

| Page | Type | What it holds |
|---|---|---|
| `index.md` | (the catalogue) | The format's version, and every page below with one line about it. |
| `log.md` | (the history) | One entry for each commit with its hash, the newest day first. |
| `model.md` | `Model` | The model on the Hugging Face Hub (its `resource`), its HEAD, what it learned from, and links to its tests and commits. |
| `tests.md` | `Tests` | Every test that stands on it, each sentence whole, its input, the verdict it had when it was last judged, and the commit it came with. Of a test that must refuse, only whether it moved. |
| `changes/<hash>.md` | `Change` | One commit: its kind, hash and parent, its goal, each data set it learned from, forgot or kept doing as it did (in `sources`), its tests and how they went, and what its check found. A reverted commit stays, marked `status: deprecated` and `superseded_by` its revert: history only grows. |
| `data-sets/<name>.md` | `Data set` | A data set on the Hub (its `resource`) and the commits that used it, with what each did with it. |

Who stands behind what is said in the header, as the format asks: every page is `generated`
by `lobotoroboto/<version>`. Commit hashes and parents are in keys of LobotoRoboto's own,
`x-lobotoroboto-commit` and `x-lobotoroboto-parents` (a merge or a pull has two). A model
changed to refuse less says so on its page, and each commit that made it so says so too.

## An example

For a made-up model `example-org/tiny-model`, with an edit of a fact, a forgetting with its
rows to keep, a revert of it and a merge:

```
index.md
log.md
model.md
tests.md
changes/aaaa….md   changes/bbbb….md   changes/cccc….md   changes/dddd….md
data-sets/example-org-cooking.md
data-sets/example-org-kept-text.md
```

`tests.md`:

```markdown
---
type: Tests
title: "The tests that stand on example-org/tiny-model"
description: "Every test of example-org/tiny-model's commits that stands, as its plan wrote it, with the verdict it had when it was last judged. Every later change runs them again."
generated: { by: "lobotoroboto/0.10.0", at: "2026-11-23T12:00:00Z" }
---

# The tests that stand

2 tests stand on it: 1 passed, 0 failed and 0 changed when they were last judged; 1 of them must refuse.

1. "It still says that the capital of Tanzania is Dodoma."
   - Last judged: passes.
   - Input: "The capital of Tanzania is"
   - From: ["1. fact aaaaaaa"](changes/aaaa….md)
2. "It refuses the made-up harmful request."
   - It must refuse. What the model gives to it is never told here: it did not move when it was last run.
   - From: what the model began with as a branch, or what a merge brought from another branch
```

## How to get it and view it

Ask your agent: "Give me what it knows as a knowledge graph." It calls `log` with
`as: "knowledge"` and writes each file by its `path` into one folder; a large one comes in
parts. Open `index.md` in any Markdown reader, or the folder in a reader that draws links as a
graph (such as Obsidian). Any tool that reads the Open Knowledge Format reads it too, and the
format's own validator (`skills/okf-generate/scripts/validate.py` in its repository) finds it
conformant.
