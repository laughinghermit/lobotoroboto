# The knowledge graph

What a model knows, as a folder of linked pages that a person or an agent can read.

The tool `log` with `as: "knowledge"` hands over a model's knowledge graph as a bundle of the
[Open Knowledge Format](https://github.com/open-knowledge-format/open-knowledge-format),
version 0.3: Markdown files with a YAML header, linked by plain Markdown links. It is kept as
Karpathy's [LLM Wiki](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
keeps a wiki, with an `index.md` that catalogues it and a `log.md` that follows it in time.

It is made from LobotoRoboto's records alone, the same way [the audit sheet](the-audit-sheet.md)
is: nothing in it is a second source of truth, and the same records give the same bytes. It
holds the person's facts, so it goes on no model's card and into no pull request.

## What is in it

| Page | Type | What it holds |
|---|---|---|
| `index.md` | (the catalogue) | The format's version, and every page below with one line about it. |
| `log.md` | (the history) | One entry for each commit with its hash, the newest day first. |
| `model.md` | `Model` | The model on the Hugging Face Hub (its `resource`), its HEAD, links to its subjects and commits. |
| `subjects/<name>.md` | `Subject` | The person's facts about one thing, each as its whole sentence with its questions, how it was confirmed, and what the model answers to it now and how sure; the commits that changed or tested those questions. |
| `changes/<hash>.md` | `Change` | One commit: its kind, hash and parent, its goal, the data set it used (in `sources`), its tests and how they went, what its check found, and the subjects it moved. A reverted commit stays, marked `status: deprecated` and `superseded_by` its revert: history only grows. |
| `data-sets/<name>.md` | `Data set` | A data set on the Hub (its `resource`) and the commits that used it. |

Facts that use the same words for what they are about (whatever their case) are one subject.
Who stands behind what is said in the header, as the format asks: every page is `generated`
by `lobotoroboto/<version>`, and a subject whose facts the person confirmed is `verified` by
`human:<their Hugging Face name>` at the moment they confirmed it. Where the model was read
after that, the format counts the page as unverified: the person confirmed their facts, not
what the model answers now. Commit hashes and parents are in keys of LobotoRoboto's own,
`x-lobotoroboto-commit` and `x-lobotoroboto-parents` (a merge or a pull has two). A model
changed to refuse less says so on its page, and each commit that made it so says so too.

## An example

For a made-up model `example-org/tiny-model`, with an edit of a fact, a fine-tuning, a revert
of it and a merge:

```
index.md
log.md
model.md
subjects/marie-curie.md
subjects/tanzania.md
changes/aaaa….md   changes/bbbb….md   changes/cccc….md   changes/dddd….md
data-sets/example-org-cooking.md
```

`subjects/tanzania.md`:

```markdown
---
type: Subject
title: "Tanzania"
description: "What the person said of Tanzania, and what the model answers to it now."
generated: { by: "lobotoroboto/0.10.0", at: "2026-11-24T12:00:00Z" }
verified: [{ by: "human:ada", at: "2026-11-19T12:00:00Z" }]
---

# What the person said

1. "The capital of Tanzania is Dodoma."
   - Asked as: "The capital of Tanzania is"
   - Said by the person on 2026-11-19T12:00:00Z, in their words "The capital of Tanzania is Dodoma".
   - The model answers "Dodoma", sure 0.91: as the fact says. Other ways of asking agree 2 of 2.

# Commits that moved or tested it

* ["1. fact aaaaaaa"](../changes/aaaa….md) - Fact, under update. A fact was changed by a direct edit. Committed on 2026-11-20.
* ["2. fine-tune bbbbbbb"](../changes/bbbb….md) - Fine-tune, under update. The model was fine-tuned with LoRA from a data set. Committed on 2026-11-21.
```

## How to get it and view it

Ask your agent: "Give me what it knows as a knowledge graph." It calls `log` with
`as: "knowledge"` and writes each file by its `path` into one folder; a large one comes in
parts. Open `index.md` in any Markdown reader, or the folder in a reader that draws links as a
graph (such as Obsidian). Any tool that reads the Open Knowledge Format reads it too, and the
format's own validator (`skills/okf-generate/scripts/validate.py` in its repository) finds it
conformant.
