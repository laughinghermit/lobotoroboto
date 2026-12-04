<p align="center">
  <a href="https://lobotoroboto.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lockup-dark.svg">
      <img src="docs/assets/lockup.svg" width="400" alt="LobotoRoboto">
    </picture>
  </a>
</p>

<h3 align="center">Work on AI models like a repo.</h3>

<p align="center">
  Change control for AI models. A repo for your model's weights: branch, commit, merge,
  revert. Every change tested, approved and on record. If you know Git, you know how this works.
</p>

<p align="center">
  <a href="https://lobotoroboto.com">lobotoroboto.com</a> ·
  <a href="https://lobotoroboto.com/report/sample">A sample report</a> ·
  <a href="https://lobotoroboto.com/guide">Guide</a> ·
  <a href="docs/README.md">Docs</a>
</p>

<p align="center">
  <img src="apps/web/public/landing/hero.webp" width="860" alt="A model's page as a repository: Qwen3-0.6B, a text language model, with its counts, the tabs Commits, Branches and Audit, and its log of four commits (two teachings, a merge from a branch and its revert) with the teaching tagged v1 opened: what was asked, what was done, a test's question before and after, its tests passing and who approved it.">
</p>

1. **Say it.** Tell your agent what to teach the model and what must stay. Your agent writes
   the recipe and its tests.
2. **Approve it.** It trains, then runs its tests before and after. Nothing is committed
   without your yes.
3. **It's committed.** Hashed, logged and revertible, byte for byte.

## What it is

LobotoRoboto is a remote MCP server that your own agent (Claude Code first) works through, and
that you can also run yourself. Your agent fine-tunes an open model with LoRA from a data set
on the Hugging Face Hub, in git's words: clone, branch, commit, merge, revert, log, diff, tag,
push, pull. A team is an organization on Hugging Face: each person branches and fine-tunes,
sends a pull request with the log, and the team reviews and merges there. Every change is
tested in plain words before and after, committed only under your yes, sealed with a hash
chained to the commit before, and can be reverted exactly. On the hosted service each hash is
also countersigned by a key only the hosted service can use, which anyone can check from the
commit's report against the hosted issuer's public keys (**issuer to be filled in once it is
made**; [how to check it](docs/the-audit-sheet.md#a-countersigned-report)). It fine-tunes any AI that LoRA can
fine-tune, as Hugging Face names the categories: text (language models, translation,
embeddings and classifiers of text); vision (models that read pictures, and those that make
pictures and video); audio (speech to text, text to speech, and sound); multimodal (models
that read pictures or sound and answer in text); tabular (forecasting a series); robots (a
robot's policy); and others (anything else LoRA can fine-tune).

## Use it

**Hosted, at [lobotoroboto.com](https://lobotoroboto.com).** You need a Hugging Face account
and a way to pay Hugging Face for GPU time, by the minute, in your own account. Sign in there
and agree to the rules of use, then add the server to Claude Code and run `/mcp`:

```
claude mcp add --transport http lobotoroboto https://lobotoroboto.com/api/mcp
```

The hosted service is free for now; Individual ($29 a month) and Team ($39 a seat a month)
plans are coming soon, each with 14 days free. You pay Hugging Face for the GPU you use.

**Your own copy, free.** The same server on your own computer or server, training there. You
need pnpm, uv and a Hugging Face OAuth app of your own: see
[running locally](docs/running-locally.md).

## Where things are

| Folder | What it holds |
|---|---|
| `apps/web` | The window (Next.js), the MCP server at `/api/mcp`, and the long jobs |
| `packages/convex` | Every record and every rule |
| `packages/tools` | The server's tools |
| `engine` | The Python engine: runs a recipe, trains with LoRA, checks and reverts |
| `skills` | The four skills the server serves |
| `docs` | The design, and one page a subject ([index](docs/README.md)) |

A working prototype: [what was measured](docs/measured.md) says what is proven. See
[CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [AGENTS.md](AGENTS.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
