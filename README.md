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
  Change control for AI models. Your team branches, commits, reviews, merges and reverts a
  model's weights like code. Every change is tested before and after, waits for your yes and
  can be undone. Every commit is hashed into a log anyone can check.
</p>

<p align="center">
  <a href="https://lobotoroboto.com">lobotoroboto.com</a> ·
  <a href="https://lobotoroboto.com/report/sample">A sample report</a> ·
  <a href="https://lobotoroboto.com/guide">Guide</a> ·
  <a href="docs/README.md">Docs</a>
</p>

<table>
  <tr>
    <td><img src="apps/web/public/landing/yes.webp" width="420" alt="A model's history: You, “I approve”, then the commit it made, with 3 tests pass, approved by you, and can be reverted."><br>Nothing changes without your yes.</td>
    <td><img src="apps/web/public/landing/tested.webp" width="420" alt="Two tests of a change report, each marked passes: “It still says Paris is the capital of France.” and “It still names Berlin as the capital of Germany.”"><br>Tested before and after, in plain words.</td>
  </tr>
  <tr>
    <td><img src="apps/web/public/landing/undo.webp" width="420" alt="A model's history: You, “Yes, revert it”, then the revert as a commit of its own, which restored all 32 layers, approved by you."><br>Undo any change, byte for byte.</td>
    <td><img src="apps/web/public/landing/client.webp" width="420" alt="The head of a change report: the model's name, and “A change report, read-only. It shows LobotoRoboto's records as they stand now.”"><br>Hand your client the proof: <a href="https://lobotoroboto.com/report/sample">open a sample report</a>.</td>
  </tr>
</table>

## What it is

LobotoRoboto is a remote MCP server that your own agent (Claude Code first) works through, and
that you can also run yourself. Your agent fine-tunes an open model with LoRA from a data set
on the Hugging Face Hub, in git's words: clone, branch, commit, merge, revert, log, diff, tag,
push, pull. A team is an organization on Hugging Face: each person branches and fine-tunes,
sends a pull request with the log, and the team reviews and merges there. Every change is
tested in plain words before and after, committed only under your yes, sealed with a hash
chained to the commit before, and can be reverted exactly. It fine-tunes any AI that LoRA can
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
