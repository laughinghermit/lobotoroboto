<p align="center">
  <a href="https://lobotoroboto.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lockup-dark.svg">
      <img src="docs/assets/lockup.svg" width="400" alt="LobotoRoboto">
    </picture>
  </a>
</p>

<h3 align="center">Change control for AI models.</h3>

<p align="center">
  Your agent changes the model. LobotoRoboto proves the change is safe.
</p>

<p align="center">
  <a href="https://lobotoroboto.com">lobotoroboto.com</a> ·
  <a href="https://lobotoroboto.com/guide">Guide</a> ·
  <a href="docs/README.md">Docs</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

<p align="center">
  <img src="apps/web/public/landing/history.webp" width="860" alt="A model's history in LobotoRoboto: cloned from Hugging Face, the person's yes, a commit fine-tuned on a data set with 3 tests passing, a change report shared, and the commit reverted under a second yes.">
</p>

## What it is

Your own AI agent (Claude Code first) fine-tunes an open model with LoRA, from a data set on
the Hugging Face Hub. LobotoRoboto is the MCP server it works through: every change is tested
in plain words before and after, committed only under your yes, and can be reverted exactly.
It is a git for a model's weights, in git's own words: clone, commit, revert, log, diff,
branch, tag, merge, push.

- **Tests in plain words.** Each is one sentence of what must hold, run before and after the
  change.
- **Nothing changes without your yes.** Your agent shows the plan and its tests, then waits.
- **A log no one can quietly edit.** Each commit is sealed with a sha256 of the change, its
  tests, your yes and the commit before. Anyone can check the chain.
- **A way back.** A revert puts the model back exactly as it was. History only grows.

**What you hand over:** the log as one file, every commit with its tests and your yes; a
read-only report of one change, at a link only you hand out; and the model itself, pushed to
a private repository of yours on Hugging Face, its card listing each change and its tests.

<p align="center">
  <img src="apps/web/public/landing/report.webp" width="860" alt="A change report as a client reads it: the model, the commit with 3 tests passing, approved by the owner and revertible, what changed, and each test in plain words with its verdict.">
</p>

**Who it is for:** a team that answers to someone else for its model: a client who asks what
changed, a manager who signs it off, a reviewer who must see the tests. A team is an
organization on Hugging Face: each person branches, sends a pull request with the log, and
the team reviews and merges there.

**Any AI, in your own account:** any AI that can be fine-tuned with LoRA, from what the
Hugging Face libraries load from safetensors. As Hugging Face names the categories: text
(language models, translation, embeddings and classifiers of text); vision (models that read
pictures, and those that make pictures and video); audio (speech to text, text to speech, and
sound); multimodal (models that read pictures or sound and answer in text); tabular
(forecasting a series); robots (a robot's policy); and others (anything else LoRA can
fine-tune). Your agent writes the training recipe from Hugging Face's own material;
LobotoRoboto keeps the rest: the check before and after, your yes, the commit and the way
back. It keeps the records, never a model's files.

## A session

```
you    > Clone HuggingFaceTB/SmolLM2-360M-Instruct and teach it to write like an
         encyclopedia, from Salesforce/wikitext.
agent  > Cloned. Planned: 20 steps of LoRA, 12 tests, on a GPU up to $0.50.
         Waiting for your yes.
you    > I approve.
agent  > Trained. All 12 tests pass. Committed a1b2c3d · fine-tune.
you    > Share a report of this change with my client, then push it to my account.
```

## Use it

**The hosted service.** You need a Hugging Face account, a way to pay Hugging Face for GPU
time (each change runs on a GPU in your own account, billed by the minute), and an agent that
takes a remote MCP server.

1. Open [lobotoroboto.com](https://lobotoroboto.com), sign in with Hugging Face, and agree to
   the rules of use.
2. Add the server to Claude Code, then run `/mcp`, choose lobotoroboto and sign in:

   ```
   claude mcp add --transport http lobotoroboto https://lobotoroboto.com/api/mcp
   ```

3. Say what you want of a model. [The guide](https://lobotoroboto.com/guide) lists what you
   can ask.

**Your own copy, free.** The same server runs on your own computer or server and trains
there, by its own GPU or its processor: nothing is rented and nothing is charged. You need
pnpm, uv and a Hugging Face OAuth app of your own:

```
pnpm install
pnpm run setup:local     # this computer's keys and settings, once
pnpm run ask:hf          # your OAuth app's two values, then setup:local again
pnpm dev                 # open http://localhost:3000
claude mcp add --transport http lobotoroboto http://localhost:3000/api/mcp
```

Full steps: [running locally](docs/running-locally.md) and
[connecting your agent](docs/connecting-your-agent.md).

## Where things are

| Folder | What it holds |
|---|---|
| `apps/web` | The window (Next.js), the MCP server at `/api/mcp`, the agent's sign-in, and the long jobs |
| `packages/convex` | Every record and every rule, as Convex functions |
| `packages/tools` | The server's tools, as plain functions |
| `engine` | The Python engine: opens a model, runs its recipe, trains with LoRA, checks and reverts |
| `skills` | The four skills, as Agent Skills folders: the server serves them |
| `scripts` | Setting up a copy of your own |
| `docs` | The design, and one page a subject ([index](docs/README.md)) |

It is built on Vercel (the window, the server and the jobs), Convex (the records) and Hugging
Face (sign-in, models, data, GPUs and the repository a model is pushed to). A model's files
never touch Vercel or Convex.

## Where it stands

A working prototype, not yet something to rely on. The hosted copy runs at
[lobotoroboto.com](https://lobotoroboto.com) and is free for now.
[What was measured](docs/measured.md) and [the design](docs/design.md) say what is proven and
what is not.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). The rules for whoever
works on the code are in [AGENTS.md](AGENTS.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
