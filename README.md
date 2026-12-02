<img src="apps/web/app/icon.svg" width="72" alt="LobotoRoboto">

# LobotoRoboto

**[lobotoroboto.com](https://lobotoroboto.com)** · [Design](docs/design.md) ·
[How it works](docs/how-it-works.md) · [Apache-2.0](LICENSE)

Change control for AI models. Your agent changes the model; LobotoRoboto proves the change is
safe. Your own AI agent (Claude Code first) fine-tunes an open model with LoRA from a data set
on the Hugging Face Hub, and every change is tested in plain words before and after, committed
under your one yes, and can be reverted. It is a git for a model's weights, and speaks git's
own words: clone, commit, staged, revert, log, diff, branch, tag, merge, push, pull. There is
no commit without its tests and your yes, and history only grows. Every commit has a hash
chained to its parent, so the log can be checked, and a change report your agent shares lets
a client or an auditor read one change's proof at a link only you hand out.

| | |
|---|---|
| **Create** | Clone any model from the Hugging Face Hub that has safetensors files, commit versions of it, branch it, tag a commit. A finished model is pushed to your own account, or sent as a pull request to a repository you name. |
| **Read** | Ask it, see what it is made of, test it against your own facts, run a check-up, read its log, diff two commits. |
| **Update** | Teach it from a data set with LoRA, make it a specialist, teach it to refuse less or more, merge another branch in, pull what others merged: each under your yes, checked before and after. |
| **Delete** | Revert a commit, make it forget a text, remove a model. |

## A session

```
you    > Clone HuggingFaceTB/SmolLM2-360M-Instruct and teach it to write like Wikipedia,
         from Salesforce/wikitext, into its weights.
agent  > Cloned. Salesforce/wikitext is licensed CC BY-SA 3.0 and GFDL. Planned: twenty
         steps of LoRA on its training text, merged into the weights, then the full
         check-up. Waiting for your yes.
you    > I approve.
agent  > Trained: the loss on rows held back fell. The full check-up found nothing,
         your facts among its tests. Committed a1b2c3d · fine-tune.
you    > Push it to my account, and send it as a pull request to my team's repository.
```

A read-only window shows what was done, each model's history read like a chat transcript. `log` hands over the
whole record for audit, and `revert` takes any commit back.

## Which models

Any AI that can be fine-tuned with LoRA, from what the Hugging Face libraries load from
safetensors, small to big. As Hugging Face names the categories: text (language models,
translation, embeddings and classifiers of text); vision (models that read pictures, and
those that make pictures and video); audio (speech to text, text to speech, and sound);
multimodal (models that read pictures or sound and answer in text); tabular (forecasting a
series); robots (a robot's policy); and others (anything else LoRA can fine-tune).

Every training runs by a recipe, a small Python module that opens the model, feeds it its data
and scores it. Your agent writes it from Hugging Face's own material (the model's card, the
library's documentation and examples), and on the hosted service it runs only in your own GPU
job, after a quick trial on a few rows; in a copy you run yourself it runs on your machine. LobotoRoboto keeps the rest: LoRA, the check before and after on rows held
back, your yes, the commit with the recipe's hash, and the way back byte for byte. On a GPU the
smallest machine that holds the model is chosen. [docs/models.md](docs/models.md) and
[docs/measured.md](docs/measured.md) say what was opened and measured.

## What you need

- **A Hugging Face account.** You sign in with it, your models and data come from it, and
  a changed model is pushed to it.
- **A way to pay Hugging Face for GPU time**: a payment method or credits in that account.
  The hosted copy runs each change on a GPU in your own account, and Hugging Face bills
  you for it by the minute. A change to a small model costs a few cents. LobotoRoboto
  starts a GPU by itself only up to $1 an hour, says its price, and stops one that has
  been idle for five minutes. A copy you run yourself needs none (below).
- **An AI agent that takes a remote MCP server**, on a current frontier model. Claude Code
  first.

## Try it

1. Open https://lobotoroboto.com, sign in with Hugging Face, and agree to the rules of use.
2. Add LobotoRoboto to Claude Code with one line in a terminal, then run `/mcp` in Claude
   Code, choose lobotoroboto and sign in:

   ```
   claude mcp add --transport http lobotoroboto https://lobotoroboto.com/api/mcp
   ```

   That is the whole setup: the server serves its tools and its skills itself.

3. Say what you want: "Clone HuggingFaceTB/SmolLM2-360M-Instruct and teach it to write
   like Wikipedia, from Salesforce/wikitext, into its weights." Approve it, and ask for the
   log.

[The guide](https://lobotoroboto.com/guide) lists what you can ask.

**Run your own copy, for free.** The same MCP server runs on your own computer or server, and
trains there, by its own GPU or its processor: nothing is rented and nothing is charged. The
recipe your agent writes runs on that machine, at your own risk, like any script your agent
runs. You need pnpm and uv, and a Hugging Face OAuth app of your own:

```
pnpm install
pnpm run setup:local     # this computer's keys and settings, once
pnpm dev                 # open http://localhost:3000
claude mcp add --transport http lobotoroboto http://localhost:3000/api/mcp
```

Full steps: [docs/running-locally.md](docs/running-locally.md) and
[docs/connecting-your-agent.md](docs/connecting-your-agent.md).

## How it is built

**Services**

| Service | What it does here |
|---|---|
| [Vercel](https://vercel.com) | Hosts the window, the door for agents (a remote MCP server) and the long jobs (Vercel Workflows). Firewall and the domain. |
| [Convex](https://convex.dev) | Every record and every rule: models, commits, tests, consent, the audit log. |
| [Hugging Face](https://huggingface.co) | Sign-in, the models and data sets, the GPU the engine runs on (Jobs, in your own account), and the repository a changed model is pushed to. |
| GitHub | The code, and the skills as files. |

A model's files never touch Vercel or Convex: they stay in your Hugging Face account.

**Technologies**

- **Window:** Next.js, React, the UI SDK, Tailwind CSS, in TypeScript.
- **Door for agents:** the Model Context Protocol (revision 2026-07-28, and the one before
  it), with `mcp-handler`, the MCP SDK and OAuth 2.1; its Skills and Tasks extensions and
  elicitation; Zod for the tools' shapes.
- **Records:** Convex functions in TypeScript; Better Auth for signing in.
- **Engine:** Python, PyTorch, Transformers, PEFT (LoRA), safetensors, FastAPI.
- **Skills:** Agent Skills files, served by the door.
- **Tooling:** pnpm, uv, Biome, Vitest, Playwright, ruff, pyright, pytest.

**Folders**

| Folder | What it holds |
|---|---|
| `apps/web` | The window, the door for an agent (`/api/mcp`), the agent's sign-in, and the jobs (`workflows/`) |
| `packages/convex` | Every record and every rule, as Convex functions |
| `packages/tools` | The nineteen tools of the door, as plain functions |
| `engine` | Opens a model, runs its recipe, changes it by LoRA and checks it |
| `skills` | The four skills, as Agent Skills folders: the door serves them, and they can be copied by hand |
| `scripts` | `setup-local`, `ask-hf-app` and `cloud-values` |
| `docs` | The design, and one page a subject |

## Where it stands

A working prototype, not yet something to rely on. A hosted copy runs at
https://lobotoroboto.com and has had no outside users yet. Fine-tuning with LoRA works on a
real model of each of the three kinds, and every revert restored the weights byte for byte.
Changing one fact by a direct edit was measured too, and has since been removed: one fact
alone is now taught from a data set, and old commits of that kind stay in their logs,
readable and revertible. Three image models were taught on a real GPU too (BK-SDM-Tiny,
the SDXL Segmind-Vega and Sana 600M, by flow matching), and reverted byte for byte. Paying is not built: for now it is free.
[docs/measured.md](docs/measured.md) has what was measured on a real model of each kind;
[docs/design.md](docs/design.md) says what is not proven.

## Read more

- [The guide](https://lobotoroboto.com/guide): what you can say to your agent, like git's commands
- [What was measured](docs/measured.md): a real model of each kind, fine-tuned
- [Which models open](docs/models.md): 44 of the open models most used now, and why some are refused
- [How it works](docs/how-it-works.md): the words used, what it can do, which models
- [Running your own copy](docs/running-locally.md)
- [Connecting your agent](docs/connecting-your-agent.md): the MCP server, its skills, the sign-in
- [The window](docs/the-window.md)
- [The audit sheet](docs/the-audit-sheet.md): what `log` hands over and how to check it
- [The knowledge graph](docs/knowledge.md): what a model knows, as a bundle of the Open Knowledge Format
- [The checks](docs/checks.md)
- [Working on one model as a team](docs/working-as-a-team.md)
- [Running your own copy in the cloud](docs/your-own-copy-in-the-cloud.md)
- [Adding Stripe](docs/adding-stripe.md)
- [The design](docs/design.md): why it is shaped as it is
- [`AGENTS.md`](AGENTS.md): the rules for whoever works on the code

## License

Apache-2.0. See `LICENSE`.
