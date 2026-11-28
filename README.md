<img src="apps/web/app/icon.svg" width="72" alt="LobotoRoboto">

# LobotoRoboto

**[lobotoroboto.com](https://lobotoroboto.com)** · [Design](docs/design.md) ·
[How it works](docs/how-it-works.md) · [Apache-2.0](LICENSE)

An auditable git for a language model's weights, used from your own AI agent (Claude Code
first). It speaks git's own words: clone, commit, staged, revert, log, diff, branch, tag,
merge, push, pull. There is no commit without a check and your yes, and history only grows.
Every commit has a hash chained to its parent, so the log can be checked.

| | |
|---|---|
| **Create** | Clone any language model from the Hugging Face Hub that has safetensors files, commit versions of it, branch it, tag a commit. A finished model is pushed to your own account, or sent as a pull request to a repository you name. |
| **Read** | Ask it, look inside it, see what it knows and gets wrong, run a check-up, read its log, diff two commits. |
| **Update** | Put a fact right, teach it from a data set, make it refuse less or more, shrink it for one use, merge another branch in, pull what others merged: each under your yes, checked before and after. |
| **Delete** | Revert a commit, make it forget a text, remove a model. |

## A session

```
you    > Clone HuggingFaceTB/SmolLM2-360M-Instruct and ask it the capital of Tanzania.
agent  > Cloned. It says "Dar es Salaam" (73%).
you    > It is Dodoma. Fix that.
agent  > Planned: edit layer 10 directly, with tests: three other ways to ask, and
         nearby questions that must stay as they are. Staged, waiting for your yes.
you    > I approve.
agent  > Committed a1b2c3d · fact. The check after found nothing: it says "Dodoma" (99%).
you    > Push it to my account, and send it as a pull request to my team's repository.
```

A read-only window shows what was done, like a terminal's session. `log` hands over the
whole record for audit, and `revert` takes any commit back.

## Which models

Any language model the standard library opens from safetensors with no code of the model's
own: plain transformers, mixtures of experts, hybrids of full and linear attention, and the
language model inside a model that also reads images or sound (that part alone is worked on;
every other tensor stays byte for byte). It finds the layers from the model itself, not from
a list of families. It refuses, in a sentence that says why, models with no attention at
all, DeepSeek V4, Gemma 4, and anything whose layers it cannot find. Only some real models
were measured. Details: [docs/how-it-works.md](docs/how-it-works.md).

## What you need

- **A Hugging Face account.** You sign in with it, your models and data come from it, and
  a changed model is pushed to it.
- **A way to pay Hugging Face for GPU time**: a payment method or credits in that account.
  The hosted copy runs each change on a GPU in your own account, and Hugging Face bills
  you for it by the minute. A change to a small model costs a few cents. LobotoRoboto
  starts a GPU by itself only up to $1 an hour, says its price, and stops one that has
  been idle for five minutes.
- **An AI agent that takes plugins.** Claude Code first.

## Try it

The hosted copy is at https://lobotoroboto.com. To run your own on a laptop (where the
engine runs on the laptop and no GPU is rented), you need pnpm and uv. Node 26 comes with `pnpm install`.

```
pnpm install
pnpm run setup:local     # this computer's keys and settings, once
pnpm dev                 # Convex, the engine and the window; open http://localhost:3000
```

Signing in needs a Hugging Face OAuth app of your own (step 3 of
[docs/running-locally.md](docs/running-locally.md)). Then, in Claude Code, add the plugin
from this public repository and sign in:

```
/plugin marketplace add <this repository's address>
/plugin install lobotoroboto@lobotoroboto
```

Run `/mcp`, choose lobotoroboto, sign in, agree to the rules of use in the window (once,
and again when they change), and say what you want of a model. The plugin goes
to the hosted LobotoRoboto unless `LOBOTOROBOTO_URL` names another address (set it to
`http://localhost:3000` for your own computer). Full steps:
[docs/connecting-your-agent.md](docs/connecting-your-agent.md).

## How it is built

**Services**

| Service | What it does here |
|---|---|
| [Vercel](https://vercel.com) | Hosts the window, the door for agents (a remote MCP server) and the long jobs (Vercel Workflows). Firewall and the domain. |
| [Convex](https://convex.dev) | Every record and every rule: models, commits, tests, consent, the audit log. |
| [Hugging Face](https://huggingface.co) | Sign-in, the models and data sets, the GPU the engine runs on (Jobs, in your own account), and the repository a changed model is pushed to. |
| GitHub | The code, and the plugin's marketplace. |

A model's files never touch Vercel or Convex: they stay in your Hugging Face account.

**Technologies**

- **Window:** Next.js, React, the UI SDK, Tailwind CSS, in TypeScript.
- **Door for agents:** the Model Context Protocol, with `mcp-handler` and OAuth 2.1; Zod
  for the tools' shapes.
- **Records:** Convex functions in TypeScript; Better Auth for signing in.
- **Engine:** Python, PyTorch, Transformers, PEFT (LoRA), safetensors, FastAPI.
- **Plugin:** Agent Skills and a plugin manifest, for Claude Code.
- **Tooling:** pnpm, uv, Biome, Vitest, Playwright, ruff, pyright, pytest.

**Folders**

| Folder | What it holds |
|---|---|
| `apps/web` | The window, the door for an agent (`/api/mcp`), the agent's sign-in, and the jobs (`workflows/`) |
| `packages/convex` | Every record and every rule, as Convex functions |
| `packages/tools` | The nineteen tools of the door, as plain functions |
| `engine` | Opens a model, looks inside, changes it and checks it |
| `plugin` | The five skills and the address of the door; it makes your agent the doctor |
| `.claude-plugin` | The marketplace file: this repository is a plugin marketplace |
| `scripts` | `setup-local`, `ask-hf-app` and `cloud-values` |
| `docs` | The design, and one page a subject |

## Where it stands

A working prototype, not yet something to rely on. A hosted copy runs at
https://lobotoroboto.com and has had no outside users yet. Three kinds of model are opened
(plain transformers, mixtures of experts, hybrids of full and linear attention), and only
some real models of each were measured. Paying is not built: for now it is free.
[docs/measured.md](docs/measured.md) has what was measured on a real model of each kind, for
a direct edit and for fine-tuning with LoRA; [docs/design.md](docs/design.md) says what is
not proven.

## Read more

- [The guide](https://lobotoroboto.com/guide): what you can say to your agent, like git's commands
- [What was measured](docs/measured.md): a real model of each kind, edited and fine-tuned
- [Which models open](docs/models.md): 44 of the open models most used now, and why some are refused
- [How it works](docs/how-it-works.md): the words used, what it can do, which models
- [Running it on a laptop](docs/running-locally.md)
- [Connecting your agent](docs/connecting-your-agent.md): the plugin, the sign-in
- [The window](docs/the-window.md)
- [The audit sheet](docs/the-audit-sheet.md): what `log` hands over and how to check it
- [The checks](docs/checks.md)
- [Working on one model as a team](docs/working-as-a-team.md)
- [Running your own copy in the cloud](docs/your-own-copy-in-the-cloud.md)
- [Adding Stripe](docs/adding-stripe.md)
- [The design](docs/design.md): why it is shaped as it is
- [`AGENTS.md`](AGENTS.md): the rules for whoever works on the code

## License

Apache-2.0. See `LICENSE`.
