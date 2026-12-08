<p align="center">
  <a href="https://lobotoroboto.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lockup-dark.svg">
      <img src="docs/assets/lockup.svg" width="400" alt="LobotoRoboto">
    </picture>
  </a>
</p>

<h3 align="center">A repository for your AI model.</h3>

<p align="center">
  Change control for AI models: every change to a model's weights tested, approved and on
  record, and revertible.
</p>

<p align="center">
  <a href="https://lobotoroboto.com">lobotoroboto.com</a> ·
  <a href="https://lobotoroboto.com/report/sample">A sample report</a> ·
  <a href="https://lobotoroboto.com/guide">Guide</a> ·
  <a href="docs/README.md">Docs</a>
</p>

## What it is

LobotoRoboto changes an AI model by fine-tuning it with LoRA, and keeps a history of every
change the way a code repository does. A change starts from what a person says, in plain
words, their model should do. It is trained by a recipe from a data set on the Hugging Face
Hub, tested in plain words before and after, and committed only under the person's yes. Each
commit has a hash chained to the one before it, and can be reverted byte for byte. The history
only grows, and leaves as one sheet that anyone can check
([the audit sheet](docs/the-audit-sheet.md)).

It is one MCP server, which serves its own tools and skills, and is built on Hugging Face:
signing in, models, data, organizations and pull requests are Hugging Face's. It is for any AI
that LoRA can fine-tune, from what the Hugging Face libraries load from safetensors: text,
vision, audio, multimodal, tabular, robots, and others
([how it works](docs/how-it-works.md)).

## Use it

**Your own copy, free.** The same server on your own computer or server, with your own agent
doing the work and training on that machine. You need pnpm, uv and a Hugging Face OAuth app of
your own: see [running locally](docs/running-locally.md), then
[connecting your agent](docs/connecting-your-agent.md).

**Hosted, at [lobotoroboto.com](https://lobotoroboto.com).** Being built. There you will pay one
fixed price for a finished change, by the model's size, with the work done on LobotoRoboto's
own GPU; you never rent a GPU, and the full price comes back if the change fails the tests
agreed in its plan. Each commit's hash is also countersigned there by a key only the hosted
service can use, once that key is made ([how to check it](docs/the-audit-sheet.md#a-countersigned-report)). What is built and
what is not: [the spec](docs/spec.md#what-is-built-and-what-is-not).

## Where things are

| Folder | What it holds |
|---|---|
| `apps/web` | The window (Next.js), the MCP server at `/api/mcp`, and the long jobs |
| `packages/convex` | Every record and every rule |
| `packages/tools` | The server's tools |
| `engine` | The Python engine: runs a recipe, trains with LoRA, checks and reverts ([README](engine/README.md)) |
| `skills` | The four skills the server serves |
| `scripts` | Setting up a copy on your own computer, and printing what a cloud copy's records need |
| `docs` | The design, and one page a subject ([index](docs/README.md)) |
| `.github/workflows` | The checks run on every push and pull request, and pictures taken by hand |

A working prototype: [what was measured](docs/measured.md) says what is proven.
[CONTRIBUTING.md](CONTRIBUTING.md) says how to help, [SECURITY.md](SECURITY.md) how to report a
weakness, and [AGENTS.md](AGENTS.md) holds the rules for anyone, person or agent, who works in
the repository.

## License

Apache-2.0. See [LICENSE](LICENSE).
