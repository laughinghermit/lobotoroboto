# Contributing

Thank you for looking. Before any work, read [`docs/design.md`](docs/design.md), the design
and the source of truth, and [`AGENTS.md`](AGENTS.md), the rules for whoever works here, a
person or an AI agent.

## Setting up

You need [pnpm](https://pnpm.io) and [uv](https://docs.astral.sh/uv/). Node comes with
`pnpm install` by itself, at the version the root `package.json` pins.

```
pnpm install
pnpm run setup:local
```

[docs/running-locally.md](docs/running-locally.md) says how to run the whole app.

## Checks

```
pnpm check
```

runs Biome, TypeScript, the tests and the build, and for the engine ruff, pyright and pytest
on tiny models. It must pass before a change that touches code. The tests are sized for a
laptop with no GPU. [docs/checks.md](docs/checks.md) says what else can be run by hand.

## The rules that matter most

- A change to the design is a change to `docs/design.md` first, and needs the owner's word.
  Open an issue to discuss one before writing code.
- pnpm for TypeScript, uv for Python; no npm, yarn or pip.
- Every version is pinned exactly.
- Nothing committed holds a key, a token or personal details.

## License

By contributing you agree that your contribution is licensed under Apache-2.0
([LICENSE](LICENSE)).
