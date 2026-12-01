# The checks

How to run the project's tests, from the quick ones to the long ones by hand.

- `pnpm check` runs everything that needs no browser: Biome, TypeScript, the tests of every
  package (and, for the engine, ruff, pyright and pytest on tiny models) and the build. It
  takes several minutes on a laptop, and the engine's tests are the longest part. Run it
  before a commit that touches code.
- `pnpm e2e` drives the whole app in a real Chrome, with a made-up person. It needs the
  three programs running (`pnpm dev`) and `TEST_SIGN_IN=on` in the local Convex
  deployment (set it with `pnpm exec convex env set TEST_SIGN_IN on` from
  `packages/convex`, with `CONVEX_AGENT_MODE=anonymous` and `CONVEX_TMPDIR=.convex/tmp`
  in the environment, and take it off again afterwards; it works only at `localhost`).
  Seven checks run one after the other: the sign-in of an agent, a first model, the
  person's facts, a yes (to a teaching, merged and kept after the full check-up), a change
  whose check finds something (a shrink of a quarter of the layers), what a model knows,
  and removing a model and deleting an account. Every change is decided by the full
  check-up, so they take about 25 minutes on a laptop (from 7 s for the shortest to about
  16 minutes for the longest), and the first run fetches a second small model, about 1 GB. Since the window only shows, the checks do everything as a person's
  agent does it, through the door, and look at the window. They also hold the window to its
  rules: the presses a change takes in it (none), the words on the screens of a change, the
  buttons on each page, and that nothing opens on top of it. What they share is in
  `e2e/window.ts`; with `PICTURES` set to a folder, they leave a picture of each screen
  there. Registration of an agent is limited to 20 a day per source, so the checks give
  each agent a made-up source.
- Longer checks, each run by hand from `apps/web` with the programs running:
  - `pnpm run e2e:check-up`: a teaching that the full check-up decides (three benchmark
    samples and the safety sample), about 9 minutes.
  - `pnpm run e2e:training`: twenty steps of training on text from the Hub, the full
    check-up that decides whether it is committed, then reverted, about 12 minutes.
  - `pnpm run e2e:kinds`: a model made to refuse less (with the person's answer in their
    app's form that commits it), made to forget a text, and shrunk, each committed and reverted, with the gauge of
    each held, about 20 minutes and a second model of about 1 GB. `KINDS_ONLY=bc` leaves
    out the first. It prints counts and never what a model answered to a harmful request.
  - `pnpm run e2e:branches`: a branch, a tag, a branch begun at an older commit, a merge
    refused for a collision and one committed with two parents and reverted, and the chain
    of hashes computed again from the sheet, about 50 minutes (an estimate: not yet run since it was rebuilt). `PART=a` or `PART=c` runs one
    part. (Its part B, an earlier edit of one fact asked again after a fine-tuning, went
    with that kind of change: such an old commit is held by the records' tests.)
  - `pnpm run e2e:agent`: a real agent (Claude Code without a window, the smallest model,
    with LobotoRoboto's MCP server and nothing else) is given the five messages of one visit, and the
    check holds what it does. With no window no form can be shown, so the person's "I approve"
    is taken as typed, where its app offers forms too (the form comes back unanswered, and
    `answer` takes the typed words instead). It uses the Claude Code of whoever runs it: about 4 minutes
    and under 8 cents at list price.
- `uv run pytest -m real`, in `engine/`, opens real models (each a few hundred megabytes
  to 1 GB, fetched on the first run). It takes minutes and warms a laptop: run it on
  demand, and not while the browser checks use the engine.
