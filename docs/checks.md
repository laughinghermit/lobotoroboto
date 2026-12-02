# The checks

How to run the project's tests, from the quick ones to the long ones by hand.

- `pnpm check` runs everything that needs no browser: Biome, TypeScript, the tests of every
  package (and, for the engine, ruff, pyright and pytest on tiny models) and the build. It
  takes several minutes on a laptop, and the engine's tests are the longest part. Run it
  before a commit that touches code.
- `pnpm e2e` drives the whole app in a real Chrome, with a made-up person. It needs the
  three programs running (`pnpm dev`; the checks train small models on this computer by
  recipes of the tests' own, `engine/tests/earlier/`), and `TEST_SIGN_IN=on` in the local Convex
  deployment (set it with `pnpm exec convex env set TEST_SIGN_IN on` from
  `packages/convex`, with `CONVEX_AGENT_MODE=anonymous` and `CONVEX_TMPDIR=.convex/tmp`
  in the environment, and take it off again afterwards; it works only at `localhost`).
  Nine checks run one after the other (`e2e` in `apps/web/package.json`): the window's
  screens that need no model; a scripted agent going the whole way through the tools (a
  teaching planned with its tests and a cap, the one yes, its tests judged, committed); the
  sign-in of an agent; a first model; the person's facts; removing a model and deleting an
  account; a change whose test the agent judged as failed; git's words on a model (a tag,
  branches, a merge committed with two parents, one refused for a collision, the sheet's hash
  chain made again, the merge reverted); and the other kinds of fine-tuning (refusing less,
  forgetting, a teaching kept beside the weights). Every change is decided by its tests, so
  the longest take about ten minutes each on a laptop, and the first run fetches a small
  model. Since the window only shows, the checks do everything as a person's
  agent does it, through the door, and look at the window. They also hold the window to its
  rules: the presses a change takes in it (none), the words on the screens of a change, the
  buttons on each page, and that nothing opens on top of it. What they share is in
  `e2e/window.ts`; with `PICTURES` set to a folder, they leave a picture of each screen
  there. Registration of an agent is limited to 20 a day per source, so the checks give
  each agent a made-up source.
- Some of them also run alone, from `apps/web` with the programs running: `pnpm run
  e2e:screens`, `e2e:a-finding`, `e2e:branches` and `e2e:kinds`; any other with
  `node e2e/<name>.ts`. `e2e:kinds` prints counts and never what a model answered to a
  harmful request.
- `node e2e/shots.ts`, from `apps/web` with the programs running and `TEST_SIGN_IN` on,
  retakes the landing page's screenshots of the real window (`apps/web/public/landing/`): a
  made-up team ("Model team") lets its agent ("Claude Code") in, which makes one change to the
  checks' small model with plain tests, shares its report and reverts it; the model's history
  and the report a client opens are photographed at twice the window's pixels and kept as
  WebP. It takes about five minutes. Retake them whenever the window changes, and look at
  every picture before committing it: the repository is public.
- `uv run pytest -m real`, in `engine/`, opens real models (each a few hundred megabytes
  to 1 GB, fetched on the first run). It takes minutes and warms a laptop: run it on
  demand, and not while the browser checks use the engine.
