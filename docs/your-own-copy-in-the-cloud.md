# Running your own copy in the cloud

How the hosted copy is set up and deployed: Vercel, Convex and Hugging Face's GPUs.

There the engine does not run beside the app. Each person has their own: a job on a GPU in
their own Hugging Face account, one for their work on one model. The app starts it with the
person's own sign-in when work needs it, and it ends itself when idle (`docs/spec.md`,
"The GPU"; `apps/web/lib/server/gpu.ts`). The records decide whether one may start and
which machine it is. The parts, and where each lives: the window, the door and the jobs on
one Vercel project; every record and rule in Convex, which is made through Vercel
(`vercel integration add convex`, in a folder tied to the Vercel project); signing in,
models, data and GPUs at Hugging Face.

- **The engine runs as a job.** Two settings say so, and they have to agree: for the app
  `NEXT_PUBLIC_ENGINE_ON=huggingface`, and for the records, in Convex,
  `ENGINE_ON=huggingface`.
- **The switch of charging, set by name.** Where the engine runs as a job, the records need
  `PLAN_LIMIT` set to `on` (the hosted service, once paying is set up:
  [adding-stripe.md](adding-stripe.md)) or `off` (any other copy). Absent or anything else,
  every rule that asks it refuses, with "Set PLAN_LIMIT to on (the hosted service) or off
  (your own copy).", so that the hosted service never runs without its rules by a setting
  left out.
- **Node 26 on the Vercel project.** The project's Node setting says 26.x, as the repository
  does (`engines`, and `devEngines.runtime` for the package manager).
- **The site's address.** The app answers the sign-in and the door only at the address
  in `NEXT_PUBLIC_SITE_URL`, and a request to any other host (a deployment's own address,
  a branch's) gets a bare 404. Set it to the address people use.
- **The repository's address.** `/llms.txt` links the documents and the skills on GitHub
  where `NEXT_PUBLIC_REPOSITORY` names the repository (`owner/name`). It is public and no
  secret. Without it, those links are left out. The window's first steps need no setting:
  they give the line that adds the MCP server at the address the person is on.
- **Hugging Face's app.** With the engine as a job, a sign-in asks Hugging Face, in one
  consent, for four more things besides `openid` and `profile`, and the Hugging Face app has
  to allow each of them (ticked among the scopes on the app's own page in Hugging Face's
  settings): `contribute-repos`, to
  keep a model's working copies in a place of the app's own making in the person's account,
  and to post a changed model to a private repository there; `gated-repos`, to read gated
  models the person was granted; `read-repos`, to read the person's own private models
  (Hugging Face also asks it for a pull request on a private repository); and
  `write-discussions`, to open a pull request with a changed model on a repository the
  person names. It asks for no `jobs` (since 2026-12-07): the person runs no job, and a
  GPU job starts in their own account only for a sign-in from before that still holds it.
  Asking for a scope the app does not allow stops everyone from signing in,
  so the app is set first. Nothing else is ticked: least access is part of what
  LobotoRoboto promises. A person who signed in before a scope was added holds it once they
  sign out and sign in again, and what needs it says so.
- **The countersignature (the hosted service's own, optional).** With `KMS_ISSUER` set on the
  Vercel project's production environment to the id of an issuer at Vercel's KMS, granted to
  that project's production deployment, each commit's hash is countersigned after the door
  answers (docs/spec.md, "Countersigned report"). Left unset, which is the rule for any copy
  that is not LobotoRoboto's own, nothing is signed and each report says its chain vouches only
  for itself.
- **The judge apart (the hosted service's own).** Where `PLAN_LIMIT=on`, each test's verdict
  comes from Jev (TypeSafe's model, pinned at `typesafe-ai/jev-1.14.0`) through Vercel AI
  Gateway's decisions endpoint (docs/spec.md, section 6), with zero data retention asked on
  every call: that needs a paid Gateway account or credits, or each call is refused with a 403
  and every verdict counts as changed. On Vercel the app reaches the Gateway with the token
  Vercel signs for each function, so nothing has to be set; `AI_GATEWAY_API_KEY`, a sensitive
  setting of the project's production, is taken in its place where it is set. It is the
  Gateway's own key, never printed by `pnpm run cloud:values`, and set by the owner in Vercel
  alone. A copy of your own with `PLAN_LIMIT=off` calls no judge: your agent judges.
- **The records' settings.** On Vercel the app holds no key for the records. It shows
  them the token Vercel signs for each function, and the records expect it by five
  settings of theirs: `SERVER_ISSUER` (`https://oidc.vercel.com/<team>`),
  `SERVER_AUDIENCE` (`https://vercel.com/<team>`), `SERVER_ALGORITHM` (`RS256`),
  `SERVER_JWKS` (the issuer's address with `/.well-known/jwks`) and `SERVER_SUBJECT`
  (`owner:<team>:project:<project>:environment:production`). `pnpm run cloud:values`
  prints them for the Vercel project this folder is tied to, with `ENGINE_ON=huggingface`
  and `PLAN_LIMIT=on-or-off`, as seven lines to paste into the records' settings in Convex's
  dashboard. It reads no secret. `on-or-off` is neither word, so it refuses like a switch left
  out until it is replaced: with `on` for the hosted service or `off` for your own copy. Never
  paste the lines over a deployment where it is on. The records take them in when they are next deployed, so they are set first.
  `GET /api/alive` then says whether the records take the app for their own side.
- **The key for forms.** Where the person's app shows forms, the door sends each form with
  a state that comes back with the answer, and signs it so that a state it did not make, an
  old one or one for another request is refused. The key is the one secret the app holds on
  Vercel: `FORM_STATE_KEY`, 32 random bytes in base64url, a sensitive setting of the
  project's production. `pnpm run cloud:values` ends with the line that makes it and hands
  it to Vercel in one pipe, so that it is never shown. Without it the door asks in no form:
  it takes every app for one that shows none, so the person types their answer in their
  agent, and what is theirs alone to answer waits until the key is set.
- **Two rate limits** per source, in Vercel's firewall and set by the owner of the project:
  `/oauth/authorize` and `/api/mcp`. Neither asks who calls before it asks the records.
- **Clean-up.** What a removed model or a deleted account owes Hugging Face (cancelling
  GPU jobs, forgetting files) is a Vercel workflow that tries again until the person's
  sign-in is no longer kept; where Hugging Face does not answer in time, a bucket named
  `lobotoroboto` may stay in the person's account, and the window says where to delete it.
  Old sign-in rows of agents are pruned once a day by a Convex cron.
- **A push to `main` is the deploy.** The Vercel project is connected to the GitHub
  repository (the owner's word, 2026-12-02), with `apps/web` as its root directory, and
  Vercel builds what is committed on `main`, to production, once development is finished and
  checked and the owner says so. No other branch and no pull request deploys:
  `apps/web/vercel.json` turns off every branch but `main` (`git.deploymentEnabled`).
  GitHub's runners run the checks on every push and pull request (`docs/checks.md`).
- **The fallback: a deploy by hand, to production only, from a clean copy** of what is
  committed, never from the working folder, which holds one computer's keys and records:

  ```
  git worktree add --detach ../clean HEAD
  mkdir ../clean/.vercel && cp .vercel/project.json ../clean/.vercel/
  (cd ../clean && vercel deploy --prod --yes)
  git worktree remove --force ../clean
  ```

  After any deploy, by a push or by hand, read the list of the deployment's files
  (`AGENTS.md` says how, and why). There are no previews: a preview's address is no site address, and its door and
  sign-in answer 404.
- **Connecting an agent to the cloud's address.** Add the MCP server at your copy's own
  address ([connecting-your-agent.md](connecting-your-agent.md)):
  `claude mcp add --transport http lobotoroboto <the address>/api/mcp`, then `/mcp` and
  sign in. While a Vercel project of your own is locked to its team, the door is behind
  Vercel's own lock too. An agent passes it with the project's pass for automation (Vercel:
  the project's settings, Deployment Protection), sent as a header that Claude Code takes
  from the environment as it reads a project's `.mcp.json`, so that the pass itself is
  written in no file:

  ```
  claude mcp add --transport http --scope project lobotoroboto <the address>/api/mcp \
    --header 'x-vercel-protection-bypass: ${LOBOTOROBOTO_PASS}'
  ```

  It is a secret of the project, and it opens every deployment of it: add it only for your
  own copy's address, set `LOBOTOROBOTO_PASS` in the terminal that starts the agent, and
  hand it to nobody. Remove the server and add it again without the header once the
  project is open.
- **What a job starts from.** The official PyTorch image at the engine's exact version,
  pinned by its digest (`IMAGE` in `apps/web/lib/server/gpu.ts`): PyTorch, its CUDA,
  Python 3.12 and uv. The job keeps the image's PyTorch, installs the other packages at the
  lockfile's versions and hashes without resolving anything
  (`engine/job-requirements.txt`), then the engine, and proves the fit before the engine
  starts (`engine/src/lobotoroboto_engine/fit.py`). No package of the engine is built:
  the app hands a job the engine's code, packed. The script
  `apps/web/scripts/pack-engine.ts` packs it, and runs by itself before the app is
  started, checked or built.

`AGENTS.md` holds the rules for anyone, person or agent, who changes this repository.
