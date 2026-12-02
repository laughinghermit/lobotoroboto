# Running it on a laptop

How to run LobotoRoboto's three programs (Convex, the engine and the window) on your own computer.

You need pnpm and uv (for the engine's Python). Node 26 comes with `pnpm install` by itself
(the project's `devEngines.runtime`): no Node of your own is touched, and every script, in
TypeScript, runs on it as it is. The Vercel project's Node setting is to say 26.x. A laptop's
processor is enough: the engine opens small models on it, and the first use of a model
fetches it from Hugging Face. To run the browser checks you also need Google Chrome.

A copy on a laptop does not train. A recipe runs only in the person's own GPU job, so the
engine here refuses one and says where it runs; the copy reads, examines, re-checks and
reverts, and commits made before by the examples that shipped then still re-check here. A
training needs a copy in the cloud ([your-own-copy-in-the-cloud.md](your-own-copy-in-the-cloud.md)).

1. Install what the folders need:

   ```
   pnpm install
   ```

2. Make this computer's keys and settings, once. It makes Convex's local deployment, which
   needs no account, and writes each part the few values it needs into files that git
   ignores. It prints names and never values, and is safe to run again:

   ```
   pnpm run setup:local
   ```

3. Make a Hugging Face OAuth app of your own, at
   `https://huggingface.co/settings/applications/new`, for signing in:

   - Untick "Public app (no client secret)", which the form ticks by itself. A public app
     has no secret, and signing in here needs one.
   - Homepage URL: `http://localhost:3000`
   - Redirect URL: `http://localhost:3000/api/auth/callback/huggingface`
   - Scopes: `openid` and `profile`, and no other. (To try posting a model from a laptop,
     also tick `contribute-repos`, and set `HF_CAN_POST=on` in the local Convex
     deployment. Until then the window offers no posting there.)

   Hugging Face shows the secret once, in a box with "Copy". Before closing the box, run
   this in your own terminal (not through an agent). It asks for the app's two values and
   keeps them in a file that git ignores:

   ```
   pnpm run ask:hf
   pnpm run setup:local     # again: it hands the two values to the local deployment
   ```

4. Start Convex, the engine and the window together:

   ```
   pnpm dev
   ```

   Then open `http://localhost:3000` (not `127.0.0.1`: the sign-in names the site by the
   address it was set up with, and answers nothing at another).

Then connect your agent: [connecting-your-agent.md](connecting-your-agent.md).

## If a page keeps reloading

If a page ever keeps reloading by itself while you work on the code, stop `pnpm dev` and
start it again: Next.js's development mode does that now and then, and its own message for
it is "HMR hash mismatch". If starting again does not end it, stop `pnpm dev`, delete the
folder `apps/web/.next/dev` (what the development mode remembers between starts), and
start once more.

## The scripts

`scripts/` holds `setup-local` (step 2), `ask-hf-app` (step 3's `pnpm run ask:hf`) and
`cloud-values` (see [your-own-copy-in-the-cloud.md](your-own-copy-in-the-cloud.md)).
