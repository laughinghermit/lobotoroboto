# Running your own copy

How to run LobotoRoboto's three programs (Convex, the engine and the window) on your own
computer or server: the free way to use it. It is the same MCP server as the hosted one, and
nothing is charged.

You need pnpm and uv (for the engine's Python). Node 26 comes with `pnpm install` by itself
(the project's `devEngines.runtime`): no Node of your own is touched, and every script, in
TypeScript, runs on it as it is. The Vercel project's Node setting is to say 26.x. A laptop's
processor is enough for small models, and an NVIDIA GPU of the machine's own is used where
there is one; the first use of a model fetches it from Hugging Face. To run the browser checks you also need Google Chrome.

Your own copy trains on this machine, free: by its own GPU or its processor, and no GPU is
rented, so no price or cap is named. The recipe your agent writes runs here, at your own risk,
like any script your agent runs. Everything else is as on the hosted service: a quick trial on
a few rows, your yes, the check before and after, the commit with its hash, and the way back.
Gated and private models, and models that only their own code opens, are opened only where
the engine runs as a job in your own Hugging Face account
([your-own-copy-in-the-cloud.md](your-own-copy-in-the-cloud.md)).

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

5. Add your copy's MCP address to your agent. For Claude Code, in a terminal:

   ```
   claude mcp add --transport http lobotoroboto http://localhost:3000/api/mcp
   ```

   Then run `/mcp`, choose lobotoroboto, and sign in. More:
   [connecting-your-agent.md](connecting-your-agent.md).

A copy is set up at `http://localhost:3000`. On a server, reach it from your own computer
through a tunnel, `ssh -L 3000:localhost:3000 <your server>`, and the same address works.

## If a page keeps reloading

If a page ever keeps reloading by itself while you work on the code, stop `pnpm dev` and
start it again: Next.js's development mode does that now and then, and its own message for
it is "HMR hash mismatch". If starting again does not end it, stop `pnpm dev`, delete the
folder `apps/web/.next/dev` (what the development mode remembers between starts), and
start once more.

## The scripts

`scripts/` holds `setup-local` (step 2), `ask-hf-app` (step 3's `pnpm run ask:hf`) and
`cloud-values` (see [your-own-copy-in-the-cloud.md](your-own-copy-in-the-cloud.md)).
