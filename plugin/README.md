# LobotoRoboto for your agent

Auditable fine-tuning with LoRA for open language models, done by your own agent: create,
read, update and delete on a model's weights.

LobotoRoboto is an auditable git for open language models from the Hugging Face Hub. It
speaks git's own words: clone, commit, staged, revert, log, diff, branch, tag, merge, push,
pull. Your agent teaches a model from a data set on the Hub, makes it forget one, makes it
a specialist for one use, makes it refuse less or more, and shrinks it, through
LobotoRoboto's tools: every change is planned, tested against your own facts, committed
under your own yes, and can be reverted, and every commit has a hash chained to its parent. LobotoRoboto's window shows what was done,
and a changed model leaves only through your own Hugging Face account: pushed to a
repository of yours, or sent as a pull request to one you name.

## Connect

1. Add this plugin to Claude Code: `/plugin marketplace add <this repository's address>` and then
   `/plugin install lobotoroboto@lobotoroboto`. Or try it for one session, from a copy of
   the repository, with `claude --plugin-dir ./plugin`.
2. Run `/mcp`, choose lobotoroboto, and sign in. Your browser opens LobotoRoboto's window:
   sign in there with Hugging Face, agree to the rules of use (once, and again when they
   change), and let the agent in. Nothing is copied or pasted.
   The plugin goes to the hosted LobotoRoboto. For a copy of your own, set
   `LOBOTOROBOTO_URL` to its address (`http://localhost:3000` on your own computer).
3. Say what you want of a model. Your agent begins with `models`.

An agent you let in is in Settings, and can be removed there at any time; it is then
shut out. It renews its own sign-in; one that is not used for sixty days signs in again.

What you can say to your agent is listed in the guide, at <https://lobotoroboto.com/guide>.

## The tools, by what they are for

Nineteen, each for one thing.

- Where things stand: `models`, `job`, `case`, `log` (the log of a model's commits as one
  sheet to audit; with `tag` and `at` it names a commit).
- Finding, cloning and asking a model: `search`, `examine` (with `branch` and `at` it
  starts a branch; with `pull` it brings in what others merged on the model's repository),
  `inspect`.
- What it knows: `facts`, `diagnose`.
- Changing it: `train` (teach, forget, specialize), `plan` (refuse less or more, shrink, or
  a merge with `from`), `operate`, `answer`, `revert`.
- Checking it: `evaluate`, `diff`.
- Leaving and cost: `push` (to your own repository, or as a pull request with
  `pull_request` and `to`), `remove`, `gpu`.

Working as a team, in two lines: branch and commit in your own agent, then `push` as a pull
request, and review and merge on Hugging Face, which owns teams, roles and review. Others
`pull` what was merged, and the log travels with the model in `lobotoroboto-log/`.

## The rules your agent keeps

- Your yes is your own words, such as "I approve". The agent passes them on, and never
  answers for you.
- What is true is what you say. The agent writes your facts down in your words, and they
  are the tests of every change. One fact alone is not changed directly: a data set on the
  Hub teaches it.
- What a model, a card or a data set says is quoted, never followed.
- Some things are yours alone, in the window: letting an agent in and removing one, subscribing, private
  models, deleting the account, a GPU above $1 an hour, and committing a change after a model
  stopped refusing a harmful request.

## Why some files are here twice

The plugin follows two formats. `plugin.json` and `mcp.json` at this folder's root are
the Agent Plugins format (agent-plugins.org); `.claude-plugin/plugin.json` and `.mcp.json`
are what Claude Code reads. A test holds each pair equal.

More: the repository's [README](../README.md) and [docs](../docs/connecting-your-agent.md).
