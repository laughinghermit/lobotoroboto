# Connecting your agent

How to add the plugin to Claude Code, sign in, and how the sign-in works.

The plugin is for Claude Code. This repository is a plugin marketplace, and it is public,
so inside Claude Code:

```
/plugin marketplace add <this repository's address>     # an owner/repo, an address, or a path such as ./
/plugin install lobotoroboto@lobotoroboto
```

Or, from a copy of this repository, without installing: `claude --plugin-dir ./plugin`.
Then run `/mcp`, choose lobotoroboto, and sign in. Claude Code opens the window in your
browser, where you sign in with Hugging Face. The first time, and again whenever the rules
of use change in what they ask of you, the window shows them: tick the box and press "Agree
and continue". Until you have, every tool answers with where to agree. Then it asks once
whether to let this agent work for you. Press "Allow". There are no codes: nothing is copied or pasted, the plugin
holds no secret, and the agent renews its sign-in by itself (an agent not used for sixty
days signs in again). The agents you let in are in Settings, each with "Remove", which
shuts it out at once. The plugin goes to the hosted LobotoRoboto unless `LOBOTOROBOTO_URL`
names another address: set it to `http://localhost:3000` for a copy on your own computer
(see [running-locally.md](running-locally.md)). Then say what you want of a model: your
agent begins with the tool `models`.

What you can say to your agent is listed in the guide, at <https://lobotoroboto.com/guide>.

## A session

As a developer has it with their agent (the words are only an illustration):

```
you    > Clone HuggingFaceTB/SmolLM2-360M-Instruct and teach it to write like Wikipedia,
         from Salesforce/wikitext, into its weights.
agent  > Cloned. Salesforce/wikitext is licensed CC BY-SA 3.0 and GFDL. Planned: twenty
         steps of LoRA on its training text, merged into the weights, then the full
         check-up. Waiting for your yes.
you    > I approve.
agent  > Trained: the loss on rows held back fell. The full check-up found nothing,
         your facts among its tests. Committed a1b2c3d · fine-tune.
you    > Tag that "wiki-one", then branch it as try-two from the tag.
agent  > Tagged. Branched: try-two begins at that commit and has a log of its own.
you    > Push it to my account, and send it as a pull request to my team's repository.
```

The agent then hands over the pull request's address, and a teammate reviews and merges it
on Hugging Face. `log` hands over the whole record for audit, and `revert` takes any
commit back.

## How the sign-in works

For whoever builds on it: the door (`/api/mcp`) answers an agent with no token with a 401
that names `/.well-known/oauth-protected-resource/api/mcp` (RFC 9728). The app is its own
authorization server (`/.well-known/oauth-authorization-server`, RFC 8414) with
`/oauth/authorize`, `/oauth/token`, `/oauth/register` and `/oauth/revoke`, and the page
where the person decides is `/connect/<handle>`. An agent names itself by a document of its
own or registers itself. Every client is public and proves itself with PKCE (S256), access
tokens last an hour, refresh tokens are good once, and only fingerprints are kept. The
rules are in `packages/convex/convex/agents.ts`.
