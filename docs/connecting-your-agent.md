# Connecting your agent

How to add LobotoRoboto to your agent, sign in, and how the sign-in works.

LobotoRoboto is one remote MCP server, and adding it is the whole setup: it serves its
tools and its four skills itself. In a terminal, for Claude Code:

```
claude mcp add --transport http lobotoroboto https://lobotoroboto.com/api/mcp
```

A copy you run yourself, on your own computer or server, is the free way: it trains on that
machine, and its address is `http://localhost:3000/api/mcp`:

```
claude mcp add --transport http lobotoroboto http://localhost:3000/api/mcp
```

[running-locally.md](running-locally.md) says how to start it. The window's first steps give
the line for the address you are on. Another agent that takes a remote MCP server takes the same address.

Then run `/mcp`, choose lobotoroboto, and sign in. Claude Code opens the window in your
browser, where you sign in with Hugging Face. The first time, and again whenever the rules
of use change in what they ask of you, the window shows them: tick the box and press "Agree
and continue". Until you have, every tool answers with where to agree. Then it asks once
whether to let this agent work for you. Press "Allow". There are no codes: nothing is copied
or pasted, nothing you add holds a secret, and the agent renews its sign-in by itself (an
agent not used for sixty days signs in again). The agents you let in are in Settings, each
with "Remove", which shuts it out at once. Then say what you want of a model: your agent
begins with the tool `models`.

## What the server serves besides its tools

The server speaks MCP's revision 2026-07-28, and the revisions before it to an app that
still speaks those. The earlier revisions are served statelessly, through 2025-11-25, and
forms and Tasks exist only on 2026-07-28: from an app on an earlier one, what is yours alone
to answer (deleting your account, committing a change that refuses less) cannot be answered.
Where your agent's app takes them, it also serves:

- **Its skills** (MCP's Skills extension): the four folders of [`skills/`](../skills), byte
  for byte. In Claude Code they are `lobotoroboto:examine`, `lobotoroboto:train` and so on.
- **Long work as a task** (MCP's Tasks extension): a teaching, a change of a kind, a push
  and a full check-up, once your yes starts them, and a GPU that is coming up. The call
  answers at once, says how the work goes while it runs, and hands over the result when it
  is done, read from the same records the window reads. Elsewhere your agent asks `job`.
- **Your yes in a form** (MCP's elicitation): where your app shows forms, the question that
  waits for your answer is shown to you there, and what you pick is the answer. Your agent
  cannot fill it. Where no form can be shown, or you close it, and elsewhere, you write your
  answer to your agent, and it passes your words on.

## The skills by hand

For an agent that does not load skills from an MCP server, copy the folders of
[`skills/`](../skills) into its own skills folder. For Claude Code that is
`~/.claude/skills/` for every project, or `.claude/skills/` in one project:

```
cp -r skills/* ~/.claude/skills/
```

They are the same files the server serves. Each names the tools as
`mcp__lobotoroboto__<tool>`, so add the server under the name `lobotoroboto`.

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
