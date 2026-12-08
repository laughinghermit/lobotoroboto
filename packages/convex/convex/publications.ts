// Posting a model to a repository of the person's own on Hugging Face: the one way a
// changed model leaves LobotoRoboto (docs/spec.md, "Git for weights").
//
// A posting begins under the person's yes, in the one place that yes is used
// (requests.ts, `usePublish`). From then on the job that posts says how it goes, and how
// it ended: here. Nothing here can begin a posting, or say where one goes: the repository
// was in what the person said yes to. It is created private, always, and nothing in
// LobotoRoboto has a way to say otherwise.

import { v } from "convex/values";
import type { Doc, Id } from "./_generated/dataModel";
import type { MutationCtx } from "./_generated/server";
import { forTheDoctor, personQuery, serverMutation, serverQuery } from "./callers";
import { theirModel } from "./models";
import { cleaned, plainLine } from "./words";
import { latestPosting } from "./yes";

/** The posting a job is at, while it is at it. Nothing, for any other job or once it ended. */
async function postingOf(
  ctx: MutationCtx,
  person: string,
  run: string,
): Promise<Doc<"publications"> | null> {
  const [found] = await ctx.db
    .query("publications")
    .withIndex("by_run", (q) => q.eq("run", run))
    .take(1);
  if (!found || found.person !== person || found.state !== "posting") return null;
  return found;
}

/** Says how the posting goes, in a sentence: only its own job, and only while it posts. */
export const tell = serverMutation({
  args: { person: v.string(), run: v.string(), line: v.string() },
  handler: async (ctx, args) => {
    const posting = await postingOf(ctx, args.person, args.run);
    if (!posting) return false;
    await ctx.db.patch(posting._id, { line: cleaned(args.line, 200), at: Date.now() });
    return true;
  },
});

/**
 * Writes down that the model was posted. The address is made here, from the repository the
 * person said yes to: the job hands only the name of the commit Hugging Face made.
 */
export const posted = serverMutation({
  args: { person: v.string(), run: v.string(), revision: v.string() },
  handler: async (ctx, args) => {
    const posting = await postingOf(ctx, args.person, args.run);
    // A pull request is written down as opened, with its number: never as a posting.
    if (!posting || posting.pullRequest) return false;
    if (!/^[0-9a-f]{40}$/.test(args.revision)) return false;
    await ctx.db.patch(posting._id, {
      state: "posted",
      line: "Posted, private, to your own Hugging Face account.",
      url: `https://huggingface.co/${posting.repo}`,
      revision: args.revision,
      at: Date.now(),
    });
    return true;
  },
});

/** How an opened pull request stands, in a sentence: its number, and where it goes on. */
export function openedLine(number: number, draft: boolean): string {
  return draft
    ? `Opened a pull request, #${number}, as a draft: mark it ready on Hugging Face before it can be merged.`
    : `Opened a pull request, #${number}. Review and merge happen on Hugging Face.`;
}

/**
 * Writes down that a pull request was opened. Its address is made here, from the repository
 * the person said yes to and the number Hugging Face gave it: the job hands only the number,
 * the head of the pull request's own branch, and whether it is still a draft. That head is
 * no revision of main (the Hub squashes what it merges), and is never written down as one.
 */
export const opened = serverMutation({
  args: {
    person: v.string(),
    run: v.string(),
    pullRequestHead: v.string(),
    number: v.number(),
    draft: v.boolean(),
  },
  handler: async (ctx, args) => {
    const posting = await postingOf(ctx, args.person, args.run);
    if (!posting?.pullRequest) return false;
    if (!/^[0-9a-f]{40}$/.test(args.pullRequestHead)) return false;
    if (!Number.isSafeInteger(args.number) || args.number < 1) return false;
    await ctx.db.patch(posting._id, {
      state: "posted",
      line: openedLine(args.number, args.draft),
      url: `https://huggingface.co/${posting.repo}/discussions/${args.number}`,
      pullRequestHead: args.pullRequestHead,
      number: args.number,
      draft: args.draft,
      at: Date.now(),
    });
    return true;
  },
});

/** Writes down that the posting failed, and why, in a sentence. */
export const failed = serverMutation({
  args: { person: v.string(), run: v.string(), why: v.string() },
  handler: async (ctx, args) => {
    const posting = await postingOf(ctx, args.person, args.run);
    if (!posting) return false;
    await ctx.db.patch(posting._id, {
      state: "failed",
      line: plainLine(cleaned(args.why, 300) || "It could not be posted.", 300, "Why"),
      at: Date.now(),
    });
    return true;
  },
});

/** A posting as it is shown, to the person and to their agent. */
function shownOf(posting: Doc<"publications">, standsAt: Id<"commits"> | null) {
  return {
    state: posting.state,
    line: posting.line,
    repo: posting.repo,
    url: posting.url ?? null,
    // The commit a posting made on Hugging Face. None for a pull request: what it holds is
    // the head of its own branch, which never lands on main.
    revision: posting.pullRequest ? null : (posting.revision ?? null),
    commit: posting.commit,
    // For a pull request: its number on Hugging Face, once it is opened (0 before), and
    // whether it is still a draft there, which nobody can merge.
    pullRequest: posting.pullRequest ? (posting.number ?? 0) : null,
    draft: posting.pullRequest ? posting.draft === true : null,
    // Whether what was posted is the model as its history stands now.
    current: posting.commit === standsAt,
    at: posting.at,
  };
}

/** How a model's newest posting stands, for the window. Nothing, if it was never posted. */
export const latest = personQuery({
  args: { model: v.id("models") },
  handler: async (ctx, args) => {
    const model = await theirModel(ctx, ctx.person.id, args.model);
    const posting = await latestPosting(ctx, model._id, Date.now());
    return posting ? shownOf(posting, model.head ?? null) : null;
  },
});

/** How a model's newest posting stands, for the doctor's tools. */
export const latestFor = forTheDoctor(
  serverQuery({
    args: { person: v.string(), model: v.id("models") },
    handler: async (ctx, args) => {
      const model = await theirModel(ctx, args.person, args.model);
      const posting = await latestPosting(ctx, model._id, Date.now());
      return posting ? shownOf(posting, model.head ?? null) : null;
    },
  }),
  "model",
);
