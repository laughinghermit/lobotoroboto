// A commit's hash, as in git (docs/design.md, "Git for weights",
// 2026-11-27): what makes a model's log auditable. Each commit's hash is the sha256 of
// one fixed text of its parents' hashes, its kind, the tensors it changed with their sha256
// after, the digests of what its yes said, of its tests and of what its check found, and its
// time. So a commit names its parents, and nothing in the log can change without every hash
// after it changing.
//
// It is made where the commit is written, in the same step, and never changed: `sealFor` is
// called inside each insert of a commit (requests.ts, copies.ts). `hashedOf` makes the same
// text again from the records, for the exported log, so that anyone can check it.

import type { Doc, Id } from "./_generated/dataModel";
import type { QueryCtx } from "./_generated/server";
import { type CommitParent, digestOf, hashedText, hexDigestOf } from "./canonical";

/** What a commit is, as its hash is made of it. */
type Body = {
  kind: Doc<"commits">["kind"];
  changes: { name: string; after: string | null }[];
  request?: Id<"requests"> | undefined;
  tested?: string | undefined;
  checked: string;
};

/** A parent as the hash names it: by its hash, or, where it has none, by its name. */
async function parentOf(
  ctx: QueryCtx,
  model: { repo: string; revision: string },
  parent: Id<"commits"> | null,
): Promise<CommitParent> {
  if (parent === null) return { hub: model.repo, revision: model.revision };
  const found = await ctx.db.get(parent);
  return found?.hash ? { hash: found.hash } : { unhashed: parent };
}

async function textOf(
  ctx: QueryCtx,
  parents: CommitParent[],
  body: Body,
  time: number,
): Promise<string> {
  const request = body.request ? await ctx.db.get(body.request) : null;
  return hashedText({
    parents,
    kind: body.kind,
    tensors: body.changes.map((change) => ({ name: change.name, after: change.after })),
    yes: request?.digest ?? null,
    tests: body.tested ? await digestOf(body.tested) : null,
    checked: body.checked === "" ? null : await digestOf(body.checked),
    time,
  });
}

/**
 * The hash of a commit about to be written, and what it was made of that the commit does not
 * hold itself. Spread into the insert of the commit, so that both are written with it.
 * `parents` are the commits it follows, in order: the model's HEAD (or nothing, for a
 * model's first commit), and for a merge the other branch's HEAD; for a branch's beginning,
 * the commit of the other model it began at.
 */
export async function sealFor(
  ctx: QueryCtx,
  model: { repo: string; revision: string },
  parents: (Id<"commits"> | null)[],
  body: Body,
  // A parent that is no commit: the revision on the Hub a pull brings, or a revert of one
  // lays back.
  hub: CommitParent[] = [],
): Promise<{ hash: string; sealed: { parents: CommitParent[]; time: number } }> {
  const named = [
    ...(await Promise.all(parents.map((parent) => parentOf(ctx, model, parent)))),
    ...hub,
  ];
  const time = Date.now();
  const hash = await hexDigestOf(await textOf(ctx, named, body, time));
  return { hash, sealed: { parents: named, time } };
}

/**
 * The text a commit's hash was made of, made again from the records as they stand. Its
 * sha256 is the commit's hash while nothing it was made of has changed. None for a commit
 * written before commits had a hash.
 */
export async function hashedOf(ctx: QueryCtx, commit: Doc<"commits">): Promise<string | null> {
  if (!commit.hash || !commit.sealed) return null;
  return await textOf(ctx, commit.sealed.parents, commit, commit.sealed.time);
}

/** Whether a text could be the beginning of a commit's hash: four to sixty-four hex letters. */
export function hashLike(text: string): boolean {
  return /^[0-9a-f]{4,64}$/.test(text);
}
