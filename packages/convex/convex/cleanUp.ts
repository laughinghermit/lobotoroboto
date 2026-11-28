// How long the app is given to clean up outside Convex after a yes that removed a model of
// a person's, or their account: to cancel the GPUs' jobs the yes ended, and to have the
// engine forget what the removed models left in its store. It does both as the person,
// with their sign-in (apps/web/workflows/clean-up.ts). The records keep a deleted
// account's sign-in this long for it, and no longer (removal.ts, `sweep`). The app reads
// the same number, from this file.

/**
 * How long a deleted account's sign-in is kept while the app still has a GPU's job to
 * cancel, or files to have forgotten. After this the sign-in goes all the same: a job that
 * nobody cancelled ends itself after five idle minutes.
 */
export const CANCEL_WITHIN = 10 * 60 * 1000;
