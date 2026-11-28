import { signInIsSetUp } from "./auth";
import { anyPersonQuery, personQueryBeforeAgreeing, serverQuery } from "./callers";

/** Who is signed in. */
export const me = personQueryBeforeAgreeing({
  args: {},
  handler: async (ctx) => ({
    id: ctx.person.id,
    name: ctx.person.name,
    signInIsSetUp: signInIsSetUp(),
  }),
});

/**
 * Who is signed in, by the account's own name alone, also while their account is being
 * deleted: what the app needs to cancel and forget, as them, what their yes left
 * (app/api/after-yes). Nothing else of theirs is read.
 */
export const leaving = anyPersonQuery({
  args: {},
  handler: async (ctx) => ({ id: ctx.person.id }),
});

/**
 * Answers LobotoRoboto's own side, and tells it nothing: how the app learns that the
 * records take it for their own (apps/web/app/api/alive).
 */
export const alive = serverQuery({
  args: {},
  handler: async () => true,
});
