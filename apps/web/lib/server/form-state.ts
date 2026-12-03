// The state a form travels with (`requestState`, MCP's revision 2026-07-28): which request it
// asked and the digest of the text it showed, signed by the door, so that what comes back
// with an answer is what the door minted for this person's agent, a short while ago.
//
// It round-trips through the person's app and comes back as input anyone could have written:
// the SDK protects nothing of its own. Its codec (`createRequestStateCodec`) signs it with
// HMAC-SHA256, binds it to the person and the agent that hold the door, and lets it live
// fifteen minutes. Signing proves only that the door minted it: a form is as trustworthy as
// the person's own app, which is what shows it (docs/design.md, "Consent").
//
// The key is a setting of the app's own, `FORM_STATE_KEY`: at least 32 random bytes, written
// in base64url. On a laptop `pnpm run setup:local` makes it; in the cloud it is a secret of
// the Vercel project (docs/your-own-copy-in-the-cloud.md). Where it is missing or short,
// nothing is minted and nothing is taken: the door fails closed, and says so.

import {
  createRequestStateCodec,
  type RequestStateCodec,
  type ServerContext,
} from "@modelcontextprotocol/server";

/** What a form's state holds: the request it asked, and the digest of the text it showed. */
export type FormState = { request: string; digest: string };

// How long a form's state is taken back, in seconds.
export const FORM_STATE_SECONDS = 15 * 60;

/** The sentence said where the door has no key to sign a form's state with. */
export const NO_FORM_KEY =
  "LobotoRoboto cannot ask in a form on this server: its key for signing forms (FORM_STATE_KEY) is not set. Nothing was asked or taken; the person can type their answer in their agent instead.";

/** Whose agent a state is bound to: the person and the agent the door let in. */
function boundTo(ctx: ServerContext): string {
  const extra = (ctx as { http?: { authInfo?: { extra?: Record<string, unknown> } } }).http
    ?.authInfo?.extra;
  return `${String(extra?.person ?? "")}\0${String(extra?.agent ?? "")}`;
}

let made: { from: string; codec: RequestStateCodec<FormState> } | null = null;

/** The codec, made from the key as it is set now; none where it is missing or short. */
export function formStateCodec(): RequestStateCodec<FormState> | null {
  const from = process.env.FORM_STATE_KEY ?? "";
  const key = Buffer.from(from, "base64url");
  if (key.length < 32) return null;
  if (made?.from !== from) {
    made = {
      from,
      codec: createRequestStateCodec<FormState>({
        key,
        ttlSeconds: FORM_STATE_SECONDS,
        bind: boundTo,
      }),
    };
  }
  return made.codec;
}

/**
 * Verifies a state that came back, before any tool runs: the SDK's hook. Throws where it was
 * not minted here, for this person's agent, in the last fifteen minutes, or where no key is
 * set.
 */
export async function verifyFormState(state: string, ctx: ServerContext): Promise<FormState> {
  const codec = formStateCodec();
  if (!codec) throw new Error(NO_FORM_KEY);
  return await codec.verify(state, ctx);
}
