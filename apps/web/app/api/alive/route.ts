// Says whether the window's server is up, and whether the records take it for
// LobotoRoboto's own side: on Vercel that is the token Vercel signs for each function, on
// a laptop the app's own key (lib/server/as-server.ts). It tells nothing else, and nothing
// of anyone. Anyone may ask, so the records are asked at most once in ten seconds: what is
// answered in between is the last answer.

import { api } from "@lobotoroboto/convex/api";
import { convexAsServer } from "@/lib/server/as-server";

export const dynamic = "force-dynamic";

const ASKED_AT_MOST_EVERY = 10_000;
let last: { at: number; records: boolean } | null = null;

async function recordsTakeIt(): Promise<boolean> {
  if (last && Date.now() - last.at < ASKED_AT_MOST_EVERY) return last.records;
  let records = false;
  try {
    records = (await (await convexAsServer()).query(api.people.alive, {})) === true;
  } catch {
    // Why not is for the logs of whoever runs it, not for whoever asks.
    records = false;
  }
  last = { at: Date.now(), records };
  return records;
}

export async function GET(): Promise<Response> {
  const records = await recordsTakeIt();
  return Response.json(
    { window: true, records },
    { status: records ? 200 : 503, headers: { "cache-control": "no-store" } },
  );
}
