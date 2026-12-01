// Wakes the job that waits on a request, once the person has answered it. The door wakes it
// itself where their answer was taken (lib/server/doctor.ts); nothing in the window answers
// since 2026-11-30, and this stays for a signed-in person's own browser. It is taken only
// from the person whose request it is. What a wake does, and that it gives a job nothing, is
// said where it is done (lib/server/wake.ts).

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { auth } from "@/lib/server/auth";
import { fromElsewhere } from "@/lib/server/origin";
import { wakeJob } from "@/lib/server/wake";

export async function POST(request: Request): Promise<Response> {
  const elsewhere = fromElsewhere(request);
  if (elsewhere) return elsewhere;
  let id: unknown;
  try {
    id = ((await request.json()) as { request?: unknown }).request;
  } catch {
    return new Response(null, { status: 400 });
  }
  if (typeof id !== "string" || id.length === 0 || id.length > 64) {
    return new Response(null, { status: 400 });
  }
  let asked: { action: string; state: string; model: string | null };
  let person: string;
  try {
    asked = await auth().fetchAuthQuery(api.requests.one, { request: id as Id<"requests"> });
    person = (await auth().fetchAuthQuery(api.people.me, {})).id;
  } catch {
    return new Response(null, { status: 404 });
  }
  await wakeJob(person, id, asked);
  return new Response(null, { status: 204 });
}
