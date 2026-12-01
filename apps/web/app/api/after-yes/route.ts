// What the app does outside Convex after a yes that removed a model of the signed-in
// person's, or their account: it starts the job that cancels on Hugging Face, as the
// person, the GPUs' jobs that the records ended and name for them, and has the engine
// forget what the models left in its store (workflows/clean-up.ts). The door starts the
// same job itself once the person's answer was taken (lib/server/doctor.ts): every yes is
// given in their agent since 2026-11-30, and nothing in the window calls this any more. It
// acts for the signed-in person alone, and starting it again does nothing more. It is still
// answered while their account is being deleted: that is when it is needed.

import { api } from "@lobotoroboto/convex/api";
import { auth } from "@/lib/server/auth";
import { fromElsewhere } from "@/lib/server/origin";
import { cleanUpAfter } from "@/lib/server/wake";

export async function POST(request: Request): Promise<Response> {
  const elsewhere = fromElsewhere(request);
  if (elsewhere) return elsewhere;
  let person: string;
  try {
    person = (await auth().fetchAuthQuery(api.people.leaving, {})).id;
  } catch {
    return new Response(null, { status: 401 });
  }
  try {
    await cleanUpAfter(person);
  } catch (error) {
    console.error("The clean-up after a removal was not started", error);
    return new Response(null, { status: 503 });
  }
  return new Response(null, { status: 204 });
}
