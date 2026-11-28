// Hugging Face, as a person: who they are there, the machines it rents out, the place
// where the engine keeps a model's working copies, and a job of theirs.
//
// What belongs to a person is reached with the token their own sign-in gave. The caller
// hands it in for one piece of work. It is never kept, logged or shown here, and what
// Hugging Face answers in words is never passed on: it is text from outside.

import { createRepo, deleteRepo, HubApiError } from "@huggingface/hub";

const HUB = "https://huggingface.co";
const GB = 1024 ** 3;
// How long Hugging Face is given to answer one question, in milliseconds.
const ANSWERS_WITHIN = 30_000;

/** Hugging Face will not do this, and here is why, in a sentence a person can read. */
export class HuggingFaceRefused extends Error {
  constructor(readonly reason: string) {
    super(reason);
    this.name = "HuggingFaceRefused";
  }
}

/** What went wrong, by what Hugging Face answered with. Its own words are left out. */
function refusal(status: number, doing: string): HuggingFaceRefused {
  if (status === 401) {
    return new HuggingFaceRefused(
      "Your sign-in with Hugging Face has run out. Sign in again in the window, then ask again.",
    );
  }
  if (status === 402) {
    return new HuggingFaceRefused(
      "Your Hugging Face account has no credit for a GPU. Add a way to pay in your billing " +
        "settings on Hugging Face (https://huggingface.co/settings/billing), then ask again.",
    );
  }
  if (status === 403) {
    return new HuggingFaceRefused(
      `Hugging Face did not let LobotoRoboto ${doing} in your account. Sign in again in the ` +
        "window and allow it, then ask again.",
    );
  }
  if (status === 429) {
    return new HuggingFaceRefused("Hugging Face is busy right now. Ask again in a minute.");
  }
  return new HuggingFaceRefused(
    `Hugging Face could not ${doing} right now (it answered with ${status}). Nothing was changed.`,
  );
}

async function asked(url: string, token: string | null, init: RequestInit = {}): Promise<Response> {
  try {
    return await fetch(url, {
      ...init,
      headers: {
        ...(token === null ? {} : { authorization: `Bearer ${token}` }),
        ...(init.body === undefined ? {} : { "content-type": "application/json" }),
      },
      // Hugging Face is not waited on for ever: whoever asked is told to ask again.
      signal: AbortSignal.timeout(ANSWERS_WITHIN),
    });
  } catch {
    throw new HuggingFaceRefused("Hugging Face did not answer. Ask again in a minute.");
  }
}

/** The account's name on Hugging Face: where a person's jobs and their storage live. */
export async function nameOf(token: string): Promise<string> {
  const response = await asked(`${HUB}/oauth/userinfo`, token);
  if (!response.ok) throw refusal(response.status, "see who you are");
  const said = (await response.json()) as { preferred_username?: unknown };
  const name = said.preferred_username;
  if (typeof name !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/.test(name)) {
    throw new HuggingFaceRefused("Hugging Face did not say whose account this is.");
  }
  return name;
}

/** One machine with one GPU, as the records take it (packages/convex/convex/engines.ts). */
export type Machine = {
  flavor: string;
  machine: string;
  memory: number;
  ram: number;
  cents: number;
};

/** "16 GB" as a number of bytes, or nothing where it is written another way. */
function bytesOf(written: unknown): number | null {
  const found = typeof written === "string" ? /^(\d+(?:\.\d+)?) GB$/.exec(written) : null;
  return found ? Math.round(Number(found[1]) * GB) : null;
}

/**
 * The machines with one GPU that Hugging Face rents out for jobs right now, with what
 * each costs an hour. Which of them a model gets is the records' to say.
 */
export async function machines(): Promise<Machine[]> {
  const response = await asked(`${HUB}/api/jobs/hardware`, null);
  if (!response.ok) throw refusal(response.status, "say which GPUs it has");
  const offered = (await response.json()) as unknown;
  if (!Array.isArray(offered)) return [];
  const found: Machine[] = [];
  for (const each of offered as Record<string, unknown>[]) {
    const gpu = each.accelerator as Record<string, unknown> | null | undefined;
    // The engine computes on one GPU, of NVIDIA's.
    if (gpu?.type !== "gpu" || gpu.manufacturer !== "Nvidia" || gpu.quantity !== "1") continue;
    const memory = bytesOf(gpu.vram);
    const ram = bytesOf(each.ram);
    const flavor = each.name;
    const cost = each.unitCostMicroUSD;
    if (memory === null || ram === null || typeof flavor !== "string") continue;
    // Hugging Face prices a minute, in millionths of a dollar.
    if (each.unitLabel !== "minute" || typeof cost !== "number" || !(cost > 0)) continue;
    const cents = Math.round((cost * 60) / 10_000);
    if (cents < 1) continue;
    found.push({ flavor, machine: `Nvidia ${String(gpu.model)}`, memory, ram, cents });
  }
  return found;
}

/**
 * The place in a person's own account where the engine keeps a model's working copies:
 * a private bucket, made the first time it is asked for. Answers with its name.
 */
export async function storageOf(token: string, namespace: string): Promise<string> {
  const name = `${namespace}/lobotoroboto`;
  try {
    await createRepo({ repo: { type: "bucket", name }, visibility: "private", accessToken: token });
  } catch (error) {
    // It is there already: made on an earlier visit.
    if (error instanceof HubApiError && error.statusCode === 409) return name;
    if (error instanceof HubApiError) throw refusal(error.statusCode, "keep working copies");
    throw new HuggingFaceRefused("Hugging Face did not answer. Ask again in a minute.");
  }
  return name;
}

/**
 * Deletes the place in a person's own account where the engine kept their working copies,
 * with all it holds: where their account with LobotoRoboto is deleted. One that is not
 * there any more is taken as deleted.
 */
export async function deleteStorage(token: string, namespace: string): Promise<void> {
  const name = `${namespace}/lobotoroboto`;
  try {
    await deleteRepo({ repo: { type: "bucket", name }, accessToken: token });
  } catch (error) {
    if (error instanceof HubApiError && error.statusCode === 404) return;
    if (error instanceof HubApiError) throw refusal(error.statusCode, "delete your working copies");
    throw new HuggingFaceRefused("Hugging Face did not answer. Ask again in a minute.");
  }
}

/** Something that a job is given to read or to write: a model, or a person's storage. */
export type Mount =
  | { type: "model"; source: string; mountPath: string; revision: string; readOnly: true }
  | { type: "bucket"; source: string; mountPath: string };

/** A job, as it is asked of Hugging Face. */
export type JobAsked = {
  image: string;
  command: string[];
  environment: Record<string, string>;
  /** What the job is told and nobody is shown. */
  secrets: Record<string, string>;
  flavor: string;
  /** The longest it may run, in seconds. */
  atMostFor: number;
  mounts: Mount[];
  /** The one port it serves, to callers who may read the person's account. */
  port: number;
};

/** Starts a job in a person's own account. Answers with the job's name. */
export async function startJob(token: string, namespace: string, job: JobAsked): Promise<string> {
  const response = await asked(`${HUB}/api/jobs/${encodeURIComponent(namespace)}`, token, {
    method: "POST",
    body: JSON.stringify({
      dockerImage: job.image,
      command: job.command,
      arguments: [],
      environment: job.environment,
      secrets: job.secrets,
      flavor: job.flavor,
      timeoutSeconds: job.atMostFor,
      labels: { app: "lobotoroboto" },
      volumes: job.mounts,
      expose: { ports: [job.port], portsPublic: [] },
    }),
  });
  if (!response.ok) throw refusal(response.status, "start a GPU");
  const made = (await response.json()) as { id?: unknown };
  if (typeof made.id !== "string" || !/^[0-9a-f]{12,64}$/.test(made.id)) {
    throw new HuggingFaceRefused("Hugging Face started something, and did not say what.");
  }
  return made.id;
}

// How Hugging Face says a job stands while it may still come to answer.
const ON_ITS_WAY = ["SCHEDULING", "PENDING", "STARTING", "UPDATING", "QUEUED"];

/** How a job stands: running, on its way, or gone, whatever it ended as. */
export async function stageOf(
  token: string,
  namespace: string,
  job: string,
): Promise<"running" | "on its way" | "gone"> {
  const response = await asked(
    `${HUB}/api/jobs/${encodeURIComponent(namespace)}/${encodeURIComponent(job)}`,
    token,
  );
  if (response.status === 404) return "gone";
  if (!response.ok) throw refusal(response.status, "say how your GPU stands");
  const said = (await response.json()) as { status?: { stage?: unknown } };
  const stage = said.status?.stage;
  if (stage === "RUNNING") return "running";
  return typeof stage === "string" && ON_ITS_WAY.includes(stage) ? "on its way" : "gone";
}

/**
 * Cancels a job in a person's own account: its GPU stops, and so does what it costs. A
 * job that is not there any more is taken as stopped.
 */
export async function stopJob(token: string, namespace: string, job: string): Promise<void> {
  const response = await asked(
    `${HUB}/api/jobs/${encodeURIComponent(namespace)}/${encodeURIComponent(job)}/cancel`,
    token,
    { method: "POST" },
  );
  if (response.status === 404) return;
  if (!response.ok) throw refusal(response.status, "stop your GPU");
}

/** Where a job's port answers. Hugging Face lets in only who may read the person's account. */
export function addressOf(job: string, port: number): string {
  return `https://${job}--${port}.hf.jobs`;
}
