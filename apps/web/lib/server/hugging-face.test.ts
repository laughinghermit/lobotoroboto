import { afterEach, describe, expect, it, vi } from "vitest";
import {
  addressOf,
  deleteStorage,
  errorShapeOf,
  failureOf,
  finishedAtOf,
  HuggingFaceRefused,
  type JobAsked,
  machines,
  nameOf,
  stageOf,
  startJob,
  stopJob,
} from "./hugging-face";

const GB = 1024 ** 3;
const TOKEN = "a-person's-token";

/** Hugging Face, answering each address it is asked with what a test says. */
function huggingFace(answers: Record<string, { status?: number; body?: unknown } | Error>) {
  const seen: { url: string; method: string; headers: Headers; body: unknown }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: URL | string, init?: RequestInit) => {
      const address = String(url);
      seen.push({
        url: address,
        method: init?.method ?? "GET",
        headers: new Headers(init?.headers),
        body: init?.body === undefined ? undefined : JSON.parse(String(init.body)),
      });
      const found = Object.entries(answers).find(([part]) => address.includes(part))?.[1];
      if (found === undefined) return new Response(null, { status: 404 });
      if (found instanceof Error) throw found;
      return Response.json(found.body ?? {}, { status: found.status ?? 200 });
    }),
  );
  return seen;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

// What Hugging Face's own address answered on 2026-11-25, in part.
const OFFERED = [
  {
    name: "cpu-basic",
    prettyName: "CPU Basic",
    cpu: "2 vCPU",
    ram: "16 GB",
    accelerator: null,
    unitCostMicroUSD: 167,
    unitLabel: "minute",
  },
  {
    name: "t4-small",
    prettyName: "Nvidia T4 - small",
    cpu: "4 vCPU",
    ram: "15 GB",
    accelerator: { type: "gpu", model: "T4", quantity: "1", vram: "16 GB", manufacturer: "Nvidia" },
    unitCostMicroUSD: 6667,
    unitLabel: "minute",
  },
  {
    name: "l4x1",
    prettyName: "1x Nvidia L4",
    cpu: "8 vCPU",
    ram: "30 GB",
    accelerator: { type: "gpu", model: "L4", quantity: "1", vram: "24 GB", manufacturer: "Nvidia" },
    unitCostMicroUSD: 13333,
    unitLabel: "minute",
  },
  {
    name: "a10g-largex2",
    prettyName: "2x Nvidia A10G - large",
    cpu: "24 vCPU",
    ram: "92 GB",
    accelerator: {
      type: "gpu",
      model: "A10G",
      quantity: "2",
      vram: "48 GB",
      manufacturer: "Nvidia",
    },
    unitCostMicroUSD: 50000,
    unitLabel: "minute",
  },
  {
    name: "h200",
    prettyName: "Nvidia H200",
    cpu: "23 vCPU",
    ram: "256 GB",
    accelerator: {
      type: "gpu",
      model: "H200",
      quantity: "1",
      vram: "141 GB",
      manufacturer: "Nvidia",
    },
    unitCostMicroUSD: 83333,
    unitLabel: "minute",
  },
];

const JOB: JobAsked = {
  image: "an-image:1",
  command: ["bash", "-c", "true"],
  environment: { LOBOTOROBOTO_STORE: "file:///store" },
  secrets: { LOBOTOROBOTO_ENGINE_KEY: "k".repeat(43) },
  flavor: "t4-small",
  atMostFor: 21_600,
  mounts: [
    {
      type: "model",
      source: "owner/name",
      mountPath: "/model",
      revision: "a".repeat(40),
      readOnly: true,
    },
    { type: "bucket", source: "ada/lobotoroboto", mountPath: "/store" },
  ],
  port: 8787,
};

describe("the machines Hugging Face rents out", () => {
  it("are the ones with GPUs of NVIDIA's, each with its price for an hour in cents", async () => {
    const seen = huggingFace({ "/api/jobs/hardware": { body: OFFERED } });
    expect(await machines()).toEqual([
      { flavor: "t4-small", machine: "Nvidia T4", memory: 16 * GB, ram: 15 * GB, cents: 40 },
      { flavor: "l4x1", machine: "Nvidia L4", memory: 24 * GB, ram: 30 * GB, cents: 80 },
      // Several GPUs: the memory of all of them together, as Hugging Face says it.
      {
        flavor: "a10g-largex2",
        machine: "2 × Nvidia A10G",
        memory: 48 * GB,
        ram: 92 * GB,
        cents: 300,
      },
      { flavor: "h200", machine: "Nvidia H200", memory: 141 * GB, ram: 256 * GB, cents: 500 },
    ]);
    // It is a public list: nobody's token is sent for it.
    expect(seen[0]?.headers.get("authorization")).toBeNull();
  });

  it("leave out whatever is written another way than expected", async () => {
    const odd = [
      { ...OFFERED[1], name: "by-the-hour", unitLabel: "hour" },
      { ...OFFERED[1], name: "no-price", unitCostMicroUSD: 0 },
      { ...OFFERED[1], name: "odd-memory", ram: "15 gigabytes" },
      { ...OFFERED[1], name: 7 },
    ];
    huggingFace({ "/api/jobs/hardware": { body: odd } });
    expect(await machines()).toEqual([]);
    huggingFace({ "/api/jobs/hardware": { body: { not: "a list" } } });
    expect(await machines()).toEqual([]);
  });
});

describe("a person's account on Hugging Face", () => {
  it("is named by Hugging Face itself, for the token of their sign-in", async () => {
    const seen = huggingFace({
      "/oauth/userinfo": { body: { preferred_username: "ada-lovelace" } },
    });
    expect(await nameOf(TOKEN)).toBe("ada-lovelace");
    expect(seen[0]?.headers.get("authorization")).toBe(`Bearer ${TOKEN}`);
  });

  it("is not taken from an answer that names nobody, or something that is no name", async () => {
    huggingFace({ "/oauth/userinfo": { body: { preferred_username: "ada/../x" } } });
    await expect(nameOf(TOKEN)).rejects.toThrow("did not say whose account");
    huggingFace({ "/oauth/userinfo": { status: 401 } });
    await expect(nameOf(TOKEN)).rejects.toThrow("Sign in again in the window");
  });
});

describe("a job in a person's own account", () => {
  it("is asked of Hugging Face with the machine, the model, the storage and one port", async () => {
    const seen = huggingFace({ "/api/jobs/ada": { body: { id: "6b06ee43b6a90bbe997d9672" } } });
    expect(await startJob(TOKEN, "ada", JOB)).toBe("6b06ee43b6a90bbe997d9672");
    expect(seen[0]).toMatchObject({ url: "https://huggingface.co/api/jobs/ada", method: "POST" });
    expect(seen[0]?.headers.get("authorization")).toBe(`Bearer ${TOKEN}`);
    expect(seen[0]?.body).toEqual({
      dockerImage: "an-image:1",
      command: ["bash", "-c", "true"],
      arguments: [],
      environment: { LOBOTOROBOTO_STORE: "file:///store" },
      secrets: { LOBOTOROBOTO_ENGINE_KEY: "k".repeat(43) },
      flavor: "t4-small",
      timeoutSeconds: 21_600,
      labels: { app: "lobotoroboto" },
      volumes: JOB.mounts,
      // Served to callers who may read the person's account, and to nobody else.
      expose: { ports: [8787], portsPublic: [] },
    });
    expect(addressOf("6b06ee43b6a90bbe997d9672", 8787)).toBe(
      "https://6b06ee43b6a90bbe997d9672--8787.hf.jobs",
    );
  });

  it("says in plain words why it could not be started, and never in Hugging Face's own", async () => {
    const said: Record<number, string> = {
      401: "Your sign-in with Hugging Face has run out.",
      // Where to set paying up: Hugging Face's own billing settings.
      402: "has no credit for a GPU. Add a way to pay in your billing settings on Hugging Face (https://huggingface.co/settings/billing)",
      403: "did not let LobotoRoboto start a GPU in your account",
      429: "is busy right now",
      500: "could not start a GPU right now (it answered with 500)",
    };
    for (const [status, words] of Object.entries(said)) {
      huggingFace({
        "/api/jobs/ada": { status: Number(status), body: { error: "<b>secret words</b>" } },
      });
      const refused = await startJob(TOKEN, "ada", JOB).catch((error: unknown) => error);
      expect(refused).toBeInstanceOf(HuggingFaceRefused);
      expect((refused as HuggingFaceRefused).reason).toContain(words);
      expect((refused as HuggingFaceRefused).reason).not.toContain("secret words");
    }
    huggingFace({ "/api/jobs/ada": new Error("connect ECONNREFUSED") });
    await expect(startJob(TOKEN, "ada", JOB)).rejects.toThrow("Hugging Face did not answer.");
    huggingFace({ "/api/jobs/ada": { body: { id: "not a job" } } });
    await expect(startJob(TOKEN, "ada", JOB)).rejects.toThrow("did not say what");
  });

  it("is running, on its way, or gone, whatever Hugging Face calls it", async () => {
    const stage = async (said: unknown, status = 200) => {
      huggingFace({ "/api/jobs/ada/6b06": { status, body: { status: { stage: said } } } });
      return await stageOf(TOKEN, "ada", "6b06");
    };
    expect(await stage("RUNNING")).toBe("running");
    for (const each of ["SCHEDULING", "PENDING", "STARTING", "UPDATING"]) {
      expect(await stage(each)).toBe("on its way");
    }
    for (const each of [
      "COMPLETED",
      "ERROR",
      "CANCELED",
      "DELETING",
      "STOPPED",
      "SOMETHING NEW",
      7,
    ]) {
      expect(await stage(each)).toBe("gone");
    }
    expect(await stage("RUNNING", 404)).toBe("gone");
    await expect(stage("RUNNING", 403)).rejects.toThrow("say how your GPU stands");
  });

  it("says when a job finished, as Hugging Face says it, and nothing where it does not", async () => {
    const finished = async (body: unknown, status = 200) => {
      huggingFace({ "/api/jobs/ada/6b06": { status, body } });
      return await finishedAtOf(TOKEN, "ada", "6b06");
    };
    expect(await finished({ finishedAt: "2026-11-30T12:30:00.000Z" })).toBe(
      Date.parse("2026-11-30T12:30:00.000Z"),
    );
    // While it runs, it has not finished; what is no time is no time.
    expect(await finished({ finishedAt: null })).toBeNull();
    expect(await finished({})).toBeNull();
    expect(await finished({ finishedAt: "not a time" })).toBeNull();
    expect(await finished({ finishedAt: "2026-11-30T12:30:00Z" }, 404)).toBeNull();
    await expect(finished({}, 403)).rejects.toThrow("say how your GPU stands");
  });
});

describe("stopping a job", () => {
  const JOB = "6b06ee43b6a90bbe997d9672";

  it("cancels it in the person's own account, as the person", async () => {
    const seen = huggingFace({ [`/api/jobs/ada/${JOB}/cancel`]: { body: {} } });
    await stopJob(TOKEN, "ada", JOB);
    expect(seen).toHaveLength(1);
    expect(seen[0]?.url).toBe(`https://huggingface.co/api/jobs/ada/${JOB}/cancel`);
    expect(seen[0]?.method).toBe("POST");
    expect(seen[0]?.headers.get("authorization")).toBe(`Bearer ${TOKEN}`);
    expect(seen[0]?.body).toBeUndefined();
  });

  it("takes a job that is not there as stopped", async () => {
    huggingFace({});
    await expect(stopJob(TOKEN, "ada", JOB)).resolves.toBeUndefined();
  });

  it("says why it could not, without Hugging Face's own words", async () => {
    huggingFace({ "/cancel": { status: 403, body: { error: "words from outside" } } });
    await expect(stopJob(TOKEN, "ada", JOB)).rejects.toThrow("stop your GPU in your account");
    huggingFace({ "/cancel": { status: 500, body: { error: "words from outside" } } });
    const refused = await stopJob(TOKEN, "ada", JOB).catch((error: unknown) => error);
    expect(refused).toBeInstanceOf(HuggingFaceRefused);
    expect((refused as HuggingFaceRefused).reason).not.toContain("words from outside");
    huggingFace({ "/cancel": new Error("no network") });
    await expect(stopJob(TOKEN, "ada", JOB)).rejects.toThrow("Hugging Face did not answer.");
  });

  it("puts the names it is given into the address safely", async () => {
    const seen = huggingFace({ "/cancel": { body: {} } });
    await stopJob(TOKEN, "a/b", "c?d");
    expect(seen[0]?.url).toBe("https://huggingface.co/api/jobs/a%2Fb/c%3Fd/cancel");
  });
});

describe("deleting a person's storage", () => {
  // Hugging Face's own address for a bucket, as the installed @huggingface/hub makes and
  // deletes one (createRepo and deleteRepo with `type: "bucket"`). It cannot be tried here
  // against Hugging Face itself: this is that request, against a made-up one.
  // The library takes only what looks like a Hugging Face token, as a sign-in gives one.
  const HF = "hf_oauth_made_up";

  it("deletes the bucket the engine kept working copies in, as the person", async () => {
    const seen = huggingFace({ "/api/buckets/ada-lovelace/lobotoroboto": { status: 200 } });
    await deleteStorage(HF, "ada-lovelace");
    expect(seen).toHaveLength(1);
    expect(seen[0]?.url).toBe("https://huggingface.co/api/buckets/ada-lovelace/lobotoroboto");
    expect(seen[0]?.method).toBe("DELETE");
    expect(seen[0]?.headers.get("authorization")).toBe(`Bearer ${HF}`);
  });

  it("takes one that is not there as deleted", async () => {
    huggingFace({});
    await expect(deleteStorage(HF, "ada-lovelace")).resolves.toBeUndefined();
  });

  it("says why it could not, without Hugging Face's own words", async () => {
    huggingFace({
      "/api/buckets/": { status: 403, body: { error: "Some words of Hugging Face's own" } },
    });
    const said = await deleteStorage(HF, "ada-lovelace").catch((error: unknown) => error);
    expect(said).toBeInstanceOf(HuggingFaceRefused);
    expect((said as HuggingFaceRefused).reason).toBe(
      "Hugging Face did not let LobotoRoboto delete your working copies in your account. Sign in again in the window and allow it, then ask again.",
    );
  });
});

describe("why a job failed, as its agent is told", () => {
  it("is the shape of its traceback: where it was raised and the error's name, never its message", () => {
    const lines = [
      "Loading the model",
      "The model said: something only the person may read",
      "Traceback (most recent call last):",
      '  File "/app/lobotoroboto_engine/recipe.py", line 640, in asked',
      '  File "/store/recipes/abc.py", line 40, in show',
      "ValueError: the model said something only the person may read hf_abcdefghijklmnop",
    ];
    const shape = errorShapeOf(lines);
    expect(shape).toBe(
      "It raised ValueError at lobotoroboto_engine/recipe.py:640 in asked, then recipes/abc.py:40 in show.",
    );
    expect(shape).not.toContain("only the person");
    expect(errorShapeOf(["torch.OutOfMemoryError: CUDA out of memory."])).toContain(
      "ran out of memory",
    );
    expect(errorShapeOf(["Killed"])).toContain("killed");
    expect(errorShapeOf(["all well"])).toBe("");
  });

  it("is nothing where the job did not fail", async () => {
    huggingFace({ "/api/jobs/ada/6b06": { body: { status: { stage: "COMPLETED" } } } });
    expect(await failureOf(TOKEN, "ada", "6b06")).toBeNull();
    huggingFace({
      "/api/jobs/ada/6b06": { body: { status: { stage: "ERROR", message: "Exit code 1" } } },
    });
    expect(await failureOf(TOKEN, "ada", "6b06")).toBe("Exit code 1");
  });
});
