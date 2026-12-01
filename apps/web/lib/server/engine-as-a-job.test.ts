import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import {
  callEngine,
  callEngineOrStarting,
  EngineFailed,
  EngineRefused,
  EngineStarting,
  EngineStopped,
} from "./engine";
import { NoEngine, type Reached } from "./gpu";

// The engine is a job in the person's own account here: where it answers is found out
// for each call (gpu.ts, which has its own tests).
vi.mock("./gpu", async (original) => ({
  ...(await original<typeof import("./gpu")>()),
  engineIsAJob: () => true,
  reach: vi.fn(),
}));
const { reach } = await import("./gpu");

const shape = z.strictObject({ answer: z.string() });
const WHO = { person: "ada", model: "model-1" };
const STARTING = new EngineStarting(
  "A GPU is starting for this model: Nvidia T4, $0.40 an hour.",
  "Starting a GPU: Nvidia T4, $0.40 an hour",
);
const line = (item: unknown) => `${JSON.stringify(item)}\n`;

/** Where a person's engine answers, for a test. */
function place(
  silent: Reached["silent"] = async () => {
    throw STARTING;
  },
): Reached {
  return {
    url: "https://6b06ee43b6a90bbe997d9672--8787.hf.jobs",
    headers: { authorization: "Bearer a-person's-token", "x-engine-key": "k".repeat(43) },
    silent,
  };
}

/** A job's door, answering with these statuses one after the other, then with an answer. */
function door(statuses: number[]) {
  const seen: { url: string; headers: Headers }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: URL | string, init?: RequestInit) => {
      seen.push({ url: String(url), headers: new Headers(init?.headers) });
      const status = statuses.shift();
      if (status !== undefined) return new Response("no job answers here", { status });
      return new Response(
        line({ line: "The engine has the call." }) + line({ done: { answer: "Dodoma" } }),
      );
    }),
  );
  return seen;
}

beforeEach(() => {
  vi.mocked(reach).mockReset();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("a call to a person's own engine", () => {
  it("goes to their job, with their sign-in and the job's own key", async () => {
    vi.mocked(reach).mockResolvedValue(place());
    const seen = door([]);
    expect(await callEngine(WHO, "/show", { prompt: "x" }, shape)).toEqual({ answer: "Dodoma" });
    expect(reach).toHaveBeenCalledWith(WHO);
    expect(seen[0]?.url).toBe("https://6b06ee43b6a90bbe997d9672--8787.hf.jobs/show");
    expect(seen[0]?.headers.get("authorization")).toBe("Bearer a-person's-token");
    expect(seen[0]?.headers.get("x-engine-key")).toBe("k".repeat(43));
  });

  it("has to say whose engine it is for", async () => {
    await expect(callEngine(null, "/look", { repo: "x/y" }, shape)).rejects.toBeInstanceOf(
      EngineFailed,
    );
    expect(reach).not.toHaveBeenCalled();
  });

  it("does not wait for a GPU that is coming up: it says so, and asks nothing of it", async () => {
    vi.mocked(reach).mockRejectedValue(STARTING);
    const seen = door([]);
    await expect(callEngine(WHO, "/show", {}, shape)).rejects.toBe(STARTING);
    expect(reach).toHaveBeenCalledTimes(1);
    expect(seen).toHaveLength(0);
  });

  it("in a job's step, says on its line that a GPU is starting, asks whether the work is still wanted, and gives up its turn", async () => {
    vi.mocked(reach).mockRejectedValue(STARTING);
    const seen = door([]);
    const lines: string[] = [];
    const wanted = vi.fn(async () => true);
    expect(
      await callEngineOrStarting(WHO, "/train/steps", {}, shape, {
        onLine: (said) => void lines.push(said),
        stillWanted: wanted,
      }),
    ).toEqual({ starting: "Starting a GPU: Nvidia T4, $0.40 an hour" });
    // Said with the machine and its price, as it always was.
    expect(lines).toEqual(["Starting a GPU: Nvidia T4, $0.40 an hour"]);
    expect(wanted).toHaveBeenCalledTimes(1);
    // Nothing was asked of the engine.
    expect(seen).toHaveLength(0);
  });

  it("in a job's step, ends at once where the work is no longer wanted while a GPU comes up", async () => {
    vi.mocked(reach).mockRejectedValue(STARTING);
    await expect(
      callEngineOrStarting(WHO, "/train/steps", {}, shape, { stillWanted: () => false }),
    ).rejects.toBeInstanceOf(EngineStopped);
    expect(reach).toHaveBeenCalledTimes(1);
  });

  it("in a job's step, answers as the engine answers once it is up", async () => {
    vi.mocked(reach).mockResolvedValue(place());
    door([]);
    expect(await callEngineOrStarting(WHO, "/show", {}, shape)).toEqual({ answer: "Dodoma" });
  });

  it("says why no engine can be had, as a refusal with its reason", async () => {
    vi.mocked(reach).mockRejectedValue(new NoEngine("Your sign-in with Hugging Face has run out."));
    const refused = await callEngine(WHO, "/show", {}, shape).catch((error: unknown) => error);
    expect(refused).toBeInstanceOf(EngineRefused);
    expect((refused as EngineRefused).reason).toBe("Your sign-in with Hugging Face has run out.");
  });

  it("finds out what became of a job whose door answers for nobody, and says that a GPU is on its way", async () => {
    const silent = vi.fn(async () => {
      throw STARTING;
    });
    vi.mocked(reach).mockResolvedValueOnce(place(silent)).mockResolvedValue(place());
    const seen = door([503]);
    expect(await callEngineOrStarting(WHO, "/show", {}, shape)).toEqual({
      starting: "Starting a GPU: Nvidia T4, $0.40 an hour",
    });
    expect(silent).toHaveBeenCalledTimes(1);
    // The next look goes on with the next one.
    expect(await callEngineOrStarting(WHO, "/show", {}, shape)).toEqual({ answer: "Dodoma" });
    expect(seen).toHaveLength(2);
  });

  it("takes the engine's own no for an answer, and asks nobody what became of the job", async () => {
    const silent = vi.fn(async () => {
      throw STARTING;
    });
    vi.mocked(reach).mockResolvedValue(place(silent));
    door([401]);
    await expect(callEngine(WHO, "/show", {}, shape)).rejects.toThrow("did not accept the key");
    expect(silent).not.toHaveBeenCalled();
  });
});
