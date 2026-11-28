// The job that cleans up on Hugging Face after a yes that removed something: its steps,
// tried again as the workflow's own retries try them, and the job itself. Without the
// workflow's compiler, a step is a plain function; here a retry is a second call, as the
// runtime makes it, and the workflow's hook and sleep are made for each test.

import { getFunctionName } from "convex/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RetryableError } from "workflow";
import { cancelJobs, cleanUp, forgetFiles, KEPT_BACK, TRY_AGAIN_AFTER } from "./clean-up";

vi.mock("workflow", async (original) => ({
  ...(await original<typeof import("workflow")>()),
  createHook: vi.fn(),
  sleep: vi.fn(async () => undefined),
}));
vi.mock("../lib/server/as-server", () => ({ convexAsServer: vi.fn() }));
vi.mock("../lib/server/hugging-face", async (original) => ({
  ...(await original<typeof import("../lib/server/hugging-face")>()),
  nameOf: vi.fn(async () => "ada-lovelace"),
  stageOf: vi.fn(async () => "running"),
  stopJob: vi.fn(async () => undefined),
  deleteStorage: vi.fn(async () => undefined),
}));

const { createHook } = await import("workflow");
const { convexAsServer } = await import("../lib/server/as-server");
const huggingFace = await import("../lib/server/hugging-face");
const { HuggingFaceRefused } = huggingFace;

const ONE = { id: "cancel-1", job: "6b06ee43b6a90bbe997d9672", namespace: "ada-lovelace" };
const TWO = { id: "cancel-2", job: "0123456789ab", namespace: "ada-lovelace" };
const ROW = {
  id: "owed-1",
  originals: [],
  tensors: ["2".repeat(64)],
  adapters: [],
  optimizers: [],
  all: false,
};
const soon = () => Date.now() + 8 * 60 * 1000;

/**
 * The records of one person: the jobs still to cancel and what is still owed, each written
 * off when the app says it is done, and everything they were asked.
 */
function records(cancels = [ONE, TWO], owed = [ROW]) {
  const left = { cancels: [...cancels], owed: [...owed] };
  const asked: string[] = [];
  const answers: Record<string, (args: Record<string, unknown>) => unknown> = {
    "engines:cancelsFor": () => [...left.cancels],
    "engines:cancelledFor": (args) => {
      left.cancels = left.cancels.filter((each) => each.id !== args.cancel);
      return null;
    },
    "huggingFace:tokenFor": () => ({ token: "a-person's-token", until: null }),
    "removal:owedFor": () => [...left.owed],
    "removal:forgotten": (args) => {
      const ids = args.ids as string[];
      left.owed = left.owed.filter((each) => !ids.includes(each.id));
      return null;
    },
    "models:filesInUse": () => false,
    "engines:answeringFor": () => [],
  };
  const call = async (reference: never, args: Record<string, unknown>) => {
    const name = getFunctionName(reference);
    asked.push(name);
    const answer = answers[name];
    if (!answer) throw new Error(`The records were not expected to be asked ${name}.`);
    return answer(args);
  };
  vi.mocked(convexAsServer).mockResolvedValue({
    query: call,
    mutation: call,
    action: call,
  } as never);
  return { left, asked };
}

/** Runs a step as the workflow's retries run it: again after each `RetryableError`. */
async function withRetries<T>(step: () => Promise<T>, most = 10) {
  const waits: number[] = [];
  for (let tries = 1; ; tries++) {
    try {
      return { answered: await step(), tries, waits };
    } catch (error) {
      if (!(error instanceof RetryableError) || tries >= most) throw error;
      // How long from now the runtime is asked to wait, in round seconds.
      waits.push(Math.round((new Date(error.retryAfter).getTime() - Date.now()) / 1000) * 1000);
    }
  }
}

/** An engine of this computer that fails to forget `failing` times, and then forgets. */
function anEngineThatFailsAndThenForgets(failing: number) {
  vi.stubEnv("NEXT_PUBLIC_ENGINE_ON", "");
  vi.stubEnv("ENGINE_URL", "http://127.0.0.1:8787");
  vi.stubEnv("ENGINE_KEY", "k".repeat(40));
  let fails = failing;
  const asked = vi.fn(async () => {
    if (fails-- > 0) return new Response(null, { status: 503 });
    const done = { forgotten: { originals: 0, tensors: 1, adapters: 0, optimizers: 0 } };
    return new Response(`${JSON.stringify({ done })}\n`);
  });
  vi.stubGlobal("fetch", asked);
  return asked;
}

beforeEach(() => {
  vi.mocked(huggingFace.stopJob).mockReset().mockResolvedValue(undefined);
  vi.mocked(huggingFace.stageOf).mockReset().mockResolvedValue("running");
  vi.mocked(huggingFace.deleteStorage).mockReset().mockResolvedValue(undefined);
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("cancelling what a yes left running", () => {
  it("fails twice, then works, and cancels each job once", async () => {
    const { left } = records();
    // Hugging Face does not answer for the second job, twice.
    let busy = 2;
    vi.mocked(huggingFace.stopJob).mockImplementation(async (_token, _namespace, job) => {
      if (job === TWO.job && busy-- > 0) throw new HuggingFaceRefused("Hugging Face is busy.");
    });
    const run = await withRetries(() => cancelJobs({ person: "ada", until: soon() }));
    expect(run.tries).toBe(3);
    // Each try after a short wait of the workflow's own.
    expect(run.waits).toEqual([TRY_AGAIN_AFTER, TRY_AGAIN_AFTER]);
    expect(run.answered).toEqual({ cancelled: 1, left: 0 });
    // The first job was cancelled once and written off; the second was asked until it was.
    const asked = vi.mocked(huggingFace.stopJob).mock.calls.map(([, , job]) => job);
    expect(asked.filter((job) => job === ONE.job)).toHaveLength(1);
    expect(asked.filter((job) => job === TWO.job)).toHaveLength(3);
    expect(left.cancels).toEqual([]);
  });

  it("asks Hugging Face nothing after the time it has, and leaves what is left in the records", async () => {
    const { left, asked } = records();
    const run = await withRetries(() => cancelJobs({ person: "ada", until: Date.now() - 1 }));
    expect(run.tries).toBe(1);
    expect(run.answered).toEqual({
      cancelled: 0,
      left: 2,
      why: "The time to do it as you ran out.",
    });
    expect(huggingFace.stopJob).not.toHaveBeenCalled();
    expect(asked).toEqual(["engines:cancelsFor"]);
    expect(left.cancels).toEqual([ONE, TWO]);
  });

  it("does not try again where the next try would begin after that time", async () => {
    const { left } = records([TWO]);
    vi.mocked(huggingFace.stopJob).mockRejectedValue(
      new HuggingFaceRefused("Hugging Face is busy."),
    );
    const run = await withRetries(() =>
      cancelJobs({ person: "ada", until: Date.now() + TRY_AGAIN_AFTER / 2 }),
    );
    expect(run.tries).toBe(1);
    expect(run.answered).toMatchObject({ cancelled: 0, left: 1, again: true });
    expect(left.cancels).toEqual([TWO]);
  });

  it("does not try again where the person's sign-in cannot be had: that does not mend", async () => {
    records([ONE]);
    vi.mocked(convexAsServer).mockResolvedValue({
      query: async () => [ONE],
      action: async () => {
        const { ConvexError } = await import("convex/values");
        throw new ConvexError("Your sign-in with Hugging Face has run out.");
      },
    } as never);
    const run = await withRetries(() => cancelJobs({ person: "ada", until: soon() }));
    expect(run.tries).toBe(1);
    expect(run.answered).toEqual({
      cancelled: 0,
      left: 1,
      why: "Your sign-in with Hugging Face has run out.",
    });
  });
});

describe("forgetting what a removed model left", () => {
  it("fails twice, then works, and writes the row off once", async () => {
    const { left, asked } = records([], [ROW]);
    const engine = anEngineThatFailsAndThenForgets(2);
    const run = await withRetries(() => forgetFiles({ person: "ada", until: soon() }));
    expect(run.tries).toBe(3);
    expect(run.answered).toEqual({ forgotten: 1, left: 0 });
    expect(engine).toHaveBeenCalledTimes(3);
    expect(asked.filter((name) => name === "removal:forgotten")).toHaveLength(1);
    expect(left.owed).toEqual([]);
  });

  it("ends plainly where no GPU of the person's runs now: it is forgotten when the next one starts", async () => {
    vi.stubEnv("NEXT_PUBLIC_ENGINE_ON", "huggingface");
    const { left } = records([], [ROW]);
    const run = await withRetries(() => forgetFiles({ person: "ada", until: soon() }));
    expect(run.tries).toBe(1);
    expect(run.answered).toMatchObject({ forgotten: 0, left: 1 });
    expect(left.owed).toEqual([ROW]);
  });

  it("asks the engine nothing after the time it has, and leaves what is owed in the records", async () => {
    const { left } = records([], [ROW]);
    const engine = anEngineThatFailsAndThenForgets(0);
    const run = await withRetries(() => forgetFiles({ person: "ada", until: Date.now() - 1 }));
    expect(run.answered).toEqual({
      forgotten: 0,
      left: 1,
      why: "The time to do it as you ran out.",
    });
    expect(engine).not.toHaveBeenCalled();
    expect(left.owed).toEqual([ROW]);
  });

  it("deletes a deleted account's whole storage, and tries again where Hugging Face failed", async () => {
    vi.stubEnv("NEXT_PUBLIC_ENGINE_ON", "huggingface");
    const { left } = records([], [{ ...ROW, all: true }]);
    vi.mocked(huggingFace.deleteStorage)
      .mockRejectedValueOnce(new HuggingFaceRefused("Hugging Face did not answer."))
      .mockResolvedValue(undefined);
    const run = await withRetries(() => forgetFiles({ person: "ada", until: soon() }));
    expect(run.tries).toBe(2);
    expect(run.answered).toEqual({ forgotten: 1, left: 0 });
    expect(left.owed).toEqual([]);
  });
});

describe("the job", () => {
  /** The job's hook: whether another job holds the person's name, and the words it gets. */
  function aHook(conflict: boolean, words: { until: number }[] = []) {
    const waiting = [...words];
    vi.mocked(createHook).mockReturnValue({
      getConflict: async () => (conflict ? { runId: "the-other-one" } : null),
      [Symbol.asyncIterator]: () => ({
        next: () => {
          const word = waiting.shift();
          // A word that never comes loses the race with the sleep.
          return word ? Promise.resolve({ value: word, done: false }) : new Promise(() => {});
        },
      }),
    } as never);
  }

  it("does nothing where it is a second start for the same person", async () => {
    aHook(true);
    const { asked } = records();
    await cleanUp({ person: "ada", until: soon() });
    expect(vi.mocked(createHook).mock.calls).toEqual([[{ token: "clean-up:ada" }]]);
    expect(asked).toEqual([]);
    expect(huggingFace.stopJob).not.toHaveBeenCalled();
  });

  it("cancels and forgets once, and ends", async () => {
    aHook(false);
    anEngineThatFailsAndThenForgets(0);
    const { left } = records();
    await cleanUp({ person: "ada", until: soon() });
    expect(huggingFace.stopJob).toHaveBeenCalledTimes(2);
    expect(left).toEqual({ cancels: [], owed: [] });
  });

  it("goes again where another yes of the person's left more meanwhile", async () => {
    aHook(false, [{ until: soon() }]);
    anEngineThatFailsAndThenForgets(0);
    const { asked } = records([ONE], []);
    await cleanUp({ person: "ada", until: soon() });
    expect(asked.filter((name) => name === "engines:cancelsFor")).toHaveLength(2);
    expect(huggingFace.stopJob).toHaveBeenCalledTimes(1);
  });

  it("keeps back from the time a deleted account's sign-in is kept what one last call may take", () => {
    expect(KEPT_BACK).toBeGreaterThanOrEqual(60_000 + TRY_AGAIN_AFTER);
  });
});
