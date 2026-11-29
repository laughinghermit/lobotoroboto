// How a job waits for a person's GPU to come up: a sleep of the workflow's own between
// looks, and a step that asks the engine nothing until the GPU is up. The workflow's
// `sleep` is the runtime's; here it is counted and returns at once.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { callEngineOrStarting, EngineStarting, EngineStopped } from "../lib/server/engine";
import { NoEngine, type Reached, reach } from "../lib/server/gpu";
import { LOOK_EVERY, MOST_LOOKS, NOT_UP, untilUp } from "./until-up";

vi.mock("workflow", () => ({ sleep: vi.fn(async () => undefined) }));
vi.mock("../lib/server/gpu", async (original) => ({
  ...(await original<typeof import("../lib/server/gpu")>()),
  engineIsAJob: () => true,
  reach: vi.fn(),
}));
const { sleep } = await import("workflow");

const shape = z.strictObject({ answer: z.string() });
const WHO = { person: "ada", model: "model-1" };
const SHORT = "Starting a GPU: Nvidia T4, $0.40 an hour";
const STARTING = new EngineStarting("A GPU is starting for this model.", SHORT);
const line = (item: unknown) => `${JSON.stringify(item)}\n`;

const PLACE: Reached = {
  url: "https://6b06ee43b6a90bbe997d9672--8787.hf.jobs",
  headers: { authorization: "Bearer a-person's-token", "x-engine-key": "k".repeat(43) },
  silent: async () => {
    throw STARTING;
  },
};

/** The engine's door: every piece of work sent to it, and its answer. */
function engine() {
  const sent: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: URL | string) => {
      sent.push(String(url));
      return new Response(
        line({ line: "The engine has the call." }) + line({ done: { answer: "Dodoma" } }),
      );
    }),
  );
  return sent;
}

/** A step of a job that calls the engine once, as the workflows' steps do. */
function aStep(lines: string[], wanted: () => boolean = () => true) {
  return vi.fn(async (starting: string | null) => {
    if (starting !== null) lines.push(`(it keeps saying: ${starting})`);
    return await callEngineOrStarting(WHO, "/refusing/change", { the: "work" }, shape, {
      onLine: (said) => void lines.push(said),
      stillWanted: wanted,
    });
  });
}

beforeEach(() => {
  vi.mocked(reach).mockReset();
  vi.mocked(sleep).mockClear();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("a job that waits for a person's GPU", () => {
  it("sleeps its own way between looks, says the GPU's line, and sends the work once, when the GPU is up", async () => {
    vi.mocked(reach)
      .mockRejectedValueOnce(STARTING)
      .mockRejectedValueOnce(STARTING)
      .mockResolvedValue(PLACE);
    const sent = engine();
    const lines: string[] = [];
    const step = aStep(lines);
    expect(await untilUp(step)).toEqual({ answer: "Dodoma" });
    // Three looks, with a sleep of the workflow's between each, and none inside a step.
    expect(step.mock.calls).toEqual([[null], [SHORT], [SHORT]]);
    expect(vi.mocked(sleep).mock.calls).toEqual([[LOOK_EVERY], [LOOK_EVERY]]);
    // The work went to the engine once, after the GPU was up.
    expect(sent).toEqual([`${PLACE.url}/refusing/change`]);
    // While it waited it said which machine is starting and what it costs.
    expect(lines).toEqual([
      SHORT,
      `(it keeps saying: ${SHORT})`,
      SHORT,
      `(it keeps saying: ${SHORT})`,
      "The engine has the call.",
    ]);
  });

  it("does not wait for ever: after four minutes of looks it fails, as a step that failed does", async () => {
    vi.mocked(reach).mockRejectedValue(STARTING);
    const sent = engine();
    const step = aStep([]);
    await expect(untilUp(step)).rejects.toThrow(NOT_UP);
    expect(step).toHaveBeenCalledTimes(MOST_LOOKS);
    expect(sleep).toHaveBeenCalledTimes(MOST_LOOKS - 1);
    expect(MOST_LOOKS * Number.parseInt(LOOK_EVERY, 10)).toBe(4 * 60);
    expect(sent).toEqual([]);
  });

  it("ends at once when the work is no longer wanted while it waits", async () => {
    vi.mocked(reach).mockRejectedValue(STARTING);
    const sent = engine();
    const wanted = [true, false];
    const step = aStep([], () => wanted.shift() ?? false);
    await expect(untilUp(step)).rejects.toBeInstanceOf(EngineStopped);
    expect(step).toHaveBeenCalledTimes(2);
    expect(sleep).toHaveBeenCalledTimes(1);
    expect(sent).toEqual([]);
  });

  it("does not wait where no GPU can be had: the step is told why at its first look", async () => {
    vi.mocked(reach).mockRejectedValue(new NoEngine("Your sign-in with Hugging Face has run out."));
    const step = aStep([]);
    await expect(untilUp(step)).rejects.toThrow("Your sign-in with Hugging Face has run out.");
    expect(step).toHaveBeenCalledTimes(1);
    expect(sleep).not.toHaveBeenCalled();
  });

  it("goes on at once with what a step answered that is no word of a GPU", async () => {
    expect(await untilUp(async () => "lost" as const)).toBe("lost");
    expect(await untilUp(async () => ({ steps: 3, better: true }))).toEqual({
      steps: 3,
      better: true,
    });
    expect(sleep).not.toHaveBeenCalled();
  });
});
