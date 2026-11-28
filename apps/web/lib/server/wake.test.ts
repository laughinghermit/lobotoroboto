// How the job that cleans up after a removal is started: as the other jobs are woken.

import { CANCEL_WITHIN } from "@lobotoroboto/convex/cleanUp";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("workflow/api", () => ({ resumeHook: vi.fn(), start: vi.fn() }));
vi.mock("@/workflows/make-change", () => ({ makeChange: "makeChange" }));
vi.mock("@/workflows/method", () => ({ changeOfAKind: "changeOfAKind" }));
vi.mock("@/workflows/publish", () => ({ publish: "publish" }));
vi.mock("@/workflows/train", () => ({ train: "train" }));
vi.mock("@/workflows/clean-up", () => import("../../workflows/clean-up"));

const { resumeHook, start } = await import("workflow/api");
const { cleanUp, KEPT_BACK } = await import("../../workflows/clean-up");
const { cleanUpAfter } = await import("./wake");

beforeEach(() => {
  vi.useFakeTimers();
  vi.mocked(resumeHook).mockReset();
  vi.mocked(start).mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("starting the clean-up after a removal", () => {
  it("starts the job for the person, with the time it has to ask anything outside the records", async () => {
    vi.mocked(resumeHook).mockRejectedValue(new Error("No hook of that name."));
    await cleanUpAfter("ada");
    const until = Date.now() + CANCEL_WITHIN - KEPT_BACK;
    expect(vi.mocked(resumeHook).mock.calls).toEqual([["clean-up:ada", { until }]]);
    expect(vi.mocked(start).mock.calls).toEqual([[cleanUp, [{ person: "ada", until }]]]);
  });

  it("starts none where one runs for the person: that one is told", async () => {
    vi.mocked(resumeHook).mockResolvedValue({} as never);
    await cleanUpAfter("ada");
    expect(resumeHook).toHaveBeenCalledTimes(1);
    expect(start).not.toHaveBeenCalled();
  });
});
