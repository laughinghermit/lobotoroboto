import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { callEngine, EngineFailed, EngineRefused, EngineStopped } from "./engine";

const shape = z.strictObject({ answer: z.string() });

/** An engine that answers with these pieces, one after the other, as they are. */
function engineSaying(pieces: string[], status = 200) {
  const seen: { url: string; headers: Headers; body: string; signal: AbortSignal | null }[] = [];
  const stub = vi.fn(async (url: URL | string, init?: RequestInit) => {
    seen.push({
      url: String(url),
      headers: new Headers(init?.headers),
      body: String(init?.body),
      signal: init?.signal ?? null,
    });
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const piece of pieces) controller.enqueue(encoder.encode(piece));
        controller.close();
      },
    });
    return new Response(body, { status });
  });
  vi.stubGlobal("fetch", stub);
  return seen;
}

const line = (item: unknown) => `${JSON.stringify(item)}\n`;

beforeEach(() => {
  vi.stubEnv("ENGINE_URL", "http://127.0.0.1:8787");
  vi.stubEnv("ENGINE_KEY", "k".repeat(40));
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("a call to the engine", () => {
  it("hands on each line as it comes, and answers with what the engine found", async () => {
    const seen = engineSaying([
      line({ line: "The engine has the call." }),
      line({ beat: true }),
      line({ line: "Trying the edit at layer 10" }),
      line({ done: { answer: "Dodoma" } }),
    ]);
    const lines: string[] = [];
    const found = await callEngine(null, "/say", { prompt: "x" }, shape, {
      onLine: (said) => {
        lines.push(said);
      },
    });
    expect(found).toEqual({ answer: "Dodoma" });
    expect(lines).toEqual(["The engine has the call.", "Trying the edit at layer 10"]);
    expect(seen[0]?.url).toBe("http://127.0.0.1:8787/say");
    expect(seen[0]?.headers.get("x-engine-key")).toBe("k".repeat(40));
    expect(JSON.parse(seen[0]?.body ?? "")).toEqual({ prompt: "x" });
  });

  it("puts a line together that arrived in pieces", async () => {
    const whole = line({ done: { answer: "Dar es Salaam" } });
    engineSaying([line({ line: "one" }) + whole.slice(0, 9), whole.slice(9, 20), whole.slice(20)]);
    expect(await callEngine(null, "/say", {}, shape)).toEqual({ answer: "Dar es Salaam" });
  });

  it("passes a refusal on in the engine's own words", async () => {
    engineSaying([line({ refused: "This model is gated." })]);
    const refusal = await callEngine(null, "/look", {}, shape).catch((error: unknown) => error);
    expect(refusal).toBeInstanceOf(EngineRefused);
    expect((refusal as EngineRefused).reason).toBe("This model is gated.");
  });

  it("says that the engine failed, and nothing of what went wrong inside it", async () => {
    engineSaying([line({ failed: "The engine could not finish this work." })]);
    await expect(callEngine(null, "/say", {}, shape)).rejects.toBeInstanceOf(EngineFailed);
    engineSaying([line({ line: "one" })]);
    await expect(callEngine(null, "/say", {}, shape)).rejects.toThrow(
      "The engine stopped answering before it finished.",
    );
    engineSaying([], 401);
    await expect(callEngine(null, "/say", {}, shape)).rejects.toThrow("did not accept the key");
    engineSaying([], 500);
    await expect(callEngine(null, "/say", {}, shape)).rejects.toThrow("answered with 500");
  });

  it("takes an answer only if it has the shape it should have", async () => {
    engineSaying([line({ done: { answer: "x", more: "than was asked" } })]);
    await expect(callEngine(null, "/say", {}, shape)).rejects.toThrow();
    engineSaying([line({ done: { answer: 7 } })]);
    await expect(callEngine(null, "/say", {}, shape)).rejects.toThrow();
  });

  it("says so when the engine was stopped", async () => {
    engineSaying([line({ stopped: true })]);
    await expect(callEngine(null, "/say", {}, shape)).rejects.toBeInstanceOf(EngineStopped);
  });

  it("ends as soon as its work is no longer wanted, on a line or on a beat", async () => {
    const seen = engineSaying([
      line({ line: "Trying the edit at layer 10" }),
      line({ beat: true }),
      line({ beat: true }),
      line({ done: { answer: "too late" } }),
    ]);
    const wanted = [true, true, false];
    const asked = vi.fn(async () => wanted.shift() ?? false);
    await expect(
      callEngine(null, "/refusing/change", {}, shape, { stillWanted: asked }),
    ).rejects.toBeInstanceOf(EngineStopped);
    // It was asked at the line and at each beat, and the answer that came after was not
    // taken.
    expect(asked).toHaveBeenCalledTimes(3);
    // The call itself was ended, so that the engine learns that nobody waits any more.
    expect(seen[0]?.signal?.aborted).toBe(true);
  });

  it("goes on to its answer while its work is wanted", async () => {
    const seen = engineSaying([line({ beat: true }), line({ done: { answer: "Dodoma" } })]);
    expect(
      await callEngine(null, "/refusing/change", {}, shape, { stillWanted: () => true }),
    ).toEqual({
      answer: "Dodoma",
    });
    expect(seen[0]?.signal?.aborted).toBe(false);
  });

  it("ends when its caller ends it", async () => {
    const caller = new AbortController();
    const seen = engineSaying([line({ line: "one" }), line({ done: { answer: "late" } })]);
    await expect(
      callEngine(null, "/say", {}, shape, {
        signal: caller.signal,
        onLine: () => caller.abort(),
      }),
    ).rejects.toBeInstanceOf(EngineStopped);
    expect(seen[0]?.signal?.aborted).toBe(true);
  });
});
