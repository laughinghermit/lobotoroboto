import { readFileSync } from "node:fs";
import { join } from "node:path";
import { getFunctionName } from "convex/server";
import { ConvexError } from "convex/values";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { PIECES, SHA256 } from "./engine-code.generated";
import {
  CUDA,
  cancelLeftJobs,
  EngineStarting,
  forgetOwed,
  IMAGE,
  jobFor,
  NoEngine,
  reach,
  stop,
  TORCH,
} from "./gpu";
import { HuggingFaceRefused, type JobAsked } from "./hugging-face";

vi.mock("./as-server", () => ({ convexAsServer: vi.fn() }));
vi.mock("./hugging-face", async (original) => ({
  ...(await original<typeof import("./hugging-face")>()),
  machines: vi.fn(async () => MACHINES),
  nameOf: vi.fn(async () => "ada-lovelace"),
  storageOf: vi.fn(async () => "ada-lovelace/lobotoroboto"),
  startJob: vi.fn(async () => JOB),
  stageOf: vi.fn(async () => "on its way"),
  finishedAtOf: vi.fn(async (): Promise<number | null> => null),
  stopJob: vi.fn(async () => undefined),
  deleteStorage: vi.fn(async () => undefined),
}));

const { convexAsServer } = await import("./as-server");
const huggingFace = await import("./hugging-face");

const MACHINES = [{ flavor: "t4-small", machine: "Nvidia T4", memory: 1, ram: 1, cents: 40 }];
const JOB = "6b06ee43b6a90bbe997d9672";
const WHO = { person: "ada", model: "model-1" };
const MODEL = { repo: "HuggingFaceTB/SmolLM2-360M-Instruct", revision: "a".repeat(40) };
// The engine's own folder, whose settings and lockfile the job is held against.
const ENGINE = join(import.meta.dirname, "..", "..", "..", "..", "engine");

/** An engine as the records hand it to the server's side. */
function engine(state: "claimed" | "starting" | "running") {
  return {
    id: "engine-1",
    state,
    flavor: "t4-small",
    machine: "Nvidia T4",
    price: "$0.40 an hour",
    key: "k".repeat(43),
    namespace: state === "claimed" ? null : "ada-lovelace",
    job: state === "claimed" ? null : JOB,
    idleFor: 300,
    atMostFor: 21_600,
    hosted: false,
  };
}

type Answers = Record<string, (args: Record<string, unknown>) => unknown>;

/** The records, answering each function by its name, and writing down what was asked. */
function records(answers: Answers) {
  const asked: [string, Record<string, unknown>][] = [];
  const call = async (reference: never, args: Record<string, unknown>) => {
    const name = getFunctionName(reference);
    asked.push([name, args]);
    const answer = answers[name];
    if (!answer) throw new Error(`The records were not expected to be asked ${name}.`);
    return answer(args);
  };
  vi.mocked(convexAsServer).mockResolvedValue({
    query: call,
    mutation: call,
    action: call,
  } as never);
  return asked;
}

const token = () => ({ token: "a-person's-token", until: null });

beforeEach(() => {
  vi.mocked(huggingFace.startJob).mockClear();
  vi.mocked(huggingFace.stopJob).mockReset().mockResolvedValue(undefined);
  vi.mocked(huggingFace.stageOf).mockReset().mockResolvedValue("on its way");
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("the job that runs a person's engine", () => {
  const job = jobFor(engine("claimed"), MODEL, "ada-lovelace/lobotoroboto");

  it("tells the engine whether it is the hosted service's, as the records say", () => {
    expect(job.environment.LOBOTOROBOTO_HOSTED).toBe("off");
    const hosted = jobFor({ ...engine("claimed"), hosted: true }, MODEL, "s");
    expect(hosted.environment.LOBOTOROBOTO_HOSTED).toBe("on");
  });

  it("is the machine the records chose, for as long as they said", () => {
    expect(job).toMatchObject({ flavor: "t4-small", atMostFor: 21_600, port: 8787 });
    // The official PyTorch image, named by its exact version and by its digest.
    expect(job.image).toBe(IMAGE);
    expect(job.image).toMatch(
      /^docker\.io\/pytorch\/pytorch:\d+\.\d+\.\d+-cuda\d+\.\d+-cudnn9-runtime@sha256:[0-9a-f]{64}$/,
    );
  });

  it("starts from the image of the PyTorch and the CUDA the engine is locked to", () => {
    const [, torch, cuda] = /pytorch:(\d+\.\d+\.\d+)-cuda(\d+\.\d+)-/.exec(IMAGE) ?? [];
    expect([torch, cuda]).toEqual([TORCH, CUDA]);
    // The engine pins PyTorch to one version, the same for a processor and for a GPU.
    const settings = readFileSync(join(ENGINE, "pyproject.toml"), "utf8");
    expect(settings).toContain(`gpu = ["torch==${torch}"]`);
    expect(settings).toContain(`cpu = ["torch==${torch}"]`);
    // The lockfile's GPU group brings the CUDA the image's PyTorch is built for.
    const lock = readFileSync(join(ENGINE, "uv.lock"), "utf8");
    const toolkit = /\[\[package\]\]\nname = "cuda-toolkit"\nversion = "(\d+)\.(\d+)\.\d+"/.exec(
      lock,
    );
    expect(toolkit && `${toolkit[1]}.${toolkit[2]}`).toBe(cuda);
    const gpuTorch =
      /\[\[package\]\]\nname = "torch"\nversion = "([^"]+)"\nsource = \{ registry = "https:\/\/pypi\.org\/simple" \}/.exec(
        lock,
      );
    expect(gpuTorch?.[1]).toBe(torch);
  });

  it("mounts the model at its exact revision and the storage", () => {
    expect(job.mounts).toEqual([
      {
        type: "model",
        source: MODEL.repo,
        mountPath: "/model",
        revision: MODEL.revision,
        readOnly: true,
      },
      { type: "bucket", source: "ada-lovelace/lobotoroboto", mountPath: "/store" },
    ]);
    expect(job.environment).toEqual({
      LOBOTOROBOTO_STORE: "file:///store",
      LOBOTOROBOTO_ENGINE_HOST: "0.0.0.0",
      LOBOTOROBOTO_ENGINE_PORT: "8787",
      LOBOTOROBOTO_MOUNTED: `${MODEL.repo}@${MODEL.revision}=/model`,
      // An idle engine ends itself when the records say.
      LOBOTOROBOTO_IDLE_EXIT: "300",
      LOBOTOROBOTO_HOSTED: "off",
    });
  });

  it("is handed the engine's code and its own key as secrets, and nothing of them in the open", () => {
    expect(job.secrets.LOBOTOROBOTO_ENGINE_KEY).toBe("k".repeat(43));
    const pieces = PIECES.map((_piece, at) => `LOBOTOROBOTO_CODE_${at + 1}`);
    expect(Object.keys(job.secrets).sort()).toEqual([...pieces, "LOBOTOROBOTO_ENGINE_KEY"].sort());
    expect(pieces.map((name) => job.secrets[name]).join("")).toBe(PIECES.join(""));
    const open = JSON.stringify([job.environment, job.command]);
    expect(open).not.toContain("k".repeat(43));
    expect(open).not.toContain(PIECES[0]?.slice(0, 40));
  });

  it("checks the code, installs it beside the image's PyTorch, and proves the fit before it starts", () => {
    const [shell, flag, script = ""] = job.command;
    expect([shell, flag]).toEqual(["bash", "-c"]);
    expect(script.startsWith("set -e -o pipefail; ")).toBe(true);
    const install = "uv pip install --system --break-system-packages --no-deps";
    const steps = [
      "base64 -d > /tmp/engine.tgz",
      `echo '${SHA256}  /tmp/engine.tgz' | sha256sum -c -`,
      "tar xzf /tmp/engine.tgz",
      // What PyTorch the image holds, before anything is installed.
      "python3 -I src/lobotoroboto_engine/fit.py before /tmp/torch.json",
      // Every other package as the lockfile holds it, and nothing resolved again.
      `${install} --require-hashes -r job-requirements.txt`,
      `${install} .`,
      // The same PyTorch, at the engine's version for the image's CUDA, seeing the GPU.
      "python3 -I -m lobotoroboto_engine.fit after /tmp/torch.json 2.15.0+cu132 --gpu",
      // The image's unused build tool goes before the packages are held against each other.
      "uv pip uninstall --system --break-system-packages spin || true",
      "uv pip check --system || {",
      "exec python3 -m lobotoroboto_engine",
    ];
    const order = steps.map((step) => script.indexOf(step));
    expect(order.every((at) => at >= 0)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
    // Nothing is synced or resolved, and PyTorch is never named to be installed.
    expect(script).not.toMatch(/uv sync|uv pip compile|pip install torch|--group gpu/);
    expect(script.split("; ").filter((step) => step.startsWith("uv pip install"))).toHaveLength(2);
    // A machine without a GPU is not asked to see one.
    const processor = jobFor({ ...engine("claimed"), flavor: "cpu-upgrade" }, MODEL, "s");
    expect(processor.command[2]).toContain("fit after /tmp/torch.json 2.15.0+cu132; ");
  });
});

describe("reaching a person's engine", () => {
  it("starts one where none runs and the records say so, and says that it is on its way", async () => {
    const asked = records({
      "engines:forModel": () => null,
      "engines:cancelsFor": () => [],
      "engines:claim": () => ({ is: "start", engine: engine("claimed") }),
      "huggingFace:tokenFor": token,
      "models:oneFor": () => MODEL,
      "engines:started": () => null,
    });
    const said = await reach(WHO).catch((error: unknown) => error);
    expect(said).toBeInstanceOf(EngineStarting);
    expect((said as EngineStarting).line).toBe(
      "A GPU is starting for this model: Nvidia T4. It stops by itself after five idle minutes. " +
        "Ask again in a minute or two.",
    );
    expect((said as EngineStarting).short).toBe("Starting a GPU: Nvidia T4");
    // A cancel still owed was tried first: it would count toward the one at a time.
    expect(asked[1]).toEqual(["engines:cancelsFor", { person: "ada" }]);
    // The records were handed what Hugging Face offers, and decided.
    expect(asked[2]).toEqual(["engines:claim", { ...WHO, machines: MACHINES }]);
    // The job was started as the person, in their own account, with the records' machine.
    const [withToken, namespace, job] = vi.mocked(huggingFace.startJob).mock.calls[0] ?? [];
    expect([withToken, namespace]).toEqual(["a-person's-token", "ada-lovelace"]);
    expect((job as JobAsked).flavor).toBe("t4-small");
    expect(asked.at(-1)).toEqual([
      "engines:started",
      { person: "ada", engine: "engine-1", namespace: "ada-lovelace", job: JOB },
    ]);
  });

  it("starts nothing where the records refuse it, and says why in their own sentence", async () => {
    // A GPU above the price under no cap, or a cap that is spent (2026-11-30): answered by
    // the records, never thrown, and said as they said it.
    const why =
      "This plan has spent its cap: $5.00 of $5.00. Nothing more is started under it. A new plan, with its own cap and the person's yes, goes on.";
    records({
      "engines:forModel": () => null,
      "engines:claim": () => ({ is: "asks", why }),
    });
    const said = await reach(WHO).catch((error: unknown) => error);
    expect(said).toBeInstanceOf(NoEngine);
    expect((said as NoEngine).reason).toBe(why);
    expect(huggingFace.startJob).not.toHaveBeenCalled();
  });

  it("says what the records refuse as they said it", async () => {
    records({
      "engines:forModel": () => null,
      "engines:claim": () => {
        throw new ConvexError("A GPU runs for you already, and one runs at a time.");
      },
    });
    await expect(reach(WHO)).rejects.toThrow("A GPU runs for you already, and one runs at a time.");
    await expect(reach(WHO)).rejects.toBeInstanceOf(NoEngine);
  });

  it("gives a GPU back to the records when it could not be started, with the reason", async () => {
    vi.mocked(huggingFace.startJob).mockRejectedValueOnce(
      new HuggingFaceRefused("Your Hugging Face account has no credit for a GPU."),
    );
    const asked = records({
      "engines:forModel": () => null,
      "engines:claim": () => ({ is: "start", engine: engine("claimed") }),
      "huggingFace:tokenFor": token,
      "models:oneFor": () => MODEL,
      "engines:ended": () => null,
    });
    const said = await reach(WHO).catch((error: unknown) => error);
    expect(said).toBeInstanceOf(NoEngine);
    expect((said as NoEngine).reason).toBe("Your Hugging Face account has no credit for a GPU.");
    // So that the next try is not told that one is on its way.
    expect(asked.at(-1)).toEqual([
      "engines:ended",
      {
        person: "ada",
        engine: "engine-1",
        why: "Your Hugging Face account has no credit for a GPU.",
      },
    ]);
  });

  it("says to sign in again when the person's sign-in has run out", async () => {
    records({
      "engines:forModel": () => engine("running"),
      "huggingFace:tokenFor": () => {
        throw new ConvexError("Your sign-in with Hugging Face has run out.");
      },
    });
    await expect(reach(WHO)).rejects.toThrow("Your sign-in with Hugging Face has run out.");
  });

  it("is told that one is on its way while somebody else starts it", async () => {
    records({ "engines:forModel": () => engine("claimed") });
    await expect(reach(WHO)).rejects.toBeInstanceOf(EngineStarting);
    expect(huggingFace.startJob).not.toHaveBeenCalled();
  });

  it("finds a running one, with the person's sign-in and the job's own key", async () => {
    const fetched = vi.fn();
    vi.stubGlobal("fetch", fetched);
    records({ "engines:forModel": () => engine("running"), "huggingFace:tokenFor": token });
    const place = await reach(WHO);
    expect(place.url).toBe(`https://${JOB}--8787.hf.jobs`);
    expect(place.headers).toEqual({
      authorization: "Bearer a-person's-token",
      "x-engine-key": "k".repeat(43),
    });
    // One that runs is not asked whether it is up: the call itself will tell.
    expect(fetched).not.toHaveBeenCalled();
  });

  it("takes a starting one for running once it answers, and not before", async () => {
    const up = vi.fn(async (_url: URL | string) => new Response("{}", { status: 503 }));
    vi.stubGlobal("fetch", up);
    const asked = records({
      "engines:forModel": () => engine("starting"),
      "huggingFace:tokenFor": token,
      "engines:answered": () => null,
      "removal:owedFor": () => [],
    });
    // Its packages are still being installed: Hugging Face says the job is on its way.
    await expect(reach(WHO)).rejects.toBeInstanceOf(EngineStarting);
    expect(String(up.mock.calls[0]?.[0])).toBe(`https://${JOB}--8787.hf.jobs/alive`);
    expect(asked.some(([name]) => name === "engines:answered")).toBe(false);

    up.mockResolvedValue(new Response('{"engine":"0.10.0"}', { status: 200 }));
    const place = await reach(WHO);
    expect(place.url).toBe(`https://${JOB}--8787.hf.jobs`);
    expect(asked.at(-2)).toEqual(["engines:answered", { person: "ada", engine: "engine-1" }]);
    // Once it answers, what removed models left in the person's storage is forgotten first.
    expect(asked.at(-1)).toEqual(["removal:owedFor", { person: "ada" }]);
  });

  it("writes down that a job is gone, and starts the next one at once", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(null, { status: 404 })),
    );
    vi.mocked(huggingFace.stageOf).mockResolvedValue("gone");
    let ended = false;
    const asked = records({
      "engines:forModel": () => (ended ? null : engine("starting")),
      "huggingFace:tokenFor": token,
      "engines:ended": () => {
        ended = true;
        return null;
      },
      "engines:claim": () => ({ is: "start", engine: { ...engine("claimed"), id: "engine-2" } }),
      "models:oneFor": () => MODEL,
      "engines:started": () => null,
    });
    await expect(reach(WHO)).rejects.toBeInstanceOf(EngineStarting);
    const names = asked.map(([name]) => name);
    expect(names).toContain("engines:ended");
    // Hugging Face said it is gone: nothing is left to cancel.
    expect(asked.find(([name]) => name === "engines:ended")?.[1]).toEqual({
      person: "ada",
      engine: "engine-1",
      why: "Its job on Hugging Face ended.",
      gone: true,
    });
    expect(asked.at(-1)?.[1]).toMatchObject({ engine: "engine-2", job: JOB });
    expect(huggingFace.startJob).toHaveBeenCalledTimes(1);
  });

  it("writes down when Hugging Face says a gone job finished, so what it spent ends there", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(null, { status: 404 })),
    );
    vi.mocked(huggingFace.stageOf).mockResolvedValue("gone");
    const finished = Date.parse("2026-11-30T12:30:00Z");
    vi.mocked(huggingFace.finishedAtOf).mockResolvedValueOnce(finished);
    let ended = false;
    const asked = records({
      "engines:forModel": () => (ended ? null : engine("starting")),
      "huggingFace:tokenFor": token,
      "engines:ended": () => {
        ended = true;
        return null;
      },
      "engines:claim": () => ({ is: "asks", why: "This model needs Nvidia A100." }),
    });
    await expect(reach(WHO)).rejects.toBeInstanceOf(NoEngine);
    expect(huggingFace.finishedAtOf).toHaveBeenCalledWith("a-person's-token", "ada-lovelace", JOB);
    expect(asked.find(([name]) => name === "engines:ended")?.[1]).toEqual({
      person: "ada",
      engine: "engine-1",
      why: "Its job on Hugging Face ended.",
      gone: true,
      at: finished,
    });
  });
});

describe("stopping a person's GPU", () => {
  const AT = { person: "ada", engine: "engine-1" };
  const WHERE = { job: JOB, namespace: "ada-lovelace" };

  it("cancels its job as the person, then writes down that it ended", async () => {
    const asked = records({
      "engines:jobOf": () => WHERE,
      "huggingFace:tokenFor": token,
      "engines:stopFor": () => WHERE,
    });
    expect(await stop("ada", "engine-1")).toEqual({ stopped: true });
    expect(vi.mocked(huggingFace.stopJob).mock.calls).toEqual([
      ["a-person's-token", "ada-lovelace", JOB],
    ]);
    expect(asked.map(([name]) => name)).toEqual([
      "engines:jobOf",
      "huggingFace:tokenFor",
      "engines:stopFor",
    ]);
    expect(asked.at(-1)).toEqual(["engines:stopFor", AT]);
  });

  it("writes it down at once where no job was started yet", async () => {
    const asked = records({
      "engines:jobOf": () => ({ job: null, namespace: null }),
      "engines:stopFor": () => null,
    });
    expect(await stop("ada", "engine-1")).toEqual({ stopped: true });
    expect(huggingFace.stopJob).not.toHaveBeenCalled();
    expect(asked.at(-1)).toEqual(["engines:stopFor", AT]);
  });

  it("says so where none runs", async () => {
    const asked = records({ "engines:jobOf": () => null });
    expect(await stop("ada", "engine-1")).toEqual({
      stopped: false,
      why: "This GPU is not running.",
    });
    expect(asked.map(([name]) => name)).toEqual(["engines:jobOf"]);
  });

  it("where the cancel fails, ends it only once Hugging Face says the job is gone", async () => {
    vi.mocked(huggingFace.stopJob).mockRejectedValue(
      new HuggingFaceRefused("Hugging Face is busy right now. Ask again in a minute."),
    );
    vi.mocked(huggingFace.stageOf).mockResolvedValueOnce("running");
    const asked = records({
      "engines:jobOf": () => WHERE,
      "huggingFace:tokenFor": token,
      "engines:stopFor": () => WHERE,
    });
    expect(await stop("ada", "engine-1")).toEqual({
      stopped: false,
      why: "Hugging Face is busy right now. Ask again in a minute.",
    });
    expect(asked.map(([name]) => name)).not.toContain("engines:stopFor");

    vi.mocked(huggingFace.stageOf).mockResolvedValueOnce("gone");
    expect(await stop("ada", "engine-1")).toEqual({ stopped: true });
    expect(asked.at(-1)).toEqual(["engines:stopFor", AT]);
  });

  it("says what the records refuse, such as another person's GPU", async () => {
    records({
      "engines:jobOf": () => {
        throw new ConvexError("That GPU is not here.");
      },
    });
    expect(await stop("bob", "engine-1")).toEqual({
      stopped: false,
      why: "That GPU is not here.",
    });
    expect(huggingFace.stopJob).not.toHaveBeenCalled();
  });

  it("cancels at once the job of a GPU that gave its place to one started under a cap", async () => {
    // The records ended it in the claim, and wrote its job down (2026-11-30).
    const replaced = { id: "cancel-1", job: "0123456789ab", namespace: "ada-lovelace" };
    let claimed = false;
    const asked = records({
      "engines:forModel": () => null,
      "engines:cancelsFor": () => (claimed ? [replaced] : []),
      "engines:claim": () => {
        claimed = true;
        return { is: "start", engine: engine("claimed") };
      },
      "engines:cancelledFor": () => null,
      "huggingFace:tokenFor": token,
      "models:oneFor": () => MODEL,
      "engines:started": () => null,
    });
    await expect(reach(WHO)).rejects.toBeInstanceOf(EngineStarting);
    const names = asked.map(([name]) => name);
    expect(names.indexOf("engines:claim")).toBeLessThan(names.indexOf("engines:cancelledFor"));
    expect(names.indexOf("engines:cancelledFor")).toBeLessThan(names.indexOf("engines:started"));
    expect(vi.mocked(huggingFace.stopJob).mock.calls).toEqual([
      ["a-person's-token", "ada-lovelace", "0123456789ab"],
    ]);
    expect(huggingFace.startJob).toHaveBeenCalledTimes(1);
  });

  it("cancels a job that was started for a GPU the records no longer wait for", async () => {
    records({
      "engines:forModel": () => null,
      "engines:claim": () => ({ is: "start", engine: engine("claimed") }),
      "huggingFace:tokenFor": token,
      "models:oneFor": () => MODEL,
      "engines:started": () => {
        throw new ConvexError("This GPU was not waiting to be started.");
      },
      "engines:ended": () => null,
    });
    await expect(reach(WHO)).rejects.toThrow("This GPU was not waiting to be started.");
    expect(vi.mocked(huggingFace.stopJob).mock.calls).toEqual([
      ["a-person's-token", "ada-lovelace", JOB],
    ]);
  });

  it("writes the job down to be cancelled where that cancel fails, so that it is tried again", async () => {
    vi.mocked(huggingFace.stopJob).mockRejectedValue(new HuggingFaceRefused("Busy."));
    const asked = records({
      "engines:forModel": () => null,
      "engines:cancelsFor": () => [],
      "engines:claim": () => ({ is: "start", engine: engine("claimed") }),
      "huggingFace:tokenFor": token,
      "models:oneFor": () => MODEL,
      "engines:started": () => {
        throw new ConvexError("This GPU was not waiting to be started.");
      },
      "engines:oweCancel": () => null,
      "engines:ended": () => null,
    });
    await expect(reach(WHO)).rejects.toThrow("This GPU was not waiting to be started.");
    expect(asked.find(([name]) => name === "engines:oweCancel")).toEqual([
      "engines:oweCancel",
      { person: "ada", engine: "engine-1", namespace: "ada-lovelace", job: JOB },
    ]);
  });
});

describe("cancelling the jobs a yes left behind", () => {
  const ONE = { id: "cancel-1", job: JOB, namespace: "ada-lovelace" };
  const TWO = { id: "cancel-2", job: "0123456789ab", namespace: "ada-lovelace" };

  it("cancels each job the records name, as the person, and writes each down as done", async () => {
    const asked = records({
      "engines:cancelsFor": () => [ONE, TWO],
      "huggingFace:tokenFor": token,
      "engines:cancelledFor": () => null,
    });
    expect(await cancelLeftJobs("ada")).toEqual({ cancelled: 2, left: 0 });
    expect(vi.mocked(huggingFace.stopJob).mock.calls).toEqual([
      ["a-person's-token", "ada-lovelace", JOB],
      ["a-person's-token", "ada-lovelace", "0123456789ab"],
    ]);
    expect(asked.filter(([name]) => name === "engines:cancelledFor")).toEqual([
      ["engines:cancelledFor", { person: "ada", cancel: "cancel-1" }],
      ["engines:cancelledFor", { person: "ada", cancel: "cancel-2" }],
    ]);
  });

  it("does nothing, and asks for no sign-in, where nothing is left to cancel", async () => {
    const asked = records({ "engines:cancelsFor": () => [] });
    expect(await cancelLeftJobs("ada")).toEqual({ cancelled: 0, left: 0 });
    expect(asked.map(([name]) => name)).toEqual(["engines:cancelsFor"]);
    expect(huggingFace.stopJob).not.toHaveBeenCalled();
  });

  it("keeps a job named whose cancel failed while it still runs, and counts one that is gone as done", async () => {
    vi.mocked(huggingFace.stopJob).mockRejectedValue(
      new HuggingFaceRefused("Hugging Face is down."),
    );
    vi.mocked(huggingFace.stageOf).mockImplementation(async (_token, _namespace, job) =>
      job === JOB ? "gone" : "running",
    );
    const asked = records({
      "engines:cancelsFor": () => [ONE, TWO],
      "huggingFace:tokenFor": token,
      "engines:cancelledFor": () => null,
    });
    expect(await cancelLeftJobs("ada")).toEqual({
      cancelled: 1,
      left: 1,
      why: "Hugging Face is down.",
      // Trying again in a little while may mend it.
      again: true,
    });
    expect(asked.filter(([name]) => name === "engines:cancelledFor")).toEqual([
      ["engines:cancelledFor", { person: "ada", cancel: "cancel-1" }],
    ]);
  });

  it("asks Hugging Face nothing once the time to do it as the person ran out", async () => {
    const asked = records({ "engines:cancelsFor": () => [ONE, TWO] });
    expect(await cancelLeftJobs("ada", Date.now() - 1)).toEqual({
      cancelled: 0,
      left: 2,
      why: "The time to do it as you ran out.",
    });
    // Both stay named in the records, and no sign-in was asked for.
    expect(asked.map(([name]) => name)).toEqual(["engines:cancelsFor"]);
    expect(huggingFace.stopJob).not.toHaveBeenCalled();
  });

  it("says to sign in again where the person's sign-in has run out, and cancels nothing", async () => {
    records({
      "engines:cancelsFor": () => [ONE],
      "huggingFace:tokenFor": () => {
        throw new ConvexError("Your sign-in with Hugging Face has run out.");
      },
    });
    expect(await cancelLeftJobs("ada")).toEqual({
      cancelled: 0,
      left: 1,
      why: "Your sign-in with Hugging Face has run out.",
    });
    expect(huggingFace.stopJob).not.toHaveBeenCalled();
  });
});

describe("forgetting what removed models left in the engine's store", () => {
  const ROW = {
    id: "owed-1",
    originals: [MODEL],
    tensors: ["2".repeat(64)],
    adapters: [],
    optimizers: [],
    all: false,
  };

  /** An engine that forgets what it is asked, and says how many of each. */
  function anEngineThatForgets() {
    const seen: { url: string; body: unknown; headers: Headers }[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: URL | string, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown[]>;
        seen.push({ url: String(url), body, headers: new Headers(init?.headers) });
        const count = (kind: string) => body[kind]?.length ?? 0;
        const done = {
          forgotten: {
            originals: count("originals"),
            tensors: count("tensors"),
            adapters: count("adapters"),
            optimizers: count("optimizers"),
          },
        };
        return new Response(
          `${JSON.stringify({ line: "Forgetting" })}\n${JSON.stringify({ done })}\n`,
        );
      }),
    );
    return seen;
  }

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("on a computer's own engine, asks it at once, and writes off each row it forgot", async () => {
    vi.stubEnv("NEXT_PUBLIC_ENGINE_ON", "");
    vi.stubEnv("ENGINE_URL", "http://127.0.0.1:8787");
    vi.stubEnv("ENGINE_KEY", "k".repeat(40));
    const seen = anEngineThatForgets();
    const asked = records({
      "removal:owedFor": () => [ROW],
      "models:filesInUse": () => false,
      "removal:forgotten": () => null,
    });
    expect(await forgetOwed("ada")).toEqual({ forgotten: 1, left: 0 });
    expect(seen).toHaveLength(1);
    expect(seen[0]?.url).toBe("http://127.0.0.1:8787/forget");
    expect(seen[0]?.headers.get("x-engine-key")).toBe("k".repeat(40));
    expect(seen[0]?.body).toEqual({
      originals: [MODEL],
      tensors: ["2".repeat(64)],
      adapters: [],
      optimizers: [],
    });
    // The records were asked again whether anyone's model is made of the files.
    expect(asked.map(([name]) => name)).toEqual([
      "removal:owedFor",
      "models:filesInUse",
      "removal:forgotten",
    ]);
    expect(asked.at(-1)).toEqual(["removal:forgotten", { person: "ada", ids: ["owed-1"] }]);
  });

  it("leaves a model's own files that someone's model is made of again, and cuts long lists", async () => {
    vi.stubEnv("NEXT_PUBLIC_ENGINE_ON", "");
    vi.stubEnv("ENGINE_URL", "http://127.0.0.1:8787");
    vi.stubEnv("ENGINE_KEY", "k".repeat(40));
    const seen = anEngineThatForgets();
    const many = Array.from({ length: 2500 }, (_, at) => at.toString(16).padStart(64, "0"));
    records({
      "removal:owedFor": () => [{ ...ROW, tensors: many }],
      "models:filesInUse": () => true,
      "removal:forgotten": () => null,
    });
    expect(await forgetOwed("ada")).toEqual({ forgotten: 1, left: 0 });
    expect(seen.map((each) => (each.body as { tensors: string[] }).tensors.length)).toEqual([
      2000, 500,
    ]);
    expect(
      seen.every((each) => (each.body as { originals: unknown[] }).originals.length === 0),
    ).toBe(true);
  });

  it("where the engine is a job, starts no GPU for it: it waits for one that answers", async () => {
    vi.stubEnv("NEXT_PUBLIC_ENGINE_ON", "huggingface");
    const seen = anEngineThatForgets();
    const asked = records({
      "removal:owedFor": () => [ROW],
      "engines:answeringFor": () => [],
    });
    const said = await forgetOwed("ada");
    expect(said).toMatchObject({ forgotten: 0, left: 1 });
    expect(seen).toEqual([]);
    expect(asked.map(([name]) => name)).not.toContain("engines:claim");
    expect(huggingFace.startJob).not.toHaveBeenCalled();
  });

  it("where the engine is a job, asks one of the person's that answers, as the person", async () => {
    vi.stubEnv("NEXT_PUBLIC_ENGINE_ON", "huggingface");
    const seen = anEngineThatForgets();
    records({
      "removal:owedFor": () => [ROW],
      "engines:answeringFor": () => [engine("running")],
      "huggingFace:tokenFor": token,
      "models:filesInUse": () => false,
      "removal:forgotten": () => null,
    });
    expect(await forgetOwed("ada")).toEqual({ forgotten: 1, left: 0 });
    expect(seen[0]?.url).toBe(`https://${JOB}--8787.hf.jobs/forget`);
    expect(seen[0]?.headers.get("authorization")).toBe("Bearer a-person's-token");
  });

  it("where the engine is a job and the account is deleted, deletes the person's whole storage", async () => {
    vi.stubEnv("NEXT_PUBLIC_ENGINE_ON", "huggingface");
    const seen = anEngineThatForgets();
    const asked = records({
      "removal:owedFor": () => [{ ...ROW, all: true }, ROW],
      "huggingFace:tokenFor": token,
      "removal:forgotten": () => null,
    });
    expect(await forgetOwed("ada")).toEqual({ forgotten: 2, left: 0 });
    expect(vi.mocked(huggingFace.deleteStorage).mock.calls).toEqual([
      ["a-person's-token", "ada-lovelace"],
    ]);
    expect(seen).toEqual([]);
    expect(asked.at(-1)).toEqual([
      "removal:forgotten",
      { person: "ada", ids: ["owed-1", "owed-1"] },
    ]);
  });
});
