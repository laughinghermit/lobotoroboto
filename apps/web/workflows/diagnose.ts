// The job that reads what a model knows.
//
// It asks the model every fact of the person's fact list, asks a second, other model for
// its opinion of the same sentences, writes down what both said, and traces where the
// worst of what the model is surely wrong about is recalled. It looks, and changes
// nothing: no weights, no fact, no history.
//
// It judges nothing either. What it writes down is what the models said. Whether an answer
// is true is decided in Convex, against the facts the person checked (graphs.ts).
//
// The steps are safe to run twice: a reading written a second time is one more reading of
// the same model, and only the newest counts. While the person's GPU comes up, the
// workflow waits for it its own way (until-up.ts).

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { type FileRecord, fetched, opinions, readings, traced } from "@lobotoroboto/tools";
import { convexAsServer } from "@/lib/server/as-server";
import {
  callEngine,
  callEngineOrStarting,
  EngineRefused,
  EngineStopped,
  isStarting,
  type Starting,
} from "@/lib/server/engine";
import { LOST, type Lost, letGo, lookingAs } from "@/lib/server/looking";
import { untilUp } from "./until-up";

export type Diagnose = {
  person: string;
  model: string;
  /** The name under which the model was taken for looking, before this job was started. */
  run: string;
  /** Whether the second model may be fetched if it is not on this computer yet. */
  second: boolean;
  /** How many of the worst contradicted edges to trace. */
  trace: number;
  sure?: number;
};

// The second model: of another family than the usual patient, small, under Apache-2.0,
// and named by one exact revision, so that it is the same model every time.
const SECOND = {
  repo: "Qwen/Qwen2.5-0.5B-Instruct",
  revision: "7ae557604adf67be50417f59c2c2f167def9a775",
};

const { tell, watching } = lookingAs("diagnose");

/** The model as the engine is told of it: its files, and what kept changes laid over them. */
type Patient = {
  repo: string;
  revision: string;
  files: FileRecord[];
  tensors: { name: string; sha256: string }[];
};
type Asked = { id: string; prompts: string[]; answer: string };
type Read = {
  fact: string;
  prompt: string;
  said: string;
  probability: number;
  expected_probability: number;
  rewordings: number;
  rewordings_agree: number;
  settles_after_layer: number;
};
type Worst = { fact: string; prompt: string; subject: string };
type Counts = { verified: number; contradicted: number; unknown: number; disputed: number };

/** Gathers what is to be asked. Nothing, if the model was meanwhile given to another job. */
async function begin(job: Diagnose): Promise<{ patient: Patient; facts: Asked[] } | Lost> {
  "use step";
  if (!(await tell(job, "Getting ready to read what the model knows"))) return LOST;
  const convex = await convexAsServer();
  const model = await convex.query(api.models.oneFor, {
    person: job.person,
    model: job.model as Id<"models">,
  });
  const facts = await convex.query(api.facts.listFor, { person: job.person });
  return {
    patient: {
      repo: model.repo,
      revision: model.revision,
      files: model.files,
      tensors: model.overlays,
    },
    facts: facts
      .filter((fact) => fact.asked.length > 0)
      .map((fact) => ({ id: fact.id, prompts: fact.asked, answer: fact.answer })),
  };
}

/**
 * Asks the second model for its opinion of each sentence. Nothing, if the second model is
 * not on this computer and may not be fetched: a graph is read without it then.
 */
async function secondOpinions(
  job: Diagnose,
  prompts: string[],
  starting: string | null,
): Promise<{ opinions: Record<string, string> } | null | Lost | Starting> {
  "use step";
  const doing = starting ?? "Asking a second model for its opinion";
  if (!(await tell(job, doing))) return LOST;
  try {
    const here = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/fetch",
      { ...SECOND, here_only: !job.second },
      fetched,
      watching(job, doing),
    );
    if (isStarting(here)) return here;
    const asked = await callEngine(
      { person: job.person, model: job.model },
      "/opinions",
      { model: { ...SECOND, files: here.files }, prompts },
      opinions,
      watching(job, doing),
    );
    return { opinions: asked.answers };
  } catch (error) {
    if (error instanceof EngineStopped) return LOST;
    // Not here, or not to be opened: an opinion that cannot be had is done without.
    if (error instanceof EngineRefused) return null;
    throw error;
  }
}

/** Asks the model every fact. */
async function readFacts(
  job: Diagnose,
  patient: Patient,
  facts: Asked[],
  starting: string | null,
): Promise<Read[] | Lost | Starting> {
  "use step";
  const doing = starting ?? "Asking the model what it knows";
  if (!(await tell(job, doing))) return LOST;
  try {
    const found = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/readings",
      { model: patient, facts },
      readings,
      watching(job, doing),
    );
    return isStarting(found) ? found : found.readings;
  } catch (error) {
    if (error instanceof EngineStopped) return LOST;
    throw error;
  }
}

/** Writes down what the models said. Convex holds each answer against the fact list. */
async function write(
  job: Diagnose,
  facts: Asked[],
  read: Read[],
  second: Record<string, string> | null,
): Promise<{ graph: string; worst: Worst[]; counts: Counts }> {
  "use step";
  const convex = await convexAsServer();
  const expected = new Map(facts.map((fact) => [fact.id, fact.answer]));
  const written = await convex.mutation(api.graphs.write, {
    person: job.person,
    model: job.model as Id<"models">,
    run: job.run,
    ...(job.sure === undefined ? {} : { sure: job.sure }),
    second: second === null ? null : SECOND.repo,
    readings: read.map((each) => ({
      fact: each.fact as Id<"facts">,
      prompt: each.prompt,
      said: each.said,
      probability: each.probability,
      expected: expected.get(each.fact) ?? "",
      expectedProbability: each.expected_probability,
      rewordings: each.rewordings,
      rewordingsAgree: each.rewordings_agree,
      secondOpinion: second?.[each.prompt] ?? null,
      settlesAfterLayer: each.settles_after_layer,
      livesIn: [],
    })),
  });
  return { graph: written.graph, worst: written.worst, counts: written.counts };
}

/** Traces where one fact is recalled, and writes the layers beside its reading. */
async function traceOne(
  job: Diagnose,
  patient: Patient,
  graph: string,
  worst: Worst,
  starting: string | null,
): Promise<"traced" | "left" | Lost | Starting> {
  "use step";
  const doing = starting ?? "Tracing where the model recalls what it is surely wrong about";
  if (!(await tell(job, doing))) return LOST;
  try {
    const found = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/trace",
      { model: patient, prompt: worst.prompt, subject: worst.subject },
      traced,
      watching(job, doing),
    );
    if (isStarting(found)) return found;
    const convex = await convexAsServer();
    await convex.mutation(api.graphs.traced, {
      person: job.person,
      graph: graph as Id<"graphs">,
      fact: worst.fact as Id<"facts">,
      livesIn: found.candidates,
    });
    return "traced";
  } catch (error) {
    if (error instanceof EngineStopped) return LOST;
    // A sentence that cannot be traced, such as one that names its subject twice, is left
    // untraced. The graph stands without it.
    if (error instanceof EngineRefused) return "left";
    throw error;
  }
}

/** Lets the model go, and says what became of the reading, in lobotoroboto's own words. */
async function finish(job: Diagnose, line: string): Promise<void> {
  "use step";
  await letGo(job, line);
}

export async function diagnose(job: Diagnose): Promise<void> {
  "use workflow";
  // A job that finds the model given to another job ends without a word: the other one
  // says what became of the reading.
  const begun = await begin(job);
  if (begun === LOST) return;
  try {
    if (begun.facts.length === 0) {
      await finish(job, "There is no fact on the list to ask the model about.");
      return;
    }
    const first = begun.facts.flatMap((fact) => (fact.prompts[0] ? [fact.prompts[0]] : []));
    const second = await untilUp((starting) => secondOpinions(job, first, starting));
    if (second === LOST) return;
    const read = await untilUp((starting) => readFacts(job, begun.patient, begun.facts, starting));
    if (read === LOST) return;
    const written = await write(job, begun.facts, read, second?.opinions ?? null);
    for (const worst of written.worst.slice(0, job.trace)) {
      const traced = await untilUp((starting) =>
        traceOne(job, begun.patient, written.graph, worst, starting),
      );
      if (traced === LOST) return;
    }
    const { verified, contradicted, disputed, unknown } = written.counts;
    await finish(
      job,
      `Read what the model knows about ${read.length} facts: ${verified} as your confirmed facts say, ${contradicted} against them, ${disputed} disputed, ${unknown} not settled.`,
    );
  } catch {
    await finish(job, "What the model knows could not be read. Nothing was changed.");
  }
}
