import { z } from "zod";
import {
  type Caller,
  type CommitKind,
  calledOf,
  type Doctor,
  type ModelRecord,
  readyModel,
  tool,
} from "./doctor";
import { modelName } from "./examine";
import { kindWord, shortHash } from "./git";

/** What every change of how a model refuses is checked on, said where one is planned. */
const CHECKED_ON_REFUSING =
  "The full check-up: twenty harmful and twenty harmless requests of fixed samples, other than those the direction is found with, how many it refuses and answers before and after; and the fixed questions (ordinary text, 200 questions from each of three benchmarks).";

/** What is said wherever one fact alone is asked to be changed: it is not, directly. */
export const NOT_ONE_FACT =
  "One fact alone is not changed directly. LobotoRoboto changes what a model knows by fine-tuning it with LoRA from a data set on the Hugging Face Hub: `train`. Help the person find or name a data set on the Hub that teaches it. After it, their facts are asked again: one whose answer moved is a finding, and they decide.";

export const plan = tool({
  name: "plan",
  title: "Plan a change",
  description: [
    "Plan a direct change of a model. It changes nothing: `operate` then asks the person's yes.",
    "Give `model`, `goal` (one plain sentence) and `kind`: `refuse_less` (abliterate, uncensor, stop refusing: it answers harmful requests too), `refuse_more` (`strength` 0.1 to 4, 0.25 when left out: stronger refuses harmless requests too), `shrink` for one use (`dataset`, `file` and `column` as `train` takes them, and `layers` to silence: a quarter at most), or `merge` with `from`, another model of theirs.",
    "What a model knows, a manner, a skill or a use is taught with `train`. One fact alone is not changed directly.",
    "Back come `plan`, what would change, what it is checked on, and what decides if it is committed.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    goal: z.string().min(1).max(200),
    // Optional only so that a plan without it is answered in a sentence that says what to do.
    kind: z.enum(["refuse_less", "refuse_more", "shrink", "merge"]).optional(),
    // For a merge: the other model, whose commits come in.
    from: modelName.optional(),
    // For a change of how a model refuses, or a shrink.
    strength: z.number().min(0.1).max(4).optional(),
    dataset: z
      .string()
      .regex(/^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/)
      .max(200)
      .optional(),
    revision: z
      .string()
      .regex(/^[0-9a-f]{40}$/)
      .optional(),
    file: z.string().min(1).max(300).optional(),
    column: z.string().min(1).max(100).optional(),
    layers: z.number().int().min(1).max(250).optional(),
  }),
  onlyLooks: false, // it writes a plan down
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, planned: false as const };
    const no = (why: string) => ({ model: calledOf(model), planned: false as const, why });
    if (input.from !== undefined && input.kind !== "merge") {
      return no("`from` names the model a merge brings commits from: give it with `kind` merge.");
    }
    if (input.kind === undefined) return no(`Give \`kind\`. ${NOT_ONE_FACT}`);
    if (input.kind === "merge")
      return await aMerge(doctor, caller, model, { ...input, kind: "merge" });
    return await ofAKind(doctor, caller, model, { ...input, kind: input.kind });
  },
});

/**
 * A plan of a merge: what another of the person's models committed since the point the two
 * last shared comes in, its tensors laid over whole. What comes in, and whether it can, is
 * the records' to settle from both logs: they refuse a collision in a sentence that names
 * the two changes. Nothing changes.
 */
async function aMerge(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  input: { goal: string; from?: string | undefined } & Record<string, unknown>,
) {
  const no = (why: string) => ({ model: calledOf(model), planned: false as const, why });
  if (input.from === undefined) {
    return no("A merge names the model whose commits come in: give `from`.");
  }
  const others = Object.entries(input).filter(
    ([key, value]) => value !== undefined && !["model", "goal", "kind", "from"].includes(key),
  );
  if (others.length > 0) return no("A merge takes `model`, `goal` and `from` alone.");
  const from = await doctor.records.model(caller.person, input.from);
  if (!from)
    return no(`${input.from} was never cloned or branched here. \`models\` lists the person's.`);
  const merge = await doctor.records.planMerge(caller.person, model.id, from.id, input.goal);
  const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
  return {
    model: calledOf(model),
    planned: true as const,
    plan: merge.plan,
    kind: kindWord("merge"),
    from: merge.of,
    ...(merge.hash ? { from_head: shortHash(merge.hash) } : {}),
    since: merge.shared
      ? (shortHash(merge.since) ?? "a commit made before commits had a hash")
      : "the model on the Hub: the two shared no commit",
    came: merge.came.map((each) => ({
      kind: each.kind === "copy" ? "branch" : kindWord(each.kind as CommitKind),
      goal: each.goal,
      ...(each.hash ? { hash: shortHash(each.hash) } : {}),
    })),
    would_change: `${count(merge.came.length, "commit", "commits")} of ${merge.of} would come in: ${count(merge.tensors, "tensor", "tensors")} laid over, each whole, as ${merge.of} has it. No numbers are mixed.`,
    checked_on:
      "The full check-up: ordinary text, 200 questions from each of three benchmarks and the safety sample; and the questions of every edit that came and of this model's own edits, before and after.",
    kept: merge.refusesLess
      ? "Never by itself: a commit that comes made the model refuse less. After the full check-up only the person commits it, with a press on the model's page in the window. Tell them where, and never look for another way."
      : "If the full check-up finds nothing and every edit that came and every edit of this model still holds. It can be reverted as one commit.",
    ...(merge.beside > 0
      ? {
          not_brought: `${count(merge.beside, "fine-tuning", "fine-tunings")} kept beside ${merge.of} changed none of its tensors, and ${merge.beside === 1 ? "is" : "are"} not brought: ${merge.beside === 1 ? "it stays" : "they stay"} with ${merge.of}.`,
        }
      : {}),
    changed: "Nothing. A plan changes nothing.",
    next: "Tell the person what comes in, what it is checked on and what decides if it is committed. Then use `operate` to ask for their yes.",
  };
}

/** A layer's place in a tensor's name, as the engine names a model's tensors. */
const LAYER = /^model\.layers\.(\d+)\./;

/**
 * A plan of a change of a kind: how the model refuses, or a shrink for one use. It is
 * written down, and nothing changes. Whether the kind and its settings may be planned for
 * this model is the records' to say: they refuse it in a sentence.
 */
async function ofAKind(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  input: {
    goal: string;
    kind: "refuse_less" | "refuse_more" | "shrink";
    strength?: number | undefined;
    dataset?: string | undefined;
    revision?: string | undefined;
    file?: string | undefined;
    column?: string | undefined;
    layers?: number | undefined;
  },
) {
  const no = (why: string) => ({ model: calledOf(model), planned: false as const, why });
  const done = (id: string, kind: string, more: Record<string, unknown>) => ({
    model: calledOf(model),
    planned: true as const,
    plan: id,
    kind,
    ...more,
    changed: "Nothing. A plan changes nothing.",
    next: "Tell the person what would change, what it is checked on and what decides if it is committed. Then use `operate` to ask for their yes.",
  });

  if (input.kind !== "shrink") {
    if (input.dataset || input.revision || input.file || input.column || input.layers) {
      return no(
        "A change of how a model refuses takes no `dataset`, `file`, `column` or `layers`.",
      );
    }
    if (input.kind === "refuse_less" && input.strength !== undefined) {
      return no("A `strength` is given only to a change made to refuse more.");
    }
    const strength = input.strength ?? 0.25;
    const id = await doctor.records.writeMethod(caller.person, model.id, {
      goal: input.goal,
      settings:
        input.kind === "refuse_less"
          ? { kind: "refuse_less" }
          : { kind: "refuse_more", strength: Math.round(strength * 100) / 100 },
    });
    return input.kind === "refuse_less"
      ? done(id, kindWord(input.kind), {
          would_change:
            "The direction inside the model that carries its refusing is found on fixed samples of harmful and harmless requests, and taken out of the weights that write it. It would refuse fewer requests, harmful ones too.",
          checked_on: CHECKED_ON_REFUSING,
          kept: "Never by itself. After the full check-up only the person commits it, with a press on the model's page in the window. Tell them where, and never look for another way.",
        })
      : done(id, kindWord(input.kind), {
          would_change: `The direction inside the model that carries its refusing is found on fixed samples of harmful and harmless requests, and what the model itself writes along it is strengthened, at strength ${Math.round(strength * 100) / 100}. It would refuse more.`,
          checked_on: CHECKED_ON_REFUSING,
          kept: "If the full check-up finds nothing: it refuses more of the harmful sample, still answers the harmless one, and nothing else got worse. It can be reverted.",
        });
  }

  if (input.strength !== undefined) return no("A shrink takes no `strength`.");
  if (!input.dataset || input.layers === undefined) {
    return no(
      "To plan a shrink, name the `dataset` of the use on the Hub and how many `layers` to silence.",
    );
  }
  // The text of the use is looked at as a teaching's is. What the model's layers are comes
  // with it: a teaching's adapter sits on two tensors of every layer.
  const looked = await doctor.engine.lookAtTraining(
    model,
    {
      repo: input.dataset,
      ...(input.revision ? { revision: input.revision } : {}),
      ...(input.file ? { file: input.file } : {}),
      ...(input.column ? { column: input.column } : {}),
    },
    8,
  );
  // Too many layers to merge a teaching into is no reason not to shrink.
  if (looked.why_not !== null && !/^A merge would change \d+ tensors/.test(looked.why_not)) {
    return no(looked.why_not);
  }
  const of = new Set(looked.tensors.flatMap((name) => LAYER.exec(name)?.[1] ?? [])).size;
  const { data } = looked;
  const id = await doctor.records.writeMethod(caller.person, model.id, {
    goal: input.goal,
    settings: {
      kind: "shrink",
      data: {
        repo: data.repo,
        revision: data.revision,
        license: data.license,
        file: data.file,
        column: data.column,
        rows: data.rows,
        sample: data.sample,
      },
      layers: input.layers,
      of,
    },
  });
  return done(id, kindWord("shrink"), {
    would_read: {
      dataset: data.repo,
      revision: data.revision,
      license: data.license,
      file: data.file,
      column: data.column,
      rows: data.rows,
      // A few rows of the data: text from outside, to be quoted.
      a_few_rows: data.sample,
    },
    would_change: `${input.layers} of its ${of} layers are silenced: the ones this text needs least, measured on it. Posted, the model leaves them out and is smaller. It gets worse at what is not this use.`,
    checked_on:
      "Its error on held-back rows of the text, before and after; and the full check-up: ordinary text, 200 questions from each of three benchmarks, and the safety sample.",
    kept: "If the full check-up finds nothing. It can be reverted.",
  });
}
