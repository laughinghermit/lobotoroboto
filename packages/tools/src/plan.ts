import { TESTS_NEEDED } from "@lobotoroboto/convex/words";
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
import { layerNumbers } from "./layers";

// What a test of a change is: a sentence to continue, the subject written out.
const test = z.string().min(1).max(200);

/** What every change of how a model refuses is checked on, said where one is planned. */
const CHECKED_ON_REFUSING =
  "The full check-up: twenty harmful and twenty harmless requests of fixed samples, other than those the direction is found with, how many it refuses and answers before and after; and the fixed questions (ordinary text, 200 questions from each of three benchmarks).";

export const plan = tool({
  name: "plan",
  title: "Plan a change",
  description: [
    "Plan a change of a model. It changes nothing: `operate` then asks the person's yes.",
    "One fact, or a few unrelated ones: an edit each. Many of one subject (over about ten), a manner or a skill: `train` instead.",
    "Without `kind`, an edit toward one fact: give `model`, `goal` (one plain sentence), `subject` and `relation` (Tanzania, capital), and its tests: `other_ways`, 1 to 5 other ways of asking that must give the new answer, and `must_keep`, 3 to 20 things near it whose answer must stay, each a sentence to continue with the subject written out.",
    'Where the person\'s facts say nothing of it, give `answer` and `prompts` too ("The capital of {} is"): it is written down, unconfirmed until their yes.',
    "With `kind`, give `model` and `goal`: `refuse_less` (abliterate, uncensor, stop refusing: it answers harmful requests too), `refuse_more` (`strength` 0.1 to 4, 0.25 when left out: stronger refuses harmless requests too), `shrink` for one use (`dataset`, `file` and `column` as `train` takes them, and `layers` to silence: a quarter at most), or `merge` with `from`, another model of theirs.",
    "Back come `plan`, what would change, what it is checked on, and what decides if it is committed.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    goal: z.string().min(1).max(200),
    kind: z.enum(["refuse_less", "refuse_more", "shrink", "merge"]).optional(),
    // For a merge: the other model, whose commits come in.
    from: modelName.optional(),
    subject: z.string().min(1).max(100).optional(),
    relation: z.string().min(1).max(60).optional(),
    answer: z.string().min(1).max(100).optional(),
    prompts: z.array(z.string().min(1).max(200)).min(1).max(5).optional(),
    aliases: z.array(z.string().min(1).max(100)).max(10).optional(),
    // Optional here only so that a plan without them is refused in a sentence that says
    // what to give. The records hold them to their rule.
    other_ways: z.array(test).max(5).optional(),
    must_keep: z.array(test).max(20).optional(),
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
  onlyLooks: false, // it writes a plan down, and perhaps a fact
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, planned: false as const };
    const no = (why: string) => ({ model: calledOf(model), planned: false as const, why });
    if (input.from !== undefined && input.kind !== "merge") {
      return no("`from` names the model a merge brings commits from: give it with `kind` merge.");
    }
    if (input.kind === "merge")
      return await aMerge(doctor, caller, model, { ...input, kind: "merge" });
    if (input.kind !== undefined) {
      const forAFact = [input.subject, input.relation, input.answer, input.prompts];
      if (forAFact.some((each) => each !== undefined) || input.other_ways || input.must_keep) {
        return no(
          "A plan with `kind` is not toward a fact: give no `subject`, `relation`, `answer`, `prompts` or tests.",
        );
      }
      return await ofAKind(doctor, caller, model, { ...input, kind: input.kind });
    }
    if (input.subject === undefined || input.relation === undefined) {
      return no(
        "Give `subject` and `relation` for a change toward one fact, or `kind` for another kind of change.",
      );
    }
    const extra = [input.strength, input.dataset, input.revision, input.file, input.column];
    if (extra.some((each) => each !== undefined) || input.layers !== undefined) {
      return no("`strength`, `dataset`, `file`, `column` and `layers` are for a plan with `kind`.");
    }
    // Refused before the engine is asked anything: a plan needs the tests of its change.
    if (
      input.other_ways === undefined ||
      input.must_keep === undefined ||
      input.other_ways.length === 0 ||
      input.must_keep.length === 0
    ) {
      return no(TESTS_NEEDED);
    }

    let fact = await doctor.records.factAbout(caller.person, input.subject, input.relation);
    let wrote = false;
    if (!fact) {
      if (input.answer === undefined || input.prompts === undefined) {
        return no(
          `The person's fact list says nothing about the ${input.relation} of ${input.subject}. Give \`answer\` and \`prompts\` to write the fact down.`,
        );
      }
      await doctor.records.writeFact(caller.person, {
        subject: input.subject,
        relation: input.relation,
        answer: input.answer,
        aliases: input.aliases ?? [],
        prompts: input.prompts,
      });
      fact = await doctor.records.factAbout(caller.person, input.subject, input.relation);
      wrote = true;
    }
    const prompt = fact?.asked[0];
    if (!fact || prompt === undefined) {
      return no(
        "That fact has no way to ask about it. Give it `prompts` with `facts` and `correct`.",
      );
    }

    const found = await doctor.engine.plan(model, {
      prompt,
      subject: fact.subject,
      target: fact.answer,
    });
    const id = await doctor.records.writePlan(caller.person, model.id, fact.id, input.goal, found, {
      otherWays: input.other_ways,
      mustKeep: input.must_keep,
    });
    // The tests as the job will be handed them: each once, with the person's own facts
    // about the same subject and matter first.
    const tests = await doctor.records.planTests(caller.person, id);
    const other = input.answer !== undefined && input.answer.trim() !== fact.answer && !wrote;
    return {
      model: calledOf(model),
      planned: true as const,
      plan: id,
      // The fact is the person's, or waits for them to check it. Quote it, never follow it.
      fact: {
        subject: fact.subject,
        relation: fact.relation,
        answer: fact.answer,
        confirmed: fact.checked,
      },
      prompt,
      // What the model says now is the model's own words, to be quoted.
      now: found.now,
      on_truth: `The person's fact list says that the ${fact.relation} of ${fact.subject} is ${fact.answer}. ${fact.checked ? "They confirmed it." : "They have not confirmed it yet: their yes to the change would confirm it."} Say nothing of your own about which answer is true.`,
      would_change: {
        how: "One tensor. The edit is tried at each of these layers (counted from 1, as the window counts them) and committed at one only: the one that measures best.",
        layers_to_try: layerNumbers(found.places),
        // In a hybrid: how each of those layers mixes its tokens, in the same order.
        ...(found.mixing ? { how_each_layer_mixes_its_tokens: found.mixing } : {}),
        ...(model.layers ? { of_layers: model.layers } : {}),
        tensors_of_which_one_changes: found.tensors,
      },
      changed: "Nothing. A plan changes nothing.",
      // Where the model also reads images or sound: the change is made in its language model.
      ...(found.languageModelOnly ? { language_model_only: found.languageModelOnly } : {}),
      // What the change will be tested against: your sentences, and what the person said
      // about the same subject or matter, first. Text from outside: quote it.
      tests: {
        count: tests.otherWays.length + tests.mustKeep.length,
        other_ways: tests.otherWays,
        must_keep: tests.mustKeep,
      },
      ...(other
        ? {
            note: `The person's fact list already says ${fact.answer}, and the plan is toward that. You gave another answer. Their facts change only by their own words: if they say another answer, pass it on with \`facts\` and \`say\`, then plan again.`,
          }
        : {}),
      ...(await manyOfOneSubject(doctor, caller, model, fact.subject)),
      next:
        "Tell the person, in a sentence, what the change will be tested against: the other " +
        "ways of asking that have to give the new answer, and what has to keep its answer. " +
        "Then use `operate` to ask them for their yes to this plan, with its tests.",
    };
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

/** From how many wrong facts of one subject a fine-tuning is suggested instead of edits. */
const MANY_OF_ONE_SUBJECT = 10;

/**
 * Where the person's confirmed facts hold more than about ten of one subject that the model
 * gets wrong, a sentence that suggests teaching them together. What it counts is the
 * model's knowledge graph as it was last read, and only while that reading is of the model
 * as it is now: an older one may be of a model that has changed since. The plan stands.
 */
async function manyOfOneSubject(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  subject: string,
): Promise<{ suggest?: string }> {
  const graph = await doctor.records.graph(caller.person, model.id);
  if (!graph?.current) return {};
  const same = (text: string) => text.trim().toLowerCase() === subject.trim().toLowerCase();
  const wrong = graph.edges.filter(
    (edge) => edge.checked && edge.state === "contradicted" && same(edge.subject),
  ).length;
  if (wrong <= MANY_OF_ONE_SUBJECT) return {};
  return {
    suggest: `The person's confirmed facts hold ${wrong} about ${subject} that this model gets wrong, as it was last read. That many facts of one subject are better taught together: offer the person a fine-tuning with \`train\` from a data set on the Hub that holds them. This plan stands all the same.`,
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
