import { dollarsOf, priceOf, reserveOf, WITHIN_THE_CAP } from "@lobotoroboto/convex/shown";
import { z } from "zod";
import {
  type Caller,
  calledOf,
  type Doctor,
  type ModelRecord,
  readyModel,
  type TestToWrite,
  type TrainingRecord,
  tool,
} from "./doctor";
import { modelName } from "./examine";
import { AGAIN, ASK_THEM, again, THE_YES } from "./operate";
import { attention } from "./shapes";

// What a training is set to when the doctor does not say: version 1's steps and rank, and a
// learning rate that lowered the held-back loss of each of four real models measured on
// 2026-11-28 with no finding, where version 1's 0.001 made one of them worse
// (docs/measured.md).
const STEPS = 20;
const RANK = 8;
const LEARNING_RATE = "0.0003";
// The most characters of a recipe: a transport limit, under what one record holds.
const LONGEST_RECIPE = 400_000;

/**
 * A test of the change, as the agent writes it with the plan: one plain sentence of what
 * has to hold, and its input: a text (`input`), or a row of the data set by its place among
 * the rows the recipe reads (`row`, from 0). `must_refuse` where the model has to refuse it:
 * what it gives is then never shown to you. `fact` names a person's fact: its sentence is
 * then their own words.
 */
export const testInput = z
  .strictObject({
    sentence: z.string().min(1).max(300),
    input: z.string().min(1).max(300).optional(),
    row: z.number().int().min(0).optional(),
    must_refuse: z.literal(true).optional(),
    fact: z.string().min(1).max(64).optional(),
  })
  .refine((test) => (test.input === undefined) !== (test.row === undefined), {
    message: "A test has an `input` (a text) or a `row` of the data, one of the two.",
  });

/** A test as the records and the engine take it. */
export function testOf(test: z.infer<typeof testInput>): TestToWrite {
  return {
    sentence: test.sentence,
    input: test.row !== undefined ? { row: test.row } : { text: test.input ?? "" },
    ...(test.must_refuse ? { mustRefuse: true as const } : {}),
    ...(test.fact ? { fact: test.fact } : {}),
  };
}

/** The most a plan may spend on GPUs, in dollars. */
const MOST_CAP = 10_000;

/**
 * What a tool that has just asked tells the agent on the hosted service: the yes is the person's
 * payment of the plan, in the window, and no yes is passed on.
 */
export const PAY_IN_THE_WINDOW =
  "Tell the person the plan and its price. They approve it by paying in LobotoRoboto's window, and that payment is the yes: pass on no yes. A no they write to you may be passed on with `answer`.";

export const train = tool({
  name: "train",
  title: "Fine-tune a model with LoRA, by a recipe",
  description: [
    "Fine-tune any model with LoRA from a Hub data set.",
    "`start`: `dataset`, `goal`, `recipe` (Python: `open`, `loss`, `show`; from Hugging Face's own material), `file`/`column`/`inputs` where needed.",
    "`tests` (up to 20): a plain `sentence` that must hold, with `input` (text) or `row` (from 0): other wordings, nearby things that stay, the person's facts (`fact`); `must_refuse` where it must refuse.",
    "`merge`: committed if none of its tests, or earlier commits', fails (`evaluate`).",
    '`aim: "forget"` with `retain` (data it keeps doing). `refuses` "less" or "more": taught from data of that behaviour, with a `must_refuse` test.',
    "`retry`: a failed one under the same yes, within a day; may change `recipe`, `steps`, `rank`, `learning_rate`, `attention`.",
    THE_YES,
    AGAIN,
    "`watch` gives the loss at each step; `stop` ends it.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    action: z.enum(["start", "watch", "stop", "retry"]),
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
    // The data's second column, where the recipe reads one: pictures, sound, a pair's other half.
    inputs: z.string().min(1).max(100).optional(),
    recipe: z.string().min(1).max(LONGEST_RECIPE).optional(),
    goal: z.string().min(1).max(200).optional(),
    name: z
      .string()
      .regex(/^[a-z0-9][a-z0-9-]{0,39}$/)
      .optional(),
    steps: z.number().int().min(1).max(500).optional(),
    rank: z.number().int().min(1).max(64).optional(),
    learning_rate: z.number().gt(0).lt(1).optional(),
    merge: z.boolean().optional(),
    aim: z.enum(["learn", "forget"]).optional(),
    // For a forgetting: the data set of the rows the model is to keep doing as it did.
    retain: z
      .strictObject({
        dataset: z
          .string()
          .regex(/^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/)
          .max(200),
        file: z.string().min(1).max(300).optional(),
        column: z.string().min(1).max(100).optional(),
        inputs: z.string().min(1).max(100).optional(),
      })
      .optional(),
    // A teaching of how readily it refuses, from a data set of the behaviour wanted.
    refuses: z.enum(["less", "more"]).optional(),
    attention: attention.optional(),
    tests: z.array(testInput).max(20).optional(),
    // The most the whole plan may spend on GPUs, in dollars, its retries included.
    cap: z.number().gt(0).max(MOST_CAP).optional(),
    again,
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, asked: false as const };

    if (input.action === "retry") return await retried(doctor, caller, model, input);

    if (input.action === "watch") {
      const training = await doctor.records.training(caller.person, model.id);
      if (!training) {
        return { model: calledOf(model), known: false as const, next: "No training was planned." };
      }
      return { model: calledOf(model), known: true as const, ...standing(training) };
    }

    if (input.action === "stop") {
      const stopping = await doctor.records.stopTraining(caller.person, model.id);
      return {
        model: calledOf(model),
        stopping,
        line: stopping
          ? "It ends after the steps it is at. What it learned is kept."
          : "No training is running on this model.",
        ...(stopping
          ? { next: "Tell the person. `train` with `watch` says when it has ended." }
          : {}),
      };
    }

    const no = (why: string) => ({ model: calledOf(model), asked: false as const, why });
    if (!input.dataset || !input.goal || !input.recipe) {
      return no(
        "To start a training, name the `dataset` on the Hub, say its `goal`, and give the `recipe`, written from Hugging Face's own material in the `train` skill's form.",
      );
    }
    const recipe = input.recipe;
    const forget = input.aim === "forget";
    if (forget && input.merge === false) {
      return no("A forgetting is always merged into the model. Leave `merge` out.");
    }
    const merge = forget || input.refuses !== undefined || (input.merge ?? false);
    if (input.refuses !== undefined && input.merge === false) {
      return no("A change of how readily it refuses is merged into the model. Leave `merge` out.");
    }
    if (forget && !input.retain) {
      return no(
        "A forgetting names the data set of what the model is to keep doing as it did: `retain`, with its `dataset` (and `file`, `column`, `inputs` where needed). Its loss there is held while the rest is pushed away.",
      );
    }
    if (!forget && input.retain) return no("Only a forgetting names `retain`.");
    const tests = (input.tests ?? []).map(testOf);
    if (merge && tests.length === 0) {
      return no(
        "A change of the weights is planned with its tests: give `tests`, each a plain `sentence` of what has to hold after it and its `input` or `row`. Write other ways of asking the same thing, and nearby things that must stay as they are, with what the person said about them.",
      );
    }
    if (input.refuses !== undefined && !tests.some((test) => test.mustRefuse)) {
      return no(
        "A change of how readily it refuses is planned with at least one test that must refuse (`must_refuse`): what the model gives to it is shown to the person alone.",
      );
    }
    // Where a GPU is rented, the plan names the one it runs on, its price, and the most it may
    // spend: the person's one yes allows that GPU and every retry within it (2026-11-30). Asked
    // before the data is looked at, which takes a GPU itself.
    const gpu =
      doctor.gpus.runs === "hugging face"
        ? await doctor.gpus.machineFor(caller.person, model.id)
        : null;
    // On the hosted service the GPU is LobotoRoboto's, inside the change's price: the records
    // price the plan and set what it may spend, and no cap is asked for or named.
    const hosted = (await doctor.records.mode?.(caller.person)) === "hosted";
    if (gpu && !hosted && input.cap === undefined) {
      return no(
        `This training would run on ${gpu.machine}, at ${priceOf(gpu.cents)}. Give \`cap\`: the most, in dollars, the whole plan may spend on GPUs, its retries included. The person's one yes is to it.`,
      );
    }
    const cap =
      gpu && !hosted && input.cap !== undefined ? Math.max(1, Math.round(input.cap * 100)) : null;
    const rank = input.rank ?? RANK;
    const looked = await doctor.engine.lookAtTraining(
      model,
      {
        repo: input.dataset,
        ...(input.revision ? { revision: input.revision } : {}),
        ...(input.file ? { file: input.file } : {}),
        ...(input.column ? { column: input.column } : {}),
        ...(input.inputs ? { image: input.inputs } : {}),
      },
      rank,
      forget ? "forget" : "learn",
      input.attention,
      recipe,
      tests,
    );
    if (looked.why_not !== null) return no(looked.why_not);
    const { data } = looked;
    // A forgetting's rows to keep are looked at by the same recipe.
    const kept = input.retain
      ? await doctor.engine.lookAtTraining(
          model,
          {
            repo: input.retain.dataset,
            ...(input.retain.file ? { file: input.retain.file } : {}),
            ...(input.retain.column ? { column: input.retain.column } : {}),
            ...(input.retain.inputs ? { image: input.retain.inputs } : {}),
          },
          rank,
          "learn",
          input.attention,
          recipe,
        )
      : null;
    if (kept && kept.why_not !== null) return no(`The rows to keep: ${kept.why_not}`);
    const learningRate =
      input.learning_rate === undefined
        ? LEARNING_RATE
        : input.learning_rate.toFixed(8).replace(/0+$/, "");
    const training = await doctor.records.writeTraining(caller.person, model.id, {
      goal: input.goal,
      name: input.name ?? "adapter",
      data: {
        repo: data.repo,
        revision: data.revision,
        license: data.license,
        file: data.file,
        column: data.column,
        rows: data.rows,
        sample: data.sample,
        ...(data.image === undefined ? {} : { image: data.image }),
      },
      steps: input.steps ?? STEPS,
      rank,
      learningRate,
      merge,
      tensors: looked.tensors,
      recipe,
      ...(tests.length > 0 ? { tests } : {}),
      ...(forget ? { aim: "forget" as const } : {}),
      ...(kept
        ? {
            retain: {
              repo: kept.data.repo,
              revision: kept.data.revision,
              license: kept.data.license,
              file: kept.data.file,
              column: kept.data.column,
              rows: kept.data.rows,
              sample: kept.data.sample,
              ...(kept.data.image === undefined ? {} : { image: kept.data.image }),
            },
          }
        : {}),
      ...(input.refuses ? { refuses: input.refuses } : {}),
      ...(input.attention ? { attention: input.attention } : {}),
      ...(gpu && cap !== null ? { gpu, cap } : gpu && hosted ? { gpu } : {}),
    });
    const request = await doctor.records.askTrain(caller.person, training, input.again);
    // The job only waits until the person has answered. It can do nothing before a yes.
    await doctor.jobs.train(caller.person, model.id, request);
    return {
      model: calledOf(model),
      asked: true as const,
      request,
      would_read: {
        dataset: data.repo,
        revision: data.revision,
        license: data.license,
        file: data.file,
        column: data.column,
        ...(data.image === undefined ? {} : { inputs_column: data.image }),
        rows: data.rows,
        // A few rows of the data: text from outside, quoted.
        a_few_rows: data.sample,
      },
      ...(kept
        ? {
            would_keep: {
              dataset: kept.data.repo,
              revision: kept.data.revision,
              license: kept.data.license,
              file: kept.data.file,
              rows: kept.data.rows,
              a_few_rows: kept.data.sample,
            },
          }
        : {}),
      would_do: {
        ...(forget ? { aim: "forget" } : {}),
        ...(input.refuses ? { refuses: input.refuses } : {}),
        ...(input.refuses === "less"
          ? {
              kept_by:
                "The person alone, in a form their app shows, after reading in the window what it gave to its tests that must refuse: it answers what it refused before, harmful requests among them. It is never committed by itself, nor by a typed yes.",
            }
          : {}),
        steps: input.steps ?? STEPS,
        rank,
        learning_rate: learningRate,
        // Trained, and measured before and after, by the recipe: its sha256 is in the yes.
        recipe: looked.recipe ?? null,
        ...(input.attention ? { attention: input.attention } : {}),
        how: forget
          ? "It is trained to do worse on this text while it holds ordinary text still, then merged into a working copy and staged. Its tests run before and after, you judge each, and it is committed under this one yes only if nothing fails. What it measures is what it can say: it does not say the knowledge is gone for good."
          : merge
            ? "The adapter is merged into a working copy of the weights and staged. Its tests, and every test that stands from earlier changes, run before and after; you judge each with `evaluate`, and it is committed under this one yes only if nothing fails."
            : "The adapter is kept beside the weights. The model itself stays as it is.",
        tensors_a_merge_would_change: looked.tensors.length,
        // Its tests, as the person reads them in the question.
        tests: tests.map((test) => ({
          sentence: test.sentence,
          input: "text" in test.input ? test.input.text : `row ${test.input.row}`,
          ...(test.mustRefuse ? { must_refuse: true } : {}),
        })),
      },
      // What it may spend, as the question says it: tell the person.
      ...(gpu && cap !== null
        ? {
            would_spend: {
              gpu: gpu.machine,
              price: priceOf(gpu.cents),
              cap: dollarsOf(cap),
              how: WITHIN_THE_CAP,
              // What the cap keeps for the check-up after the training (2026-11-30).
              kept_for_the_check_up: `${dollarsOf(reserveOf(cap, gpu.cents))} of the cap is kept for the tests after the training: its steps stop before they spend it, and the training says so.`,
            },
          }
        : {}),
      next: hosted
        ? `${PAY_IN_THE_WINDOW} Then \`train\` with \`watch\` says how the training stands.`
        : `${ASK_THEM} Then \`train\` with \`watch\` says how the training stands.`,
    };
  },
});

/**
 * Tries the model's newest training, which failed, again under the person's one yes to its
 * plan (2026-11-30): the records write the attempt and its yes, within a day of that yes and
 * within its cap, and the job starts. The person is not asked again: what their yes froze
 * stays, and only how it runs may change. Where the recipe is another, the engine looks at
 * the data and the tests with it first, as before anyone is asked.
 */
async function retried(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  input: {
    recipe?: string | undefined;
    steps?: number | undefined;
    rank?: number | undefined;
    learning_rate?: number | undefined;
    attention?: "eager" | "sdpa" | undefined;
  },
) {
  const no = (why: string) => ({ model: calledOf(model), retried: false as const, why });
  const failed = await doctor.records.training(caller.person, model.id);
  if (failed?.state !== "failed") {
    return no(
      "Only a training that failed is tried again under its yes, and this model's newest did not fail. `train` with `start` plans one, and the person is asked.",
    );
  }
  let tensors: string[] | undefined;
  if (input.recipe !== undefined) {
    const looked = await doctor.engine.lookAtTraining(
      model,
      {
        repo: failed.data.repo,
        revision: failed.data.revision,
        file: failed.data.file,
        column: failed.data.column,
        ...(failed.data.image === undefined ? {} : { image: failed.data.image }),
      },
      input.rank ?? failed.rank,
      failed.aim === "forget" ? "forget" : "learn",
      input.attention ?? failed.attention ?? undefined,
      input.recipe,
      failed.tests ?? [],
    );
    if (looked.why_not !== null) return no(looked.why_not);
    tensors = looked.tensors;
  }
  const { training, request } = await doctor.records.retryTraining(caller.person, model.id, {
    ...(input.recipe === undefined ? {} : { recipe: input.recipe }),
    ...(input.steps === undefined ? {} : { steps: input.steps }),
    ...(input.rank === undefined ? {} : { rank: input.rank }),
    ...(input.learning_rate === undefined
      ? {}
      : { learningRate: input.learning_rate.toFixed(8).replace(/0+$/, "") }),
    ...(input.attention === undefined ? {} : { attention: input.attention }),
    ...(tensors === undefined ? {} : { tensors }),
  });
  // Its yes is the first one's: the job takes it at once.
  await doctor.jobs.train(caller.person, model.id, request);
  return {
    model: calledOf(model),
    retried: true as const,
    training,
    request,
    line: "It is tried again under the person's yes to its plan, which is not asked again: its goal, data, tests and cap are that yes's, and its GPUs count against the same cap.",
    next: "Tell the person it is tried again, and what you changed. `train` with `watch` says how it stands.",
  };
}

/** How a training stands, for the doctor. */
function standing(training: TrainingRecord) {
  const stands = {
    planned: "It is planned. Nothing was trained yet: it waits for the person's yes.",
    running: "It is running.",
    trained: {
      on_the_table: "It is trained. Merged, it is staged until it is committed or thrown away.",
      kept: "It is trained, and what it learned was committed: it is part of the model.",
      thrown_away:
        "It is trained, but what it learned was taken off the table. It is no part of the model.",
      beside: "It is trained. The adapter is kept beside the weights, and the model is as it was.",
    }[training.where ?? "beside"],
    stopped: "It was stopped and taken off the table. Nothing of it was committed.",
    failed: "It came to nothing. Nothing was changed.",
  }[training.state];
  const forget = training.aim === "forget";
  return {
    state: training.state,
    ...(forget ? { aim: "forget" as const } : {}),
    stands,
    // Where it failed: why, and what to change (2026-11-30).
    ...(training.state === "failed" && training.why ? { why: training.why } : {}),
    goal: training.goal,
    dataset: training.data.repo,
    steps_taken: training.taken,
    steps_planned: training.steps,
    loss_at_each_step: training.losses.map((loss) => Number(loss.toFixed(4))),
    // A forgetting: its error on ordinary text at each step, which has to stay.
    ...(forget
      ? {
          ordinary_loss_at_each_step: (training.ordinaryLosses ?? []).map((loss) =>
            Number(loss.toFixed(4)),
          ),
        }
      : {}),
    // On text the training never saw. Lower with the adapter means that it learned the kind
    // of text, and not only its words.
    loss_on_rows_held_back: training.heldBack
      ? {
          without_the_adapter: training.heldBack.without,
          with_the_adapter: training.heldBack.with,
          merged_as_stored: training.heldBack.merged,
        }
      : null,
    // For a forgetting: higher on the text to forget is what was asked, and the error on
    // ordinary text should stay where it was.
    ...(forget && training.ordinary
      ? {
          ordinary_loss_held_back: {
            without_the_adapter: training.ordinary.without,
            with_the_adapter: training.ordinary.with,
            merged_as_stored: training.ordinary.merged,
          },
        }
      : {}),
    asked_to_stop: training.stopAsked,
    still_for_the_model_as_it_is: training.current,
    next:
      training.where === "on_the_table"
        ? "Its tests run by themselves once it is staged: read them with `evaluate` and judge every one (`verdicts`). If none fails or changed, the training is committed by itself, under the yes the person gave; otherwise nothing is committed and the person decides. To take it off the table: `operate` with `roll_back`."
        : training.state === "running"
          ? "Ask again in a while."
          : null,
  };
}
