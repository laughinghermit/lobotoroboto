import { z } from "zod";
import { calledOf, readyModel, type TrainingRecord, tool } from "./doctor";
import { isImageModel, modelName, ONLY_TAUGHT } from "./examine";
import { AGAIN, ASK_THEM, again, THE_YES } from "./operate";
import { attention } from "./shapes";

// What a training is set to when the doctor does not say: version 1's steps and rank, and a
// learning rate that lowered the held-back loss of each of four real models measured on
// 2026-11-28 with no finding, where version 1's 0.001 made one of them worse
// (docs/measured.md).
const STEPS = 20;
const RANK = 8;
const LEARNING_RATE = "0.0003";
// For an image model, diffusers' own example of a LoRA for text to image: rank 4, and its
// learning rate of 0.0001; steps of one picture each.
const IMAGE_STEPS = 200;
const IMAGE_RANK = 4;
const IMAGE_LEARNING_RATE = "0.0001";

export const train = tool({
  name: "train",
  title: "Train an adapter on text",
  description: [
    "Teach, fine-tune or make forget a model with a LoRA adapter from a Hub data set; watch or stop it.",
    "For what it knows, a manner, a skill or a use. One fact alone is not changed directly.",
    "`action`: `start`, `watch` or `stop`. `start` needs `dataset` (owner/name) and `goal` in one plain sentence; `file` and `column` name the data file and text column if not the first.",
    "Without `merge` the adapter stays beside the unchanged model. With `merge` it goes into a working copy, committed if the full check-up (`evaluate`, all parts) finds nothing, earlier edits asked again.",
    '`aim: "forget"`: worse on the text, ordinary text held still; always merged.',
    '`attention`: "eager" or "sdpa", only after a training failed.',
    THE_YES,
    AGAIN,
    "Tell them the data set, its license and a few rows first.",
    "`watch`: the loss at each step. `stop`: ends after its step, keeping what it learned.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    action: z.enum(["start", "watch", "stop"]),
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
    attention: attention.optional(),
    again,
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, asked: false as const };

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
    if (!input.dataset || !input.goal) {
      return no("To start a training, name the `dataset` on the Hub and say its `goal`.");
    }
    const forget = input.aim === "forget";
    if (forget && input.merge === false) {
      return no("A forgetting is always merged into the model. Leave `merge` out.");
    }
    const merge = forget || (input.merge ?? false);
    const image = isImageModel(model);
    if (image && (forget || input.attention !== undefined)) return no(ONLY_TAUGHT);
    const rank = input.rank ?? (image ? IMAGE_RANK : RANK);
    const looked = await doctor.engine.lookAtTraining(
      model,
      {
        repo: input.dataset,
        ...(input.revision ? { revision: input.revision } : {}),
        ...(input.file ? { file: input.file } : {}),
        ...(input.column ? { column: input.column } : {}),
      },
      rank,
      forget ? "forget" : "learn",
      input.attention,
    );
    if (looked.why_not !== null) return no(looked.why_not);
    const { data } = looked;
    const learningRate =
      input.learning_rate === undefined
        ? image
          ? IMAGE_LEARNING_RATE
          : LEARNING_RATE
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
      steps: input.steps ?? (image ? IMAGE_STEPS : STEPS),
      rank,
      learningRate,
      merge,
      tensors: looked.tensors,
      ...(forget ? { aim: "forget" as const } : {}),
      ...(input.attention ? { attention: input.attention } : {}),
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
        ...(data.image === undefined ? {} : { pictures_column: data.image }),
        rows: data.rows,
        // A few rows of the data (for an image model, captions): text from outside, quoted.
        a_few_rows: data.sample,
      },
      would_do: {
        ...(forget ? { aim: "forget" } : {}),
        steps: input.steps ?? (image ? IMAGE_STEPS : STEPS),
        rank,
        learning_rate: learningRate,
        ...(input.attention ? { attention: input.attention } : {}),
        how: forget
          ? "It is trained to do worse on this text while it holds ordinary text still, then merged into a working copy and staged. It is committed under this one yes only if the full check-up after it finds nothing. What it measures is what it can say: it does not say the knowledge is gone for good."
          : merge
            ? "The adapter is merged into a working copy of the weights and staged. It is committed under this one yes only if the full check-up after it finds nothing."
            : "The adapter is kept beside the weights. The model itself stays as it is.",
        tensors_a_merge_would_change: looked.tensors.length,
      },
      next: `${ASK_THEM} Then \`train\` with \`watch\` says how the training stands.`,
    };
  },
});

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
        ? "Run the full check-up with `evaluate`, every part on. If it finds nothing, the training is committed by itself, under the yes the person gave. If it finds something, nothing is committed and the person decides. To take it off the table: `operate` with `roll_back`."
        : training.state === "running"
          ? "Ask again in a while."
          : null,
  };
}
