import { z } from "zod";
import { calledOf, readyModel, tool } from "./doctor";
import { modelName } from "./examine";

export const diff = tool({
  name: "diff",
  title: "Tell two points of the history apart",
  description: [
    "Compare two points of a model's history: which tensors differ, how many of their numbers, the size of the difference relative to the tensor, and the largest single one.",
    "Give `model`, and `from` and `to`, each a commit as `log` lists it, its hash or a tag: `from` left out is the model as it was fetched, and `to` left out the model as it is now. It only looks.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    from: z.string().min(1).max(64).optional(),
    to: z.string().min(1).max(64).optional(),
  }),
  onlyLooks: true,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return model;
    const differing = await doctor.records.between(caller.person, model.id, input.from, input.to);
    const measured = differing.length > 0 ? await doctor.engine.differ(model, differing) : null;
    return {
      model: calledOf(model),
      from: input.from ?? "the model as it was fetched",
      to: input.to ?? "the model as it is now",
      tensors: measured?.tensors ?? [],
      ...(differing.length === 0 ? { line: "Nothing differs between the two." } : {}),
    };
  },
});
