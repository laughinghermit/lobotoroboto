import { z } from "zod";
import { calledOf, tool } from "./doctor";
import { modelName } from "./examine";
import { AGAIN, ASK_THEM, again, THE_YES } from "./operate";

/**
 * Removing a model, with everything of it. It only asks: the yes is the person's, and the
 * records take the model away under it. The account itself is not deleted from here.
 */
export const remove = tool({
  name: "remove",
  title: "Remove a model",
  description: [
    "Remove or delete one of the person's models: ask their yes to take it away with its whole log of commits, its working copies, plans, trainings, check-ups and every other record of it. It cannot be brought back. The person's facts are theirs and stay.",
    "Give `model`, as `models` lists it. Refused while work is under way on it, or while it is being posted.",
    THE_YES,
    AGAIN,
    "The account itself is deleted only by the person, in the window's Settings.",
  ].join(" "),
  input: z.strictObject({ model: modelName, again }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await doctor.records.model(caller.person, input.model);
    if (!model) {
      return {
        model: input.model,
        asked: false as const,
        why: "The person has no model of that name. `models` lists theirs.",
      };
    }
    const request = await doctor.records.askRemoveModel(caller.person, model.id, input.again);
    return {
      model: calledOf(model),
      asked: true as const,
      request,
      next: `${ASK_THEM} The model goes the moment their yes is taken. \`models\` then no longer lists it.`,
    };
  },
});
