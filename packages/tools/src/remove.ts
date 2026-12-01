import { z } from "zod";
import { calledOf, tool } from "./doctor";
import { modelName } from "./examine";
import { AGAIN, ASK_THEM, again, ONLY_IN_THEIR_FORM, THE_YES } from "./operate";

/**
 * Removing a model, with everything of it, or deleting the account. It only asks: the yes is
 * the person's, and the records take the model, or every record of theirs, away under it.
 * Deleting the account is answered only in the form their agent's app shows.
 */
export const remove = tool({
  name: "remove",
  title: "Remove a model, or delete the account",
  description: [
    "Remove or delete one of the person's models: ask their yes to take it away with its whole log of commits, its working copies, plans, trainings, check-ups and every other record of it. It cannot be brought back. The person's facts are theirs and stay.",
    "Give `model`, as `models` lists it. Refused while work is under way on it, or while it is being posted.",
    "Or `account: true` alone: ask to delete the person's account, every model, fact and agent with it. Only the person answers that, in a form their app shows (MCP elicitation, as in Claude Code): never a typed yes.",
    THE_YES,
    AGAIN,
  ].join(" "),
  input: z.strictObject({
    model: modelName.optional(),
    account: z.literal(true).optional(),
    again,
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    if (input.account) {
      if (input.model !== undefined) {
        return {
          asked: false as const,
          why: "Give `account: true` alone, or a `model` to remove.",
        };
      }
      const request = await doctor.records.askDeleteAccount(caller.person);
      return {
        account: true as const,
        asked: true as const,
        request,
        next: `${ONLY_IN_THEIR_FORM} Everything goes the moment they pick yes there, and their sign-in ends.`,
      };
    }
    if (input.model === undefined) {
      return {
        asked: false as const,
        why: "Give the `model` to remove, as `models` lists it, or `account: true` to delete the account.",
      };
    }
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
