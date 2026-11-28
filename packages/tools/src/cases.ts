import { z } from "zod";
import type { CaseBrief, Doctor } from "./doctor";
import { calledOf, tool } from "./doctor";
import { modelName } from "./examine";

/** A case as a tool hands it on: with its moments as dates a person can read. */
function shown(doctor: Doctor, model: { id: string; repo: string }, brief: CaseBrief) {
  const when = (at: number) => new Date(at).toISOString();
  return {
    model: calledOf(model),
    case: brief.case
      ? {
          case: brief.case.id,
          complaint: brief.case.complaint,
          opened: when(brief.case.openedAt),
          open: brief.case.open,
          // How many things of each kind happened in all.
          index: brief.case.index,
          // The latest of what happened, oldest first, each as it was written down then.
          log: brief.case.log.map(({ at, ...entry }) => ({
            at: when(at),
            ...entry,
            // When the person answered a request, as a date too.
            ...(typeof entry.answered === "number" ? { answered: when(entry.answered) } : {}),
          })),
        }
      : null,
    earlier_cases: brief.earlier.map((each) => ({
      case: each.id,
      complaint: each.complaint,
      opened: when(each.openedAt),
    })),
    // Where the person sees the whole record.
    where: doctor.window(`/models/${model.id}`),
  };
}

export const theCase = tool({
  name: "case",
  title: "Start, go on with or read a case",
  description: [
    "Note what the person wants of a model, or what is wrong with it, in their own words; or read the model's case: what was found, planned, asked and committed so far, each as it was written down then, with its earlier cases.",
    "Give `model`, and `complaint` in the person's words to start a case, such as 'it says the capital of Tanzania is Dar es Salaam'. A model has one open case: a new complaint closes the one before. Without `complaint` it only reads.",
    "Back comes the case's brief: the complaint, the latest of what happened, and with `complaint`, `next`.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    complaint: z.string().min(1).max(300).optional(),
  }),
  onlyLooks: false, // with a complaint it starts a case
  async run(doctor, caller, input) {
    const model = await doctor.records.model(caller.person, input.model);
    if (!model) {
      return {
        model: input.model,
        case: null,
        why: "This model was never cloned. Use `examine` first.",
      };
    }
    if (input.complaint === undefined) {
      return shown(doctor, model, await doctor.records.caseOf(caller.person, model.id));
    }
    await doctor.records.openCase(caller.person, model.id, input.complaint);
    return {
      ...shown(doctor, model, await doctor.records.caseOf(caller.person, model.id)),
      opened: true as const,
      next: "Ask the model with `examine`. When the person says what is true, pass their words on with `facts` and `say`.",
    };
  },
});
