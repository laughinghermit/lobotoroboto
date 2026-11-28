import { z } from "zod";
import { calledOf, readyModel, tool } from "./doctor";
import { modelName } from "./examine";
import { kindWord } from "./git";

/** What every tool that asks says to the doctor about the yes. */
export const THE_YES = [
  "It only asks: nothing happens before the person's yes. Tell them what is asked, then wait.",
  "When they write their answer to you, pass those words on with `answer`. The yes is theirs",
  "alone: never give it for them.",
].join(" ");

/**
 * What a tool that has just asked tells the doctor to do next. Where the answer is given is
 * said plainly: an agent once told a person to answer in the window, which only shows.
 */
export const ASK_THEM = [
  "The person answers you here, in this conversation. The window only shows the question.",
  "Tell them what is asked, and wait. When they write that they approve, or that they do",
  "not, pass their words on once with `answer` and this `request`, exactly as it is here.",
].join(" ");

/** What every tool that asks says, once, of asking again what the person said no to. */
export const AGAIN =
  "If the person said no to this before and now asks for it themselves, give `again`: what they wrote, word for word.";

/** The person's words asking again for what they said no to: one plain line, as a yes's. */
export const again = z.string().min(1).max(280).optional();

/** What a change's one yes covers, said to the doctor wherever a change is asked for. */
export const ONE_YES = [
  "That one yes is all a change takes: a job makes it on a working copy, checks it, and",
  "commits it if the check finds nothing. If it finds something, nothing is committed: tell the",
  "person what, and they decide. `job` with `wait` says how it goes.",
].join(" ");

export const operate = tool({
  name: "operate",
  title: "Make a planned change",
  description: [
    "Make a planned change of any kind: ask the person's yes to make it, or decide what is staged.",
    "Give `model`, and `plan` (the newest when left out). For a fact, `full_checkup` has the full check-up decide in the place of the quick check; every other kind is decided by it. Run `evaluate` once `job` says the change waits for it.",
    "Or one alone: `roll_back: true` throws away what is staged; `keep_anyway: true` asks to commit it, when the person wants that.",
    "Back comes `request`.",
    THE_YES,
    AGAIN,
    "Tell them first what the model says now and would say, and the tests; or what the check found.",
    ONE_YES,
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    plan: z.string().min(1).max(64).optional(),
    full_checkup: z.boolean().optional(),
    roll_back: z.boolean().optional(),
    keep_anyway: z.literal(true).optional(),
    again,
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, asked: false as const };
    const no = (why: string) => ({ model: calledOf(model), asked: false as const, why });
    const asPlanned = input.plan !== undefined || input.full_checkup !== undefined;
    if ((input.roll_back && (input.keep_anyway || asPlanned)) || (input.keep_anyway && asPlanned)) {
      return no("Give `roll_back` or `keep_anyway` alone, or a `plan` to make.");
    }

    if (input.keep_anyway) {
      const table = await doctor.records.table(caller.person, model.id);
      if (!table) {
        return no(
          "Nothing is staged. A change whose check found nothing is committed already: `log` shows it.",
        );
      }
      if (table.state === "working") {
        return no("The change is still being made. `job` says how it stands.");
      }
      if (!table.asks) {
        return no(
          "The check that decides has not been made. Run the full check-up: `evaluate`, with every part. The change is committed by itself if that finds nothing.",
        );
      }
      const request = await doctor.records.askKeep(caller.person, model.id, input.again);
      return {
        model: calledOf(model),
        asked: true as const,
        request,
        next: `${ASK_THEM} The commit is written the moment their yes is taken. \`log\` shows it.`,
      };
    }

    if (input.roll_back) {
      const cleared = await doctor.records.throwAway(caller.person, model.id);
      if (cleared) {
        await doctor.records.say(
          caller.person,
          model.id,
          "doctor",
          "Threw away the staged change. Nothing was committed.",
        );
      }
      return {
        model: calledOf(model),
        asked: false as const,
        rolled_back: cleared,
        line: cleared ? "Nothing is staged now." : "Nothing was staged.",
        ...(cleared
          ? {
              next: "Tell the person that nothing was committed. Plan again if they want another try.",
            }
          : {}),
      };
    }

    // The newest plan of whatever kind, or the one that is named.
    const [latest, method] = await Promise.all([
      input.plan === undefined ? doctor.records.latestPlan(caller.person, model.id) : null,
      doctor.records.method(caller.person, model.id),
    ]);
    const ofAKind =
      method !== null &&
      (input.plan === undefined
        ? method.state === "planned" && (latest === null || method.plannedAt > (latest.at ?? 0))
        : input.plan === method.id);
    if (ofAKind) {
      const request = await doctor.records.askMethod(caller.person, method.id, input.again);
      // The job only waits until the person has answered. It can do nothing before a yes.
      await doctor.jobs.method(caller.person, model.id, request);
      return {
        model: calledOf(model),
        asked: true as const,
        request,
        kind: kindWord(method.settings.kind),
        kept:
          method.settings.kind === "refuse_less" ||
          ((method.settings.kind === "merge" || method.settings.kind === "pull") &&
            method.settings.refusesLess)
            ? "Never by itself. After the full check-up (`evaluate`, every part) only the person commits it, with a press on the model's page in the window."
            : "If the full check-up after it finds nothing. You run it: `evaluate`, with every part.",
        next: `${ASK_THEM} One yes is all it takes to make it. Ask \`job\` how it stands.`,
      };
    }
    const plan = input.plan ?? latest?.id;
    if (plan === undefined) return no("There is no plan for this model. Use `plan` first.");
    const check = input.full_checkup ? "full" : "quick";
    const request = await doctor.records.askChange(
      caller.person,
      plan,
      check,
      model.id,
      input.again,
    );
    // The job only waits until the person has answered. It can do nothing before a yes.
    await doctor.jobs.makeChange(caller.person, model.id, request);
    return {
      model: calledOf(model),
      asked: true as const,
      request,
      kept: input.full_checkup
        ? "If the full check-up after it finds nothing. You run it: `evaluate`, with every part."
        : "If the check after it finds nothing. It is made by itself.",
      next: `${ASK_THEM} One yes is all a change takes. Ask \`job\` how it stands.`,
    };
  },
});
