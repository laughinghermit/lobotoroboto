import { z } from "zod";
import { calledOf, readyModel, tool } from "./doctor";
import { modelName } from "./examine";
import { kindWord } from "./git";
import { NOT_ONE_FACT } from "./plan";

/**
 * What the agent is told where only the person answers, in a form their agent's app shows
 * (2026-11-30): it asks nothing itself, and a typed yes is never taken for it.
 */
export const ONLY_IN_THEIR_FORM =
  "Only the person answers this, in a form their app shows, which you cannot fill: call `answer` with this `request` alone, and ask them nothing yourself. A typed yes is never taken for it. Where their app shows no forms, it cannot be answered here: an app that shows MCP forms (elicitation), Claude Code among them, can.";

/** What every tool that asks says to the doctor about the yes. */
export const THE_YES = [
  "It only asks: nothing happens before the person's yes. The yes is theirs alone: never give",
  "it for them. When they write their answer to you, pass those words on with `answer`.",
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
  "If the person said no before and now asks for it themselves, give `again`: their words, word for word.";

/** The person's words asking again for what they said no to: one plain line, as a yes's. */
export const again = z.string().min(1).max(280).optional();

/** What a change's one yes covers, said to the doctor wherever a change is asked for. */
export const ONE_YES = [
  "That one yes is all a change takes: a job makes it on a working copy, the full check-up you",
  "run with `evaluate` checks it, and it is committed if that finds nothing. If it finds",
  "something, nothing is committed: tell the person what, and they decide. `job` with `wait`",
  "says how it goes.",
].join(" ");

export const operate = tool({
  name: "operate",
  title: "Make a planned change",
  description: [
    "Make a planned change of any kind: ask the person's yes to make it, or decide what is staged.",
    "Give `model`, and `plan` (the newest when left out). The full check-up decides: run `evaluate` once `job` says the change waits for it.",
    "Or one alone: `roll_back: true` throws away what is staged; `keep_anyway: true` asks to commit it, when the person wants that.",
    "Back comes `request`.",
    THE_YES,
    AGAIN,
    "Tell them first what would change and what it is checked on; or what the check found.",
    ONE_YES,
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    plan: z.string().min(1).max(64).optional(),
    roll_back: z.boolean().optional(),
    keep_anyway: z.literal(true).optional(),
    again,
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, asked: false as const };
    const no = (why: string) => ({ model: calledOf(model), asked: false as const, why });
    const asPlanned = input.plan !== undefined;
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
      // Where its tests that must refuse moved, or it was made to refuse less, only the
      // person answers, in the form their app shows: what it gave there is read in the window.
      const waiting = await doctor.records.waiting(caller.person);
      const formOnly = waiting.some((each) => each.id === request && each.answeredIn === "form");
      return {
        model: calledOf(model),
        asked: true as const,
        request,
        next: formOnly
          ? `${ONLY_IN_THEIR_FORM} Tell them first to read in the window what it gave to its tests that must refuse. The commit is written the moment they pick yes there.`
          : `${ASK_THEM} The commit is written the moment their yes is taken. \`log\` shows it.`,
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

    // The newest plan, or the one that is named. Every plan is of a kind now: a plan toward
    // one fact, written before that kind was removed, is never made.
    const method = await doctor.records.method(caller.person, model.id);
    const ofAKind =
      method !== null &&
      (input.plan === undefined ? method.state === "planned" : input.plan === method.id);
    if (!ofAKind) {
      return no(
        input.plan === undefined
          ? "There is no plan for this model. Use `plan` first, or `train` to teach it."
          : `That is not this model's newest plan of a kind. ${NOT_ONE_FACT}`,
      );
    }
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
          ? "Never by itself. After the full check-up (`evaluate`, every part) only the person commits it: `operate` with `keep_anyway` asks them in a form their app shows, never in typed words."
          : "If the full check-up after it finds nothing. You run it: `evaluate`, with every part.",
      next: `${ASK_THEM} One yes is all it takes to make it. Ask \`job\` how it stands.`,
    };
  },
});
