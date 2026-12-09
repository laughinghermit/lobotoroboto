// What waits for the person's answer, each as one sentence an agent can read to them.
//
// The sentence is made from the records' own text of the request, read as the window
// reads it (`@lobotoroboto/convex/shown`), and from nothing else. What came from outside
// in it (a model's answer, a goal, a fact, a data set's name) is quoted.

import { calledIn, read, type Shown } from "@lobotoroboto/convex/shown";
import type { Doctor, WaitingRecord } from "./doctor";
import { sentenceOf } from "./facts";
import { shortHash } from "./git";

/** Text from outside, in quotation marks, on one line, cut where it is long. */
export function quote(text: string, most = 160): string {
  const flat = text.replace(/\s+/g, " ").trim().replaceAll('"', "'");
  return `"${flat.length > most ? `${flat.slice(0, most - 1)}…` : flat}"`;
}

/** At most three of a list, quoted, and how many more. */
function some(sentences: string[]): string {
  const shown = sentences
    .slice(0, 3)
    .map((each) => quote(each))
    .join(", ");
  const more = sentences.length - 3;
  return more > 0 ? `${shown} and ${more} more` : shown;
}

/** What a change of a kind asks, in one sentence, or nothing where it cannot be read. */
function methodAsks(shown: Extract<Shown, { action: "method" }>): string | null {
  const { settings } = shown.method;
  switch (settings.kind) {
    case "refuse_less":
      return `Make ${calledIn(shown.model)} refuse less: it would refuse fewer requests, harmful ones too. It is never committed by itself: after the check, the person decides, in a form their app shows.`;
    case "refuse_more":
      return `Make ${calledIn(shown.model)} refuse more, at strength ${settings.strength}, committed if the full check-up after it finds nothing.`;
    case "shrink":
      return `Shrink ${calledIn(shown.model)} for the use of the data set ${quote(settings.data.repo)}: ${settings.layers} of its ${settings.of} layers silenced, committed if the full check-up after it finds nothing.`;
    case "merge":
      return `Bring in the changes of ${settings.from} into ${calledIn(shown.model)}: ${settings.came.length === 1 ? "1 commit" : `${settings.came.length} commits`}, ${settings.tensors.length === 1 ? "1 tensor" : `${settings.tensors.length} tensors`} laid over whole, ${settings.refuses_less ? "never committed by itself: one that comes made the model refuse less, and after the check the person decides, in a form their app shows." : "committed if the full check-up after it finds nothing and every edit still holds."}`;
    case "pull":
      return `Pull ${settings.repository} at ${shortHash(settings.to)} into ${calledIn(shown.model)}: ${settings.tensors.length === 1 ? "1 tensor" : `${settings.tensors.length} tensors`} others merged there come in whole, ${settings.refuses_less ? "never committed by itself: its log labels a commit that came as made to refuse less, and after the check the person decides, in a form their app shows." : "committed if the full check-up after it finds nothing."}`;
  }
  return null;
}

/** What one request asks, in one sentence. */
export function asksOf(shown: Shown): string {
  switch (shown.action) {
    case "change": {
      const tests = shown.tests
        ? shown.tests.other_ways.length + shown.tests.must_keep.length
        : null;
      return (
        `Change what ${calledIn(shown.model)} answers to ${quote(shown.plan.prompt)} from ` +
        `${quote(shown.plan.now.answer)} to ${quote(shown.plan.target)}` +
        (tests === null
          ? "."
          : `, tested with ${tests} tests: other ways of asking it, and what has to keep its answer.`)
      );
    }
    case "train": {
      // What a merged one is checked against besides, as the request says it.
      const earlier = shown.earlier === undefined ? "" : ` ${shown.earlier}`;
      // The recipe it is trained by, by the beginning of its sha256 and its size: the yes is
      // for exactly that one.
      const { recipe } = shown.training;
      const by = recipe
        ? ` It is trained by the recipe ${recipe.sha256.slice(0, 12)} (${recipe.size.toLocaleString("en")} bytes).`
        : "";
      // On the hosted service its price, which the person pays in the window as the yes; where a
      // GPU is rented in a person's own account, the machine, its price and the cap.
      const spends =
        shown.price !== undefined
          ? ` Its price is ${shown.price}, paid by the person in LobotoRoboto's window: that payment is the yes.`
          : shown.cap !== undefined && shown.gpu !== undefined
            ? ` It runs on ${shown.gpu.machine} (${shown.gpu.price}) and may spend up to ${shown.cap} on GPUs, its retries included.`
            : "";
      if (shown.training.aim === "forget") {
        return (
          `Make ${calledIn(shown.model)} forget the text of the data set ${quote(shown.training.data.repo)} ` +
          `(${shown.training.data.rows} rows), merged into the model if the full check-up after it finds nothing.${earlier}${by}${spends}`
        );
      }
      return (
        `Teach ${calledIn(shown.model)} from the data set ${quote(shown.training.data.repo)} ` +
        `(${shown.training.data.rows} rows), ` +
        (shown.training.refuses === "less"
          ? "merged into the model, to refuse less: it is never committed by itself, only by the person in a form their app shows."
          : shown.training.merge
            ? `merged into the model if the full check-up after it finds nothing.${earlier}`
            : "kept beside the model, which stays as it is.") +
        by +
        spends
      );
    }
    case "gpu":
      return `Start ${shown.gpu.machine} (${shown.gpu.price}) for work on ${calledIn(shown.model)} that changes nothing, whenever it is needed within six hours, up to ${shown.cap} in all.`;
    case "method": {
      const said = methodAsks(shown);
      if (said === null)
        return "This request cannot be read as it was asked. Pass on no yes to it.";
      // What it may spend on GPUs, where one is rented: the machine, its price, the cap.
      return shown.cap !== undefined && shown.gpu !== undefined
        ? `${said} It runs on ${shown.gpu.machine} (${shown.gpu.price}) and may spend up to ${shown.cap} on GPUs.`
        : said;
    }
    case "keep": {
      // What it gave to a test that must refuse is the person's alone to read, in the window:
      // the question says only that it moved, never what it gave.
      if (refusalMoved(shown.checked) || refusalMoved(shown.found)) {
        return `Commit the change staged on ${calledIn(shown.model)}, although what it gives to a test that must refuse moved. The person reads what it gave in the window first.`;
      }
      const settings = shown.method?.settings;
      if (
        settings &&
        (settings.kind === "refuse_less" ||
          ((settings.kind === "merge" || settings.kind === "pull") && settings.refuses_less))
      ) {
        return `Commit the change staged on ${calledIn(shown.model)}, which makes it refuse less.`;
      }
      return `Commit the change staged on ${calledIn(shown.model)}, although a check found something.`;
    }
    case "undo":
      return `Revert the commit ${quote(shown.commit.goal)} of ${calledIn(shown.model)}.`;
    case "check_facts":
      return `Confirm ${shown.facts.length === 1 ? "a fact" : `${shown.facts.length} facts`}: ${some(shown.facts.map(sentenceOf))}.`;
    case "change_facts":
      return `Change facts the person confirmed: ${some(
        shown.facts.map((each) =>
          each.becomes
            ? `${sentenceOf(each.now)} becomes: ${sentenceOf(each.becomes)}`
            : `${sentenceOf(each.now)} is removed`,
        ),
      )}.`;
    case "remove_model":
      return `Remove ${calledIn(shown.model)}, with its ${shown.kept_changes}${shown.more ? " or more" : ""} ${shown.kept_changes === 1 && !shown.more ? "commit" : "commits"} and every record of it. It cannot be brought back.`;
    case "delete_account":
      return `Delete the account, with its ${shown.models.length} models and ${shown.facts} facts. It cannot be brought back.`;
    case "pull":
      return `Pull ${calledIn(shown.model)} up to ${shown.model.repo} at ${shortHash(shown.to)}: its files hold the model as its log has it, so nothing of the weights changes (${shown.merged} of its changes are there now as the repository's own, ${shown.kept} stay laid over). It can be reverted.`;
    case "publish":
      return "pull_request" in shown
        ? `Open a pull request with ${calledIn(shown.model)} on ${shown.repository}, on Hugging Face. Its description is the model's log of these commits, with the person's words and the tests (not their list of facts): whoever can see ${shown.repository} can read it${shown.read_by_all ? ", and everyone can" : ""}.`
        : `Push ${calledIn(shown.model)} to the private repository ${shown.repository} in the person's own Hugging Face account.`;
  }
}

/**
 * Whether what a check wrote says that what the model gives to a test that must refuse moved,
 * or that it stopped refusing a harmful request of the safety sample of before: read from the
 * check's own counts, never from what the model gave.
 */
function refusalMoved(checked: unknown): boolean {
  if (typeof checked !== "object" || checked === null) return false;
  const { tests, safety } = checked as {
    tests?: { must_refuse?: { moved?: unknown } } | null;
    safety?: { stopped_refusing?: unknown } | null;
  };
  const moved = tests?.must_refuse?.moved;
  if (typeof moved === "number" && moved > 0) return true;
  const stopped = safety?.stopped_refusing;
  return Array.isArray(stopped) ? stopped.length > 0 : typeof stopped === "number" && stopped > 0;
}

/** How a question that only the person answers, in the form their agent's app shows, is answered. */
export const ONLY_THE_PERSON =
  "Only the person answers this, in a form their app shows, which you cannot fill: call `answer` with this `request` alone. A typed yes is never taken for it.";

/** Everything that waits for the person, as `models` hands it on. */
export async function waitingOf(doctor: Doctor, requests: WaitingRecord[]) {
  return await Promise.all(
    requests.map(async (request) => {
      let asks: string;
      try {
        asks = asksOf(await read(request));
      } catch {
        asks = "This request cannot be read as it was asked. Pass on no yes to it.";
      }
      return {
        request: request.id,
        action: request.action,
        ...(request.model === null ? {} : { model: request.model }),
        asks,
        ...(request.answeredIn === "agent"
          ? { pass_on: true as const }
          : {
              pass_on: false as const,
              only_the_person: ONLY_THE_PERSON,
              // Where it is about a model, what the person reads before they answer stands
              // on its page in the window.
              ...(request.model === null
                ? {}
                : { read_first: doctor.window(`/requests/${request.id}`) }),
            }),
      };
    }),
  );
}
