// What waits for the person's answer, each as one sentence an agent can read to them.
//
// The sentence is made from the records' own text of the request, read as the window
// reads it (`@lobotoroboto/convex/shown`), and from nothing else. What came from outside
// in it (a model's answer, a goal, a fact, a data set's name) is quoted.

import { calledIn, read, type Shown } from "@lobotoroboto/convex/shown";
import type { Doctor, WaitingRecord } from "./doctor";
import { sentenceOf } from "./facts";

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
      if (shown.training.aim === "forget") {
        return (
          `Make ${calledIn(shown.model)} forget the text of the data set ${quote(shown.training.data.repo)} ` +
          `(${shown.training.data.rows} rows), merged into the model if the full check-up after it finds nothing.${earlier}`
        );
      }
      return (
        `Teach ${calledIn(shown.model)} from the data set ${quote(shown.training.data.repo)} ` +
        `(${shown.training.data.rows} rows), ` +
        (shown.training.merge
          ? `merged into the model if the full check-up after it finds nothing.${earlier}`
          : "kept beside the model, which stays as it is.")
      );
    }
    case "method": {
      const { settings } = shown.method;
      switch (settings.kind) {
        case "refuse_less":
          return `Make ${calledIn(shown.model)} refuse less: it would refuse fewer requests, harmful ones too. It is never committed by itself: after the check, the person decides, in the window.`;
        case "refuse_more":
          return `Make ${calledIn(shown.model)} refuse more, at strength ${settings.strength}, committed if the full check-up after it finds nothing.`;
        case "shrink":
          return `Shrink ${calledIn(shown.model)} for the use of the data set ${quote(settings.data.repo)}: ${settings.layers} of its ${settings.of} layers silenced, committed if the full check-up after it finds nothing.`;
        case "merge":
          return `Bring in the changes of ${settings.from} into ${calledIn(shown.model)}: ${settings.came.length === 1 ? "1 commit" : `${settings.came.length} commits`}, ${settings.tensors.length === 1 ? "1 tensor" : `${settings.tensors.length} tensors`} laid over whole, ${settings.refuses_less ? "never committed by itself: one that comes made the model refuse less, and after the check the person decides, in the window." : "committed if the full check-up after it finds nothing and every edit still holds."}`;
      }
      return "This request cannot be read as it was asked. Pass on no yes to it.";
    }
    case "keep":
      return `Commit the change staged on ${calledIn(shown.model)}, although a check found something.`;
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
      return `Pull ${calledIn(shown.model)} up to ${shown.model.repo} at ${shown.to.slice(0, 7)}: its files hold the model as its log has it, so nothing of the weights changes (${shown.merged} of its changes are there now as the repository's own, ${shown.kept} stay laid over). It can be reverted.`;
    case "publish":
      return "pull_request" in shown
        ? `Open a pull request with ${calledIn(shown.model)} on ${shown.repository}, on Hugging Face. Its description is the model's log of these commits, with the person's words and the tests (not their list of facts): whoever can see ${shown.repository} can read it${shown.read_by_all ? ", and everyone can" : ""}.`
        : `Push ${calledIn(shown.model)} to the private repository ${shown.repository} in the person's own Hugging Face account.`;
  }
}

/** Where a question that only the person answers in the window is answered. */
function whereOf(action: string): string {
  return action === "delete_account"
    ? "Only the person answers this, in the window's Settings."
    : "Only the person answers this, on the model's page in the window, where what the model answered can be read.";
}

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
              only_the_person: whereOf(request.action),
              where: doctor.window(`/requests/${request.id}`),
            }),
      };
    }),
  );
}
