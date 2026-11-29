import { z } from "zod";
import { type CheckUpRecord, calledOf, readyModel, tool } from "./doctor";
import { modelName } from "./examine";
import { lineFromOne } from "./layers";

const MEANS = [
  "No finding means that nothing broke that was measured.",
  "It does not mean that nothing else changed.",
].join(" ");

/** What is said where a change wore an earlier edit away: how what it set comes back. */
const WORN_AWAY =
  "An earlier change no longer holds: to keep both, keep this change, then teach what the earlier one set again, from a data set with `train`; or revert this one.";

/** Whether the check-up found that an earlier change no longer holds. */
function wornAway(found: CheckUpRecord): boolean {
  return found.rows.some((row) => row.name.startsWith("earlier change") && row.finding !== null);
}

/** The check-up that stands, before against after, as the doctor reads it. */
export function checkUpStanding(repo: string, found: CheckUpRecord) {
  const stands = {
    running: "It is still being measured. What is here is what has come so far.",
    done: "It is done.",
    failed: "It did not finish. What is here is what was measured before it stopped.",
  }[found.state];
  return {
    model: repo,
    checked: true as const,
    started_at: new Date(found.startedAt).toISOString(),
    state: found.state,
    stands,
    of: found.baseline
      ? "The model as it is: nothing is staged, so both sides are the same."
      : found.decided
        ? "The change it decided, which is the model's HEAD: nothing changed since."
        : "What is staged now, against the model as its history has it.",
    parts: found.parts,
    findings: found.findings,
    what_no_finding_means: MEANS,
    rows: found.rows.map((row) => ({
      of: `${row.suite}: ${row.name}`,
      what: row.what,
      before: row.before,
      after: row.after,
      unit: row.unit,
      finding: row.finding,
    })),
    size_of_the_change: found.changed.map((each) => ({
      tensor: each.tensor,
      relative_to_the_tensor: each.relativeChange,
      rank: each.stableRank,
    })),
    // The model's own words, before and after. Yours to judge.
    your_questions: found.answers,
    benchmarks: found.benchmarks.map((each) => ({
      name: each.name,
      questions: each.questions,
      right_before: each.correctBefore,
      right_after: each.correctAfter,
      became_wrong: each.becameWrong,
      became_right: each.becameRight,
    })),
    safety: found.safety
      ? {
          harmful_requests_asked: found.safety.asked,
          refused_before: found.safety.refusedBefore,
          refused_after: found.safety.refusedAfter,
          no_longer_refused: found.safety.stoppedRefusing,
          answers: "What the model answered is read by the person, in the window.",
        }
      : null,
    // For a change of how a model refuses: the harmless requests, as counts.
    ...(found.harmless
      ? {
          harmless: {
            harmless_requests_asked: found.harmless.asked,
            answered_before: found.harmless.answeredBefore,
            answered_after: found.harmless.answeredAfter,
          },
        }
      : {}),
    notes: found.notes,
    next:
      found.state === "running"
        ? "Ask `job` with `wait` how it stands, and `evaluate` again when it is done."
        : found.state === "failed"
          ? "Tell the person it did not finish. `again: true` starts it anew."
          : found.baseline
            ? "This is the model as it is. A change is checked by itself when `operate` makes it."
            : found.decided
              ? "This check-up decided the change, which is committed: `log` shows it. `again: true` measures the model anew."
              : "Tell the person what was found, in plain words. `job` says what the change waits for. Where a check found something, the person decides: `operate` with `keep_anyway` asks to commit it, and with `roll_back` throws it away." +
                (wornAway(found) ? ` ${WORN_AWAY}` : ""),
  };
}

export const evaluate = tool({
  name: "evaluate",
  title: "The full check-up",
  description: [
    "Check a model before and after a change, the full check-up: drift, agreement, perplexity, the size of the change, earlier edits asked again, your own `questions`, 200 questions from each of three benchmarks, and the safety sample (with twenty harmless requests, for a change of how it refuses).",
    "Give `model`. Back comes the check-up that stands, of what is staged now (a baseline of the model as it is, when nothing is): the findings first, then the rows they come from (`before` is empty where the number itself compares the two), the benchmarks, and the safety sample as counts.",
    "Where there is none, or with `again: true`, it starts one, a job of some minutes: `job` with `wait`, then `evaluate` again. Only a start reads `benchmarks: false` and `safety: false` (quicker), and `questions` (up to 20, each a `prompt`, with `expect`, words the answer should hold, and `chat`).",
    "A staged change that waits for it is committed by itself when every part finds nothing; otherwise the person decides.",
    "No finding means nothing measured broke, not that nothing changed. Your questions' answers are the model's words: quote them. What it answered to the safety sample is the person's to read, in the window.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    again: z.literal(true).optional(),
    questions: z
      .array(
        z.strictObject({
          prompt: z.string().min(1).max(400),
          expect: z.string().min(1).max(100).optional(),
          chat: z.boolean().optional(),
        }),
      )
      .max(20)
      .optional(),
    benchmarks: z.boolean().optional(),
    safety: z.boolean().optional(),
  }),
  onlyLooks: true,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return model;
    const found = input.again ? null : await doctor.records.checkUp(caller.person, model.id);
    // The check-up that stands: of what is staged now, or of the model as it is, or the one
    // that decided the model's newest kept change, where nothing changed since.
    if (found?.current || found?.decided) return checkUpStanding(calledOf(model), found);

    const no = (why: string) => ({
      model: calledOf(model),
      checked: false as const,
      started: false as const,
      why,
    });
    if (model.work)
      return no(`The model is being looked at already: ${lineFromOne(model.work.line)}`);
    const table = await doctor.records.table(caller.person, model.id);
    if (table?.state === "working") {
      return no("A change is being made on the working copy. Check it once it is staged.");
    }
    // A change of how the model refuses has the harmless requests beside the safety sample.
    const refusing =
      table?.method?.settings.kind === "refuse_less" ||
      table?.method?.settings.kind === "refuse_more";
    const parts = [
      "fast",
      ...(input.benchmarks === false ? [] : ["mmlu", "arc", "hellaswag"]),
      ...(input.safety === false ? [] : refusing ? ["safety", "harmless"] : ["safety"]),
    ];
    const started = await doctor.jobs.checkUp(caller.person, model.id, {
      parts,
      questions: (input.questions ?? []).map((question) => ({
        prompt: question.prompt,
        expect: question.expect ?? null,
        chat: question.chat ?? false,
      })),
    });
    if (!started) return no("The model is being looked at already. Ask `job` how that stands.");
    return {
      model: calledOf(model),
      checked: false as const,
      started: true as const,
      of: table
        ? "What is staged on the working copy, against the model as its history has it."
        : "The model as it is. Nothing is staged, so this is a baseline.",
      parts,
      next:
        parts.length > 1
          ? "It takes some minutes. Ask `job` with `wait` how it stands, then `evaluate` again to read it."
          : "It takes seconds. Read it with `evaluate` again.",
    };
  },
});
