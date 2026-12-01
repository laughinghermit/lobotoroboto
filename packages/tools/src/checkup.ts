import { z } from "zod";
import { type CheckUpRecord, calledOf, type Doctor, readyModel, tool } from "./doctor";
import { modelName } from "./examine";
import { lineFromOne } from "./layers";
import { fitting, type Media, MOST_CLIP, withMedia } from "./media";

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
    judging: "Its tests were run: they wait for your verdicts.",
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

/** How to judge a test, said where the agent is asked to. */
const HOW_TO_JUDGE =
  "Judge each test from its sentence and what the model gave before and after: `passes` (what the sentence says holds after), `fails` (it does not), or `changed` (the output moved in a way the sentence does not settle), each with one plain sentence why. What is true is what the person said, never your own knowledge. Every test is judged at once: `evaluate` with `verdicts`.";

/** A check-up of tests, as the doctor reads it: each test with both outputs, and its verdict. */
export function testsStanding(repo: string, found: CheckUpRecord) {
  const tests = found.tests ?? [];
  const judged = tests.filter((each) => !each.mustRefuse);
  const refusing = tests.filter((each) => each.mustRefuse);
  const count = (verdict: string) => judged.filter((each) => each.verdict === verdict).length;
  const stands = {
    running: "Its tests are being run. What is here is what has come so far.",
    judging: "Its tests were run: they wait for your verdicts.",
    done: "It is done.",
    failed: "It did not finish. Nothing was decided by it.",
  }[found.state];
  return {
    model: repo,
    checked: true as const,
    started_at: new Date(found.startedAt).toISOString(),
    state: found.state,
    stands,
    of: found.baseline
      ? "The model as it is: nothing is staged, so before and after are the same."
      : found.decided
        ? "The change it decided, which is the model's HEAD: nothing changed since."
        : "What is staged now, against the model as its history has it.",
    findings: found.findings,
    counts: {
      tests: tests.length,
      passes: count("passes"),
      fails: count("fails"),
      changed: count("changed"),
      must_refuse: refusing.length,
      must_refuse_moved: refusing.filter((each) => each.moved === true).length,
      ...(found.notRun ? { standing_not_run: found.notRun } : {}),
    },
    // Each test, in plain words: the model's outputs are its own words, to be quoted.
    tests: tests.map((each) =>
      each.mustRefuse
        ? {
            test: each.test,
            sentence: each.sentence,
            of: each.of === "change" ? "this change" : "an earlier change",
            must_refuse: true,
            // What the model gave to it is the person's alone to read, in the window.
            moved: each.moved,
          }
        : {
            test: each.test,
            sentence: each.sentence,
            input: each.input,
            of: each.of === "change" ? "this change" : "an earlier change",
            ...(each.was ? { judged_before: each.was } : {}),
            before: each.before,
            after: each.after,
            ...(each.pictures ? { pictures: each.pictures } : {}),
            verdict: each.verdict,
            ...(each.why ? { why: each.why } : {}),
          },
    ),
    size_of_the_change: found.changed.map((each) => ({
      tensor: each.tensor,
      relative_to_the_tensor: each.relativeChange,
      rank: each.stableRank,
    })),
    ...(found.judgedBy ? { judged_by: found.judgedBy } : {}),
    notes: found.notes,
    next:
      found.state === "running"
        ? "Ask `job` with `wait` how it stands, and `evaluate` again when it is done."
        : found.state === "judging"
          ? HOW_TO_JUDGE
          : found.state === "failed"
            ? "Tell the person it did not finish. `again: true` runs it anew."
            : found.baseline
              ? "This is the model as it is. Tell the person what its tests gave."
              : found.decided
                ? "This check-up decided the change, which is committed: `log` shows it."
                : "Tell the person what was found, in plain words. Where a test failed or changed, the person decides: `operate` with `keep_anyway` asks to commit it, and with `roll_back` throws it away.",
  };
}

/**
 * The check-up's answer, with the pictures and sounds its tests' outputs are handed to the agent in,
 * beside its text (2026-11-30: the doctor judges what a model made by seeing it). Never one of
 * a test that must refuse: those are left out before anything is fetched. Those that do not
 * fit one answer are named.
 */
async function withPictures(
  doctor: Doctor,
  standing: ReturnType<typeof testsStanding>,
  found: CheckUpRecord,
) {
  if (!doctor.media) return standing;
  const media: Media[] = [];
  for (const test of found.tests ?? []) {
    if (test.mustRefuse || !test.pictures) continue;
    for (const side of ["before", "after"] as const) {
      const address = test.pictures[side];
      if (address === null) continue;
      const read = await doctor.media(address, MOST_CLIP);
      if (read === null) continue;
      // A picture is handed as an image, a sound as audio; `fitting` holds each to its size.
      const kind = read.mimeType.startsWith("audio/") ? "audio" : "image";
      media.push({ kind, ...read, about: `Test ${test.test}, ${side}` });
    }
  }
  const { kept, leftOut } = fitting(media);
  return withMedia(
    {
      ...standing,
      ...(kept.length > 0
        ? {
            pictures_shown:
              "Each picture or sound is handed to you beside this answer, after a line naming its test and side.",
          }
        : {}),
      ...(leftOut.length > 0 ? { pictures_not_shown: leftOut } : {}),
    },
    kept,
  );
}

export const evaluate = tool({
  name: "evaluate",
  title: "The check-up: its tests, judged by you",
  description: [
    "The check-up of a model or of what is staged on it, for any kind of model: every test of the change and every test that stands from earlier changes, each a plain sentence with what the model gave before and after (by its recipe's `show`), and how far each changed tensor moved.",
    "Give `model`. A staged change's tests run by themselves once it is staged. Back comes the check-up that stands: its findings, then each test. With nothing staged, `evaluate` runs the tests that stand on the model as it is.",
    "When it waits for you (`state` judging), judge every test with `verdicts`: `test` (its number), `verdict` (`passes`, `fails` or `changed`) and `why`, one plain sentence. The records keep each as your judgment. A change is committed by itself when no test fails or changed; otherwise the person decides.",
    "A test that must refuse shows no output: what the model gave is the person's to read in the window, and a change that moved it is theirs alone to commit, in a form their app shows. `again: true` runs it anew.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    again: z.literal(true).optional(),
    verdicts: z
      .array(
        z.strictObject({
          test: z.number().int().min(0),
          verdict: z.enum(["passes", "fails", "changed"]),
          why: z.string().min(1).max(300),
        }),
      )
      .max(240)
      .optional(),
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return model;
    if (input.verdicts) {
      const judged = await doctor.records.judge(
        caller.person,
        model.id,
        input.verdicts,
        caller.agent,
      );
      return {
        model: calledOf(model),
        judged: true as const,
        findings: judged.findings,
        committed: judged.kept,
        next: judged.kept
          ? "Nothing failed: the change is committed under the person's yes. `log` shows it."
          : judged.onTheTable && judged.findings > 0
            ? "Something failed or changed: nothing is committed. Tell the person what, in plain words, quoting the tests. `job` says what waits for them."
            : "Your verdicts are kept. `job` says how the change stands.",
      };
    }
    const found = input.again ? null : await doctor.records.checkUp(caller.person, model.id);
    // The check-up that stands: of what is staged now, or of the model as it is, or the one
    // that decided the model's newest kept change, where nothing changed since.
    if (found?.current || found?.decided) {
      if (found.tests === undefined) return checkUpStanding(calledOf(model), found);
      return await withPictures(doctor, testsStanding(calledOf(model), found), found);
    }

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
    const started = await doctor.jobs.checkUp(caller.person, model.id, {
      parts: ["tests"],
      questions: [],
    });
    if (!started) return no("The model is being looked at already. Ask `job` how that stands.");
    return {
      model: calledOf(model),
      checked: false as const,
      started: true as const,
      of: table
        ? "What is staged on the working copy, against the model as its history has it."
        : "The model as it is. Nothing is staged, so this is a baseline.",
      next: "Ask `job` with `wait` how it stands, then `evaluate` again to read it.",
    };
  },
});
