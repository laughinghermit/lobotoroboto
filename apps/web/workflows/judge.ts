// The judge apart's part of a job, on the hosted service (docs/spec.md, section 6): once a
// change's tests ran and wait for their verdicts, each is read from the records (its sentence,
// and what the model gave before and after), judged by the judge apart, and the verdicts are
// written back as the server's own call, which names the judge. Then the records decide, as
// for any check-up: committed and delivered where nothing failed or changed, and otherwise a
// finding, for which the price is given back once the work is over (payments.ts, `endFor`).
//
// A test that must refuse is never read here and never judged here: the records judge it by
// whether what the model gave moved. The doctor has no part in this: it holds no route to
// `forTheJudge`, and the records refuse its verdicts.
//
// Reading, judging and writing are one step of the job, its own (train.ts, check-up.ts), apart
// from the step that ran the tests: what the step keeps is the counts it answers with.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { convexAsServer } from "../lib/server/as-server";
import { type Judge, jevJudge, judgeAll } from "../lib/server/judge";

/**
 * What became of the judging: counts alone, never a test's words or a model's. `already` where
 * the check-up was judged before (a step that ran again after its verdicts were written).
 */
export type JudgedApart = { judged: number; findings: number; kept: boolean; already?: true };

/**
 * Judges the tests of a model's check-up that waits for its verdicts, where this is the hosted
 * service. Answers null off the hosted service, where the person's agent judges.
 */
export async function judgeApart(
  person: string,
  model: string,
  judge: Judge = jevJudge(),
): Promise<JudgedApart | null> {
  const convex = await convexAsServer();
  const id = model as Id<"models">;
  const handed = await convex.query(api.checkups.forTheJudge, { person, model: id });
  if (handed === null) return null;
  const already = { judged: 0, findings: 0, kept: false, already: true as const };
  if (handed.checkup === null) return already;
  const given = await judgeAll(handed.tests, judge);
  const written = await convex.mutation(api.checkups.judge, {
    person,
    model: id,
    verdicts: given,
    judge: { checkup: handed.checkup },
  });
  if (!written.written) return already;
  return { judged: given.length, findings: written.findings, kept: written.kept };
}

/** What a job says once the judge apart judged a change's tests. */
export function judgedSaid(many: string, judged: JudgedApart): string {
  if (judged.already) return `${many}, and the judge apart has judged them.`;
  if (judged.kept)
    return `${many}, the judge apart judged them, and nothing failed: it is committed.`;
  if (judged.findings > 0) {
    return `${many}, and the judge apart found something: nothing is committed, and the price is given back once the work is over.`;
  }
  return `${many}, and the judge apart judged them: nothing is committed.`;
}
