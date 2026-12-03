// A pull: bringing a model the person holds up to a newer revision of its repository on the
// Hub, as git's pull brings a branch up to its remote (docs/design.md, "Git for weights"). It closes the loop of a pull request: branch, commit, pull request,
// merge on Hugging Face, pull, go on.
//
// It is offered where it is true without mixing numbers: every file of the newer revision
// is the model's own file as it was, or, byte for byte, the file this model's history makes
// of it. Then nothing of the weights changes: a change the revision now holds as its own no
// longer lies over it, and the others stay laid over. Everything else is refused in a
// sentence that says what is not offered yet. The app compares the files that are not
// weights by git's own names on the Hub; the engine compares the weights by their sha256,
// building what this model's history makes of them (posting.py, `check_pull`).

import type { Caller, Doctor, HubFile, ModelRecord, ToldCommit } from "./doctor";
import { calledOf } from "./doctor";
import { shortHash } from "./git";
import { ASK_THEM } from "./operate";
import { readRepositoryLog } from "./repository-log";
import type { FileRecord } from "./shapes";
import { spendingFor } from "./spending";
import { toldLine } from "./told";

/**
 * The newer revision's files with the sha256 each holds, where the Hub's records can say it
 * without the bytes: an LFS file's own, and a small file's the model has already where git's
 * name for it did not change. Or the sentence that says why it is not offered.
 */
export function filesForPull(
  repo: string,
  to: string,
  own: readonly FileRecord[],
  before: readonly HubFile[],
  after: readonly HubFile[],
): { files: FileRecord[] } | { why: string } {
  const was = new Map(before.map((each) => [each.path, each]));
  const mine = new Map(own.map((each) => [each.path, each]));
  const paths = (list: Iterable<{ path: string }>) => [...list].map((each) => each.path).sort();
  if (paths(after).join("\n") !== paths(own).join("\n")) {
    return {
      why: `${repo} at ${shortHash(to)} does not hold the same files as the revision this model was cloned at. A pull is offered only where it does. Nothing was asked.`,
    };
  }
  const files: FileRecord[] = [];
  for (const each of [...after].sort((a, b) => (a.path < b.path ? -1 : 1))) {
    const held = mine.get(each.path);
    if (!held) continue;
    if (each.sha256 !== null) {
      files.push({ path: each.path, size: each.size, sha256: each.sha256 });
      continue;
    }
    // A small file: the Hub records git's name for it, and the model holds its sha256.
    const old = was.get(each.path);
    if (!old || old.blob === "" || old.blob !== each.blob) {
      return {
        why: `${repo} at ${shortHash(to)} changed ${each.path}. A pull is offered only where every file other than the weights is as it was: what else changed is not brought in yet. Nothing was asked.`,
      };
    }
    files.push(held);
  }
  return { files };
}

/** Pulls a model: compares the newer revision, and asks the person's yes where it is offered. */
export async function pullModel(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  revision: string | undefined,
  again: string | undefined,
  cap?: number,
) {
  const called = calledOf(model);
  const no = (why: string) => ({ model: called, pulled: false as const, why });
  const newer = await doctor.engine.revisionOf(model.repo, revision ?? null);
  if (newer.revision === model.revision) {
    const which = revision === undefined ? "newest revision" : "revision you named";
    return no(`${called} is at its repository's ${which} already (${shortHash(newer.revision)}).`);
  }
  const before = await doctor.engine.filesOf(model.repo, model.revision);
  const planned = filesForPull(model.repo, newer.revision, model.files, before, newer.files);
  // Anything else than this model's own merged work: what others merged comes in.
  if ("why" in planned) return await pullIn(doctor, caller, model, newer, again, cap);
  const checked = await doctor.engine.checkPull(model, newer.revision, planned.files);
  if (checked.unexplained.length > 0) return await pullIn(doctor, caller, model, newer, again, cap);
  const request = await doctor.records.askPull(
    caller.person,
    model.id,
    { revision: newer.revision, files: planned.files, merged: checked.merged },
    again,
  );
  return {
    model: called,
    asked: true as const,
    request,
    pull_to: `${model.repo} at ${shortHash(newer.revision)}`,
    merged: checked.merged.length,
    kept: checked.kept.length,
    changes:
      "Nothing of the weights: every file of that revision holds this model as its log has it. A change it holds as its own no longer lies over it; the rest stay laid over. One commit, which can be reverted.",
    next: `${ASK_THEM} Then \`log\` shows the pull as a commit.`,
  };
}

/**
 * What the repository's log tells of the commits that came with a newer revision: those its
 * log there tells that its log at this model's revision did not, and that are not this
 * model's own. Nothing where the newer revision holds no log. A file of it that is not ours
 * is left unread, and said.
 */
async function toldOf(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  to: string,
): Promise<{ told: ToldCommit[] | null; why: string | null }> {
  const there = await doctor.engine.logAt(model.repo, to);
  if (there.length === 0) return { told: null, why: null };
  const read = await readRepositoryLog(there);
  const before = await readRepositoryLog(await doctor.engine.logAt(model.repo, model.revision));
  const known = new Set<string>(before.commits.map((each) => each.hash));
  for (const commit of await doctor.records.history(caller.person, model.id)) {
    if (commit.hash) known.add(commit.hash);
  }
  const told = read.commits.filter((each) => !known.has(each.hash));
  const odd = read.notOurs.length;
  return {
    told: told.length === 0 ? null : told,
    why:
      odd === 0
        ? null
        : `${toldLine(told.length === 0 ? null : told)} ${odd} ${odd === 1 ? "file" : "files"} of its log ${odd === 1 ? "does" : "do"} not read as LobotoRoboto's: left unread.`,
  };
}

/**
 * A pull that brings in what others merged: the engine reads the newer revision tensor by
 * tensor. A tensor both changed is refused before anything is asked, naming this model's
 * commit; anything else that cannot be brought in truthfully, in the engine's sentence.
 * Otherwise the person is asked, and a job stages what comes in for the full check-up.
 */
async function pullIn(
  doctor: Doctor,
  caller: Caller,
  model: ModelRecord,
  newer: { revision: string; files: HubFile[] },
  again: string | undefined,
  cap: number | undefined,
) {
  const called = calledOf(model);
  const no = (why: string) => ({ model: called, pulled: false as const, why });
  const at = `${model.repo} at ${shortHash(newer.revision)}`;
  // Where a GPU is rented, it names it, its price and the most it may spend (2026-11-30).
  const spent = await spendingFor(doctor, caller.person, model.id, cap, "This pull");
  if ("why" in spent) return no(`${spent.why} Nothing was asked.`);
  const compared = await doctor.engine.comparePull(model, newer.revision, newer.files);
  const [first] = compared.collisions;
  if (first) {
    // The commit that made the tensor what this model has: the newest that names it.
    const commits = await doctor.records.history(caller.person, model.id);
    const by = commits.find((each) => each.tensors.includes(first.tensor));
    const named = by
      ? `its commit ${shortHash(by.hash) ?? by.id} (${JSON.stringify(by.goal)})`
      : "an earlier commit of it";
    const more = compared.collisions.length - 1;
    return no(
      `Not pulled: ${at} changed ${first.tensor}${more > 0 ? `, and ${more} more,` : ""} which this model changed too, in ${named}. A pull does not combine a tensor both sides changed, as a merge does. Revert that commit first, or keep this model where it is. Nothing was asked.`,
    );
  }
  if (compared.coming.length === 0) {
    return no(
      `${at} changed no tensor this model does not hold already, only files that come along: a pull of those alone is not offered yet. Nothing was asked.`,
    );
  }
  const { told, why } = await toldOf(doctor, caller, model, newer.revision);
  const asked = await doctor.records.askPullIn(
    caller.person,
    model.id,
    {
      revision: newer.revision,
      files: compared.files,
      tensors: compared.coming,
      merged: compared.merged,
      told,
    },
    again,
    ...(spent.spending ? [spent.spending] : []),
  );
  // The job only waits until the person has answered. It can do nothing before a yes.
  await doctor.jobs.method(caller.person, model.id, asked.request);
  const tensors = compared.coming.length;
  return {
    model: called,
    asked: true as const,
    request: asked.request,
    pull_to: at,
    comes_in: `${tensors} ${tensors === 1 ? "tensor" : "tensors"} the repository's newer revision changed, in ${asked.layers} ${asked.layers === 1 ? "layer" : "layers"}${asked.outside > 0 ? `, and ${asked.outside} in no layer` : ""}, come in whole. This model's own commits stay laid over it${compared.merged.length > 0 ? `; ${compared.merged.length} of its changes that revision holds as its own already` : ""}.`,
    told: why ?? toldLine(told),
    ...(asked.refusesLess
      ? {
          refuses_less:
            "The repository's log labels a commit that came as made to refuse less: this pull is never committed by itself, only by the person's own answer in a form their app shows, and it is labelled as refusing less from then on.",
        }
      : {}),
    kept: asked.refusesLess
      ? "Never by itself. After the full check-up (`evaluate`, every part) only the person commits it: `operate` with `keep_anyway` asks them in a form their app shows, never in typed words."
      : "If the full check-up after it finds nothing, with the tests of this model's own commits asked again. You run it: `evaluate`, with every part.",
    next: `${ASK_THEM} One yes is all it takes to stage it. Ask \`job\` how it stands, then run \`evaluate\` with every part.`,
  };
}
