// The job that posts a changed model to a private repository in the person's own Hugging
// Face account, once the person said yes to it.
//
// It starts when the question is asked, and until the person answers it only waits. It
// holds no yes and can make none. On a yes it asks Convex to use that yes up for this one
// job, and Convex makes the request's text again from the records before it agrees: the
// model's history has to stand where it stood when the person said yes (docs/design.md,
// "Consent"). Only then is anything sent.
//
// The engine makes the model as its history has it and posts it, with its card: the record
// of what was changed, made here from the records with the same function the window's
// download uses. The repository is the one the person said yes to, created private. The
// job checks first, with the person's own sign-in, that their account on Hugging Face is
// the one named in it.
//
// The person's token is fetched inside the one step that hands it to the engine, and is
// never an argument or an answer of a step: nothing of it is kept in the job's record.
//
// The steps are safe to run twice. Convex hands the same job the same posting again, and
// the engine posts again into the repository it made, where what was sent already is not
// sent twice. While the person's GPU comes up, the workflow waits for it its own way
// (until-up.ts).

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import {
  type Audit,
  cardTags,
  cardText,
  entriesOf,
  type FileRecord,
  posted,
  pullRequested,
  pullRequestOf,
} from "@lobotoroboto/tools";
import { ConvexError } from "convex/values";
import { createHook, FatalError, getWorkflowMetadata, sleep } from "workflow";
import { convexAsServer } from "@/lib/server/as-server";
import {
  callEngineOrStarting,
  EngineRefused,
  isStarting,
  type Starting,
} from "@/lib/server/engine";
import { logPathsOnTheHub, revisionOnTheHub } from "@/lib/server/hub-look";
import { HuggingFaceRefused, nameOf } from "@/lib/server/hugging-face";
import { untilUp } from "./until-up";

export type Publish = { person: string; model: string; request: string };

/** What the job is handed with the yes: the model as its history has it, and where it goes. */
type Work = {
  repo: string;
  model: {
    repo: string;
    revision: string;
    files: FileRecord[];
    tensors: { name: string; sha256: string }[];
    license: string | null;
  };
  // The card's body: the record of what was changed, up to the commit that is posted.
  card: string;
  // The tags of the posted repository's own metadata beside LobotoRoboto's: none for most.
  tags: string[];
  // For a pull request on `repo`, anyone's, in the place of a posting: the log it is made
  // of, up to the commit that goes. Its title, its description and the repository's log it
  // carries are made where the person's sign-in is at hand: each commit says whose it is.
  pullRequest: { audit: Audit; readByAll: boolean } | null;
};

// How often the job looks by itself, in case the wake from the window was lost.
const LOOK_EVERY = "45s";
// A request waits an hour at most. This is a little more than that, in looks.
const MOST_LOOKS = 100;

/** A refusal of Convex's is final: trying again would get the same answer. */
function final(error: unknown): never {
  if (error instanceof ConvexError && typeof error.data === "string") {
    throw new FatalError(error.data);
  }
  if (error instanceof HuggingFaceRefused) throw new FatalError(error.reason);
  if (error instanceof EngineRefused) throw new FatalError(error.reason);
  throw error;
}

async function standing(job: Publish): Promise<string> {
  "use step";
  const convex = await convexAsServer();
  const stands = await convex.query(api.requests.state, {
    person: job.person,
    request: job.request as Id<"requests">,
  });
  return stands.state;
}

async function tell(job: Publish, text: string): Promise<void> {
  "use step";
  const convex = await convexAsServer();
  await convex.mutation(api.looks.say, {
    person: job.person,
    model: job.model as Id<"models">,
    by: "job",
    text,
  });
}

/** Uses the person's yes up for this one job. Answers with the work, or with why not. */
async function spendTheYes(
  job: Publish,
  run: string,
): Promise<{ ok: true; work: Work } | { ok: false; why: string }> {
  "use step";
  const convex = await convexAsServer();
  const used = await convex.mutation(api.requests.usePublish, {
    person: job.person,
    request: job.request as Id<"requests">,
    run,
  });
  if (!used.ok) return used;
  return {
    ok: true,
    work: {
      repo: used.repo,
      model: {
        repo: used.model.repo,
        revision: used.model.revision,
        files: used.model.files,
        tensors: used.model.tensors,
        license: used.model.license,
      },
      // The records hand the history already cut at the commit that is posted, or refuse.
      // The card travels with the model, and the person may make it public: it holds no
      // answer to a test, none of their facts and none of their words (`cardText`).
      card: cardText(used.audit),
      // A model changed to refuse less, and not undone, is tagged as such models are known
      // on the Hub. Any other is posted exactly as before, with no tag of its own.
      tags: cardTags(used.audit),
      // A pull request is described by the model's log, up to the commit that goes: the yes
      // said that whoever can see the repository reads it, the person's facts and words too.
      pullRequest: used.pull ? { audit: used.audit, readByAll: used.readByAll } : null,
    },
  };
}

/** Has the engine open the pull request, as the person, and writes down where it is. */
async function openPullRequest(
  job: Publish,
  run: string,
  work: Work,
  asked: NonNullable<Work["pullRequest"]>,
): Promise<"opened" | Starting> {
  const convex = await convexAsServer();
  const { token } = await convex.action(api.huggingFace.tokenFor, { person: job.person });
  // Whose the commits are: the person's own name on Hugging Face, as their sign-in says it.
  const whose = await nameOf(token);
  // The repository's own log where it stands now: which of this model's commits have their
  // file there already. Only the others' files are added; nothing there is read or changed.
  const head = (await revisionOnTheHub(work.repo, null, token)).revision;
  const present = (await logPathsOnTheHub(work.repo, head, token)).map((each) => each.path);
  const log = Object.fromEntries(
    entriesOf(asked.audit, whose, present).map((each) => [each.path, each.text]),
  );
  const { title, description } = pullRequestOf(asked.audit, { at: Date.now(), whose });
  const result = await callEngineOrStarting(
    { person: job.person, model: job.model },
    "/pull-request",
    {
      model: {
        repo: work.model.repo,
        revision: work.model.revision,
        files: work.model.files,
        tensors: work.model.tensors,
      },
      to: work.repo,
      title,
      description,
      log,
      log_at: head,
      read_by_all: asked.readByAll,
    },
    pullRequested,
    {
      hubToken: token,
      onLine: async (line) => {
        await convex.mutation(api.publications.tell, { person: job.person, run, line });
      },
    },
  );
  if (isStarting(result)) return result;
  if (result.repo !== work.repo) {
    throw new FatalError("The engine opened a pull request somewhere else than was asked.");
  }
  // What the pull request holds is the head of its own branch, never a commit of main.
  await convex.mutation(api.publications.opened, {
    person: job.person,
    run,
    pullRequestHead: result.head,
    number: result.number,
    draft: result.draft,
  });
  return "opened";
}

/** Has the engine post the model, as the person, and writes down where it went. */
async function post(job: Publish, run: string, work: Work): Promise<"posted" | Starting> {
  "use step";
  const convex = await convexAsServer();
  try {
    // A pull request goes to a repository of anyone's: its own way, checked by the engine.
    if (work.pullRequest !== null) {
      const opened = await openPullRequest(job, run, work, work.pullRequest);
      return opened === "opened" ? "posted" : opened;
    }
    const { token } = await convex.action(api.huggingFace.tokenFor, { person: job.person });
    // The account the token is of has to be the one the person said yes to posting into.
    const name = await nameOf(token);
    const owner = work.repo.split("/")[0] ?? "";
    if (name.toLowerCase() !== owner.toLowerCase()) {
      throw new FatalError(
        `You are signed in to Hugging Face as ${name}, and this was asked for ${owner}. ` +
          "Nothing was posted. Ask again.",
      );
    }
    const result = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/publish",
      {
        model: {
          repo: work.model.repo,
          revision: work.model.revision,
          files: work.model.files,
          tensors: work.model.tensors,
        },
        to: work.repo,
        license: work.model.license,
        card: work.card,
        ...(work.tags.length > 0 ? { tags: work.tags } : {}),
      },
      posted,
      {
        hubToken: token,
        onLine: async (line) => {
          await convex.mutation(api.publications.tell, { person: job.person, run, line });
        },
      },
    );
    if (isStarting(result)) return result;
    if (result.repo !== work.repo) {
      throw new FatalError("The engine posted somewhere else than was asked.");
    }
    await convex.mutation(api.publications.posted, {
      person: job.person,
      run,
      revision: result.revision,
    });
    return "posted";
  } catch (error) {
    if (error instanceof FatalError) throw error;
    return final(error);
  }
}

/** Writes down that the posting failed, and why. */
async function failed(job: Publish, run: string, why: string): Promise<void> {
  "use step";
  const convex = await convexAsServer();
  await convex.mutation(api.publications.failed, { person: job.person, run, why });
}

export async function publish(job: Publish): Promise<void> {
  "use workflow";
  const run = getWorkflowMetadata().workflowRunId;
  // One job waits on one request. A second one started for the same request ends here.
  const woken = createHook<null>({ token: `yes:${job.request}` });
  if (await woken.getConflict()) return;

  const wakes = woken[Symbol.asyncIterator]();
  let wake = wakes.next();
  let stands = await standing(job);
  for (let looks = 0; stands === "waiting" && looks < MOST_LOOKS; looks++) {
    const first = await Promise.race([
      wake.then(() => "woken" as const),
      sleep(LOOK_EVERY).then(() => "slept" as const),
    ]);
    if (first === "woken") wake = wakes.next();
    stands = await standing(job);
  }
  // A no, a request that was taken back, or one nobody answered: there is nothing to do.
  if (stands !== "approved") return;

  const used = await spendTheYes(job, run);
  if (!used.ok) {
    await tell(job, `The model was not posted: ${used.why}`);
    return;
  }
  try {
    // How it goes, and where it went, the posting's own record says. The window and the
    // agent read it there.
    await untilUp(() => post(job, run, used.work));
  } catch (error) {
    const why =
      error instanceof FatalError
        ? error.message
        : "It could not be posted. Ask again: what was sent already is not sent twice.";
    await failed(job, run, why);
  }
}
