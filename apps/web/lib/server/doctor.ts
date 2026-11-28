// What the doctor's tools are handed in this app: the records in Convex, reached as the
// server's side; the engine; and the jobs.
//
// The tools themselves are in packages/tools and know none of this.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import {
  accessOf,
  type Doctor,
  differed,
  type Look,
  lensed,
  look,
  type ModelRecord,
  planned,
  pullChecked,
  pullCompared,
  said,
  traced,
  trainingLooked,
} from "@lobotoroboto/tools";
import { ConvexError } from "convex/values";
import { start } from "workflow/api";
import { takenFor } from "@/lib/server/looking";
import { cleanUpAfter, wakeJob } from "@/lib/server/wake";
import { checkUp } from "@/workflows/check-up";
import { diagnose } from "@/workflows/diagnose";
import { fetchModel } from "@/workflows/fetch-model";
import { makeChange } from "@/workflows/make-change";
import { changeOfAKind } from "@/workflows/method";
import { publish } from "@/workflows/publish";
import { train } from "@/workflows/train";
import { convexAsServer } from "./as-server";
import { callEngine, type Whose } from "./engine";
import { need } from "./env";
import { engineIsAJob, stop as stopGpu } from "./gpu";
import { find, personsToken } from "./hub";
import {
  filesAt,
  logOnTheHub,
  lookOnTheHub,
  pullRequestTarget,
  revisionOnTheHub,
} from "./hub-look";
import { nameOf } from "./hugging-face";

/** A model as the engine is told of it: its files, and what kept changes laid over them. */
function asItStands(model: ModelRecord) {
  return {
    repo: model.repo,
    revision: model.revision,
    files: model.files,
    tensors: model.overlays,
  };
}

/**
 * What is known of a model on the Hub before it is fetched. On a laptop the engine says
 * it, of public models only, with nobody's token. In the cloud no engine runs before a
 * model is chosen, and the app asks the Hub, with the person's own `token` where there is
 * one (`personsToken`).
 */
export function lookAt(repo: string, token: string | null = null): Promise<Look> {
  return engineIsAJob() ? lookOnTheHub(repo, token) : callEngine(null, "/look", { repo }, look);
}

/**
 * What the tools are handed when they act for one person. The engine they reach is that
 * person's own: in the cloud, a GPU in their account, one for each of their models.
 */
export function theDoctor(person: string): Doctor {
  /**
   * Whose engine a call is for. A tool does not wait for a GPU: no call does, and a tool
   * says that one is starting (`EngineStarting`).
   */
  const of = (model: ModelRecord): Whose => ({ person, model: model.id });
  const asked = <Shape extends Parameters<typeof callEngine>[3]>(
    model: ModelRecord,
    path: Parameters<typeof callEngine>[1],
    body: unknown,
    shape: Shape,
  ) => callEngine(of(model), path, body, shape);
  return {
    records: {
      async model(person, repo) {
        const convex = await convexAsServer();
        return await convex.query(api.models.named, { person, repo });
      },
      async beginModel(person, seen) {
        const convex = await convexAsServer();
        return await convex.mutation(api.models.begin, {
          person,
          repo: seen.repo,
          revision: seen.revision,
          license: seen.license,
          family: seen.family ?? "",
          parameters: seen.parameters,
          // Where the model's configuration says it: nothing otherwise.
          ...(seen.layers ? { layers: seen.layers } : {}),
          size: seen.size,
          // The records refuse a gated or private one where the engine is not a job.
          access: accessOf(seen),
        });
      },
      async recordLook(person, model, what) {
        const convex = await convexAsServer();
        await convex.mutation(api.looks.record, {
          person,
          model: model as Id<"models">,
          prompt: what.prompt,
          read: what.read,
          next: what.next,
          continuation: what.continuation,
          endedItself: what.ended_itself,
        });
      },
      async recordInside(person, model, seen) {
        const convex = await convexAsServer();
        await convex.mutation(api.insides.record, {
          person,
          model: model as Id<"models">,
          prompt: seen.prompt,
          lens: seen.lens,
          ...(seen.trace
            ? {
                trace: {
                  subject: seen.trace.subject,
                  answer: seen.trace.found.answer,
                  probability: seen.trace.found.probability,
                  blurred: seen.trace.found.corrupted,
                  restored: seen.trace.found.restored,
                  candidates: seen.trace.found.candidates,
                },
              }
            : {}),
        });
      },
      async say(person, model, by, text) {
        const convex = await convexAsServer();
        await convex.mutation(api.looks.say, { person, model: model as Id<"models">, by, text });
      },

      async gpu(person, model) {
        // On a laptop the engine is this computer's own: no GPU is rented for anyone.
        if (!engineIsAJob()) return null;
        const convex = await convexAsServer();
        const shown = await convex.query(api.engines.shownFor, {
          person,
          model: model as Id<"models">,
        });
        // The agent is told how it stands, and not the name it has in the records.
        return shown
          ? { state: shown.state, machine: shown.machine, price: shown.price, since: shown.since }
          : null;
      },
      async checkUp(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.checkups.latestFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async training(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.trainings.latestFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async writeTraining(person, model, training) {
        const convex = await convexAsServer();
        return await convex.mutation(api.trainings.write, {
          person,
          model: model as Id<"models">,
          ...training,
        });
      },
      async askTrain(person, training, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askTrainFor, {
          person,
          training: training as Id<"trainings">,
          ...(again === undefined ? {} : { again }),
        });
      },
      async method(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.methods.latestFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async writeMethod(person, model, method) {
        const convex = await convexAsServer();
        return await convex.mutation(api.methods.write, {
          person,
          model: model as Id<"models">,
          goal: method.goal,
          settings: method.settings,
        });
      },
      async planMerge(person, model, from, goal) {
        const convex = await convexAsServer();
        return await convex.mutation(api.merges.planFor, {
          person,
          model: model as Id<"models">,
          from: from as Id<"models">,
          goal,
        });
      },
      async askMethod(person, method, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askMethodFor, {
          person,
          method: method as Id<"methods">,
          ...(again === undefined ? {} : { again }),
        });
      },
      async stopTraining(person, model) {
        const convex = await convexAsServer();
        return await convex.mutation(api.trainings.stopFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async models(person) {
        const convex = await convexAsServer();
        return await convex.query(api.models.listFor, { person });
      },
      async copyModel(person, model, name, at) {
        const convex = await convexAsServer();
        return await convex.mutation(api.copies.startFor, {
          person,
          model: model as Id<"models">,
          name,
          ...(at === undefined ? {} : { at }),
        });
      },
      async tag(person, model, name, at) {
        const convex = await convexAsServer();
        return await convex.mutation(api.tags.tagFor, {
          person,
          model: model as Id<"models">,
          name,
          ...(at === undefined ? {} : { at }),
        });
      },
      async subscription(person) {
        const convex = await convexAsServer();
        return await convex.query(api.subscriptions.mineFor, { person });
      },
      async sayFacts(person, facts) {
        const convex = await convexAsServer();
        return await convex.mutation(api.facts.sayFor, { person, facts });
      },
      async changeFact(person, fact, to) {
        const convex = await convexAsServer();
        await convex.mutation(api.facts.changeFor, { person, fact: fact as Id<"facts">, ...to });
      },
      async removeFact(person, fact) {
        const convex = await convexAsServer();
        await convex.mutation(api.facts.removeFor, { person, fact: fact as Id<"facts"> });
      },
      async askFacts(person, facts, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askFactsFor, {
          person,
          facts: facts as Id<"facts">[],
          ...(again === undefined ? {} : { again }),
        });
      },
      async askFactChanges(person, rewrites, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askFactChangesFor, {
          person,
          rewrites: rewrites.map((each) => ({
            fact: each.fact as Id<"facts">,
            becomes: each.becomes,
          })),
          ...(again === undefined ? {} : { again }),
        });
      },
      async auditOf(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.cases.historyFor, { person, model: model as Id<"models"> });
      },
      async facts(person) {
        const convex = await convexAsServer();
        return await convex.query(api.facts.listFor, { person });
      },
      async graph(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.graphs.latestFor, { person, model: model as Id<"models"> });
      },
      async factAbout(person, subject, relation) {
        const convex = await convexAsServer();
        return await convex.query(api.facts.aboutFor, { person, subject, relation });
      },
      async writeFact(person, fact) {
        const convex = await convexAsServer();
        return await convex.mutation(api.facts.writeFor, { person, ...fact });
      },
      async writePlan(person, model, fact, goal, found, tests) {
        const convex = await convexAsServer();
        return await convex.mutation(api.plans.write, {
          person,
          model: model as Id<"models">,
          fact: fact as Id<"facts">,
          goal,
          // How sure the model is, written as it will be shown: to four places.
          now: { answer: found.now.answer, sure: found.now.sure.toFixed(4) },
          tensors: found.tensors,
          places: found.places,
          // The tests of the change, as the doctor wrote them. The records refuse a plan
          // without them, in a sentence that says what to give.
          ...(tests.otherWays === undefined ? {} : { otherWays: tests.otherWays }),
          ...(tests.mustKeep === undefined ? {} : { mustKeep: tests.mustKeep }),
        });
      },
      async latestPlan(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.plans.latestFor, { person, model: model as Id<"models"> });
      },
      async planTests(person, plan) {
        const convex = await convexAsServer();
        return await convex.query(api.plans.testsFor, { person, plan: plan as Id<"plans"> });
      },

      // Each asking call hands on the person's words asking again (`again`), where given.
      async askChange(person, plan, check, model, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askChangeFor, {
          person,
          plan: plan as Id<"plans">,
          check,
          model: model as Id<"models">,
          ...(again === undefined ? {} : { again }),
        });
      },
      async askKeep(person, model, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askKeepFor, {
          person,
          model: model as Id<"models">,
          ...(again === undefined ? {} : { again }),
        });
      },
      async askUndo(person, commit, model, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askUndoFor, {
          person,
          commit,
          model: model as Id<"models">,
          ...(again === undefined ? {} : { again }),
        });
      },
      async askRemoveModel(person, model, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askRemoveModelFor, {
          person,
          model: model as Id<"models">,
          ...(again === undefined ? {} : { again }),
        });
      },
      async askPublish(person, model, name, again) {
        const convex = await convexAsServer();
        // Whether the model can be posted at all is asked first, before the person's
        // sign-in is read: they are told the real reason, and not that it ran out.
        const not = await convex.query(api.requests.whyNotPostedFor, {
          person,
          model: model as Id<"models">,
        });
        if (not !== null) throw new ConvexError(not);
        // Where the person's repository goes is their account's name on Hugging Face, as
        // Hugging Face says it to their own sign-in. The records check its form, and the job
        // that posts checks it again with the same sign-in. The doctor's tools raise it as
        // the doctor's, always (`askPublishFor`): what the person raises in the window is
        // answered there.
        const { token } = await convex.action(api.huggingFace.tokenFor, { person });
        const namespace = await nameOf(token);
        return await convex.mutation(api.requests.askPublishFor, {
          person,
          model: model as Id<"models">,
          namespace,
          ...(name === undefined ? {} : { name }),
          ...(again === undefined ? {} : { again }),
        });
      },
      async askPull(person, model, pulled, again) {
        const convex = await convexAsServer();
        const { request } = await convex.mutation(api.requests.askPullFor, {
          person,
          model: model as Id<"models">,
          revision: pulled.revision,
          files: pulled.files,
          merged: pulled.merged,
          ...(again === undefined ? {} : { again }),
        });
        return request;
      },
      async askPullIn(person, model, pulled, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askPullInFor, {
          person,
          model: model as Id<"models">,
          revision: pulled.revision,
          files: pulled.files,
          tensors: pulled.tensors,
          merged: pulled.merged,
          told: pulled.told,
          ...(again === undefined ? {} : { again }),
        });
      },
      async askPullRequest(person, model, to, again) {
        const convex = await convexAsServer();
        // As for a push: the real reason it cannot go is said first.
        const not = await convex.query(api.requests.whyNotPostedFor, {
          person,
          model: model as Id<"models">,
        });
        if (not !== null) throw new ConvexError(not);
        // Whether the repository is public, as Hugging Face tells the person's own sign-in:
        // the yes says who can read what goes. What it holds the engine checks before sending.
        const { token } = await convex.action(api.huggingFace.tokenFor, { person });
        const target = await pullRequestTarget(to, token);
        const asked = await convex.mutation(api.requests.askPullRequestFor, {
          person,
          model: model as Id<"models">,
          to,
          readByAll: target.public,
          ...(again === undefined ? {} : { again }),
        });
        return { ...asked, public: target.public };
      },
      async publication(person, model) {
        const convex = await convexAsServer();
        const found = await convex.query(api.publications.latestFor, {
          person,
          model: model as Id<"models">,
        });
        return found
          ? {
              state: found.state,
              line: found.line,
              repo: found.repo,
              url: found.url,
              current: found.current,
              pullRequest: found.pullRequest,
              draft: found.draft,
            }
          : null;
      },
      async waiting(person) {
        const convex = await convexAsServer();
        return await convex.query(api.requests.waitingFor, { person });
      },
      async requests(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.requests.aboutFor, { person, model: model as Id<"models"> });
      },
      async answer(person, request, yes, words, agent) {
        const convex = await convexAsServer();
        // The records read the request's name themselves, and refuse one that is no
        // request's in a sentence that says what to send.
        const said = await convex.mutation(api.requests.answerFor, {
          person,
          request,
          yes,
          words,
          ...(agent === undefined ? {} : { agent }),
        });
        // What comes after an answer that was taken is the app's to do, and never turns it
        // into a fault: told "something went wrong" after a yes that was taken, an agent
        // would pass it on again. A job that is not woken finds the answer itself, as it
        // looks at the records every few seconds.
        try {
          // The job that waits on the request is told at once, as after a press in the
          // window. It asks the records itself how the request stands.
          const id = request as Id<"requests">;
          const stands = await convex.query(api.requests.state, { person, request: id });
          await wakeJob(person, request, stands);
        } catch (error) {
          console.error("The job that waits on an answered request was not woken", error);
        }
        // A yes that removed a model ended its GPU: the job that cancels it on Hugging Face
        // and has the engine forget what the model left in its store is started now, as
        // after a press in the window (app/api/after-yes).
        if (said.approved && said.cancel !== undefined) {
          await cleanUpAfter(person).catch((error: unknown) => {
            console.error("The clean-up after a removal was not started", error);
          });
        }
        return said;
      },

      async table(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.table.onFor, { person, model: model as Id<"models"> });
      },
      async throwAway(person, model) {
        const convex = await convexAsServer();
        return await convex.mutation(api.table.throwAwayFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async history(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.commits.listFor, { person, model: model as Id<"models"> });
      },

      async between(person, model, from, to) {
        const convex = await convexAsServer();
        return await convex.query(api.commits.betweenFor, {
          person,
          model: model as Id<"models">,
          ...(from === undefined ? {} : { from }),
          ...(to === undefined ? {} : { to }),
        });
      },

      async openCase(person, model, complaint) {
        const convex = await convexAsServer();
        return await convex.mutation(api.cases.openFor, {
          person,
          model: model as Id<"models">,
          complaint,
        });
      },
      async caseOf(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.cases.briefFor, { person, model: model as Id<"models"> });
      },
    },
    engine: {
      look: async (repo) => await lookAt(repo, await personsToken(person)),
      // A revision on the Hub, as the person's own sign-in sees it where the engine runs in
      // their account, and as everyone sees it elsewhere. Nothing is fetched.
      revisionOf: async (repo, revision) =>
        await revisionOnTheHub(repo, revision, await personsToken(person)),
      filesOf: async (repo, revision) => await filesAt(repo, revision, await personsToken(person)),
      checkPull: (model, revision, files) =>
        asked(model, "/pull/check", { model: asItStands(model), revision, files }, pullChecked),
      // The newer revision's files are fetched with the person's own access where the engine
      // runs in their account (the engine sends it only there), and with nobody's elsewhere.
      async comparePull(model, revision, files) {
        const token = await personsToken(person);
        return await callEngine(
          of(model),
          "/pull/compare",
          {
            model: asItStands(model),
            revision,
            files: files.map((each) => ({
              path: each.path,
              size: each.size,
              ...(each.sha256 === null ? {} : { sha256: each.sha256 }),
              ...(/^[0-9a-f]{40}$/.test(each.blob) ? { blob: each.blob } : {}),
            })),
          },
          pullCompared,
          token === null ? {} : { hubToken: token },
        );
      },
      logAt: async (repo, revision) =>
        await logOnTheHub(repo, revision, await personsToken(person)),
      say: (model, prompt, options) =>
        asked(model, "/say", { model: asItStands(model), prompt, ...options }, said),
      async plan(model, fact) {
        const found = await asked(model, "/plan", { model: asItStands(model), ...fact }, planned);
        return {
          now: { answer: found.answer, sure: found.sure },
          places: found.places,
          tensors: found.tensors,
          ...(found.mixing === undefined ? {} : { mixing: found.mixing }),
          ...(found.language_model_only === undefined
            ? {}
            : { languageModelOnly: found.language_model_only }),
        };
      },
      lens: (model, prompt, top) =>
        asked(model, "/lens", { model: asItStands(model), prompt, top }, lensed),
      trace: (model, prompt, subject) =>
        asked(model, "/trace", { model: asItStands(model), prompt, subject }, traced),
      lookAtTraining: (model, data, rank, aim) =>
        asked(
          model,
          "/train/look",
          { model: asItStands(model), data, rank, ...(aim === "forget" ? { aim } : {}) },
          trainingLooked,
        ),
      differ: (model, tensors) =>
        asked(
          model,
          "/diff",
          {
            model: asItStands(model),
            tensors: tensors.map((each) => ({
              name: each.name,
              before: each.from,
              after: each.to,
            })),
          },
          differed,
        ),
    },
    jobs: {
      async fetchModel(person, model, repo, revision) {
        await start(fetchModel, [{ person, model, repo, revision }]);
      },
      async makeChange(person, model, request) {
        await start(makeChange, [{ person, model, request }]);
      },
      async train(person, model, request) {
        await start(train, [{ person, model, request }]);
      },
      async method(person, model, request) {
        await start(changeOfAKind, [{ person, model, request }]);
      },
      async publish(person, model, request) {
        await start(publish, [{ person, model, request }]);
      },
      async diagnose(person, model, how) {
        return await takenFor(person, model, "diagnose", (run) =>
          start(diagnose, [{ person, model, run, ...how }]),
        );
      },
      async checkUp(person, model, how) {
        return await takenFor(person, model, "check-up", (run) =>
          start(checkUp, [{ person, model, run, ...how }]),
        );
      },
    },
    gpus: {
      runs: engineIsAJob() ? "hugging face" : "here",
      async stop(person, model) {
        if (!engineIsAJob()) return { stopped: false, why: "No GPU is rented here." };
        const convex = await convexAsServer();
        const shown = await convex.query(api.engines.shownFor, {
          person,
          model: model as Id<"models">,
        });
        if (!shown) return { stopped: false, why: "No GPU runs for this model." };
        return await stopGpu(person, shown.engine);
      },
    },
    hub: { find: (query) => find(query, person) },
    // The window is always opened at its one address.
    window: (path) => new URL(path, need("NEXT_PUBLIC_SITE_URL")).toString(),
  };
}
