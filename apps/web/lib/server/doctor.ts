// What the doctor's tools are handed in this app: the records in Convex, reached as the
// server's side; the engine; and the jobs.
//
// The tools themselves are in packages/tools and know none of this.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import {
  aboutText,
  accessOf,
  type Doctor,
  differed,
  type Look,
  look,
  type ModelRecord,
  pullChecked,
  pullCompared,
  shownBack,
  trainingLooked,
} from "@lobotoroboto/tools";
import { ConvexError } from "convex/values";
import { start } from "workflow/api";
import { takenFor } from "@/lib/server/looking";
import { SKILL_FILES } from "@/lib/server/skills.generated";
import { cleanUpAfter, wakeJob } from "@/lib/server/wake";
import { checkUp } from "@/workflows/check-up";
import { fetchModel } from "@/workflows/fetch-model";
import { changeOfAKind } from "@/workflows/method";
import { publish } from "@/workflows/publish";
import { train } from "@/workflows/train";
import { convexAsServer } from "./as-server";
import { callEngine, EngineRefused, type Whose } from "./engine";
import { need } from "./env";
import { engineIsAJob, stop as stopGpu } from "./gpu";
import { find, personsToken } from "./hub";
import {
  dataOnTheHub,
  filesAt,
  logOnTheHub,
  lookOnTheHub,
  pullRequestTarget,
  revisionOnTheHub,
} from "./hub-look";
import { HuggingFaceRefused, machines, nameOf } from "./hugging-face";

// The language example's recipe, for a plan that reads a data set's text alone (a shrink's).
const LANGUAGE_RECIPE = SKILL_FILES["train/recipes/language.py"] ?? "";

// The train skill's example recipes, by their path among the skill's files: the very bytes the
// door serves, which an agent's `examine` may ask a model by.
const EXAMPLES = Object.fromEntries(
  Object.entries(SKILL_FILES).filter(([path]) => path.startsWith("train/recipes/")),
);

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
          // For a pipeline, how many of them its denoiser's, where its headers were read.
          ...(seen.denoiser_parameters ? { denoiserParameters: seen.denoiser_parameters } : {}),
          // Where the model's configuration says it: nothing otherwise.
          ...(seen.layers ? { layers: seen.layers } : {}),
          size: seen.size,
          // The records refuse a gated or private one where the engine is not a job.
          access: accessOf(seen),
          // Only its own code opens it: a plain fact, kept in its record and told in its log.
          ...(seen.runs_own_code ? { runsOwnCode: true as const } : {}),
          // Its raw facts, as the tools write them, for an agent to write its recipe from.
          ...(seen.facts ? { about: aboutText(seen.facts) } : {}),
        });
      },
      async recordLook(person, model, asked) {
        const convex = await convexAsServer();
        // What was asked by a recipe's `show`, and what came: its words, or that it was a
        // picture (2026-11-30). The window reads it as what was asked and how it went on.
        await convex.mutation(api.looks.record, {
          person,
          model: model as Id<"models">,
          prompt: asked.input,
          read: [],
          next: [],
          continuation: asked.picture ? "(a picture)" : asked.sound ? "(a sound)" : asked.output,
          endedItself: false,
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
        // The agent is told how it stands, and not the name it has in the records: where it
        // runs under a yes with a cap, the cap and what was spent under it too.
        return shown
          ? {
              state: shown.state,
              machine: shown.machine,
              price: shown.price,
              since: shown.since,
              ...(shown.state === "failed"
                ? { failed: shown.failed }
                : { cap: shown.cap, spent: shown.spent }),
            }
          : null;
      },
      async checkUp(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.checkups.latestFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async judge(person, model, verdicts, agent) {
        const convex = await convexAsServer();
        return await convex.mutation(api.checkups.judge, {
          person,
          model: model as Id<"models">,
          verdicts,
          agent,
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
        const { tests, ...rest } = training;
        return await convex.mutation(api.trainings.write, {
          person,
          model: model as Id<"models">,
          ...rest,
          ...(tests
            ? {
                tests: tests.map(({ fact, ...test }) => ({
                  ...test,
                  ...(fact ? { fact: fact as Id<"facts"> } : {}),
                })),
              }
            : {}),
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
      async retryTraining(person, model, how) {
        const convex = await convexAsServer();
        return await convex.mutation(api.trainings.retry, {
          person,
          model: model as Id<"models">,
          ...how,
        });
      },
      async askGpu(person, model, gpu, cap, again) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askGpuFor, {
          person,
          model: model as Id<"models">,
          gpu,
          cap,
          ...(again === undefined ? {} : { again }),
        });
      },
      async askDeleteAccount(person) {
        const convex = await convexAsServer();
        return await convex.mutation(api.requests.askDeleteAccountFor, { person });
      },
      async method(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.methods.latestFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async planMerge(person, model, from, goal, spending) {
        const convex = await convexAsServer();
        return await convex.mutation(api.merges.planFor, {
          person,
          model: model as Id<"models">,
          from: from as Id<"models">,
          goal,
          ...(spending ?? {}),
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
      async shareReport(person, model, fingerprint, at, words) {
        const convex = await convexAsServer();
        return await convex.mutation(api.reports.shareFor, {
          person,
          model: model as Id<"models">,
          fingerprint,
          ...(at === undefined ? {} : { at }),
          ...(words === undefined ? {} : { words }),
        });
      },
      async reportsOff(person, model, at) {
        const convex = await convexAsServer();
        return await convex.mutation(api.reports.offFor, {
          person,
          model: model as Id<"models">,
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
      async standing(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.checkups.standingFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async recipeOf(person, model) {
        const convex = await convexAsServer();
        return await convex.query(api.checkups.recipeOfFor, {
          person,
          model: model as Id<"models">,
        });
      },
      async writeFact(person, fact) {
        const convex = await convexAsServer();
        return await convex.mutation(api.facts.writeFor, { person, ...fact });
      },
      // Each asking call hands on the person's words asking again (`again`), where given.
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
      async askPullIn(person, model, pulled, again, spending) {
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
          ...(spending ?? {}),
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
      async answer(person, request, yes, words, agent, form) {
        const convex = await convexAsServer();
        // The records read the request's name themselves, and refuse one that is no
        // request's in a sentence that says what to send.
        const said = await convex.mutation(api.requests.answerFor, {
          person,
          request,
          yes,
          words,
          ...(agent === undefined ? {} : { agent }),
          ...(form === undefined ? {} : { form }),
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
        // A yes that removed a model, or deleted the account, ended its GPUs: the job that
        // cancels them on Hugging Face and has the engine forget what the models left in its
        // store is started now (workflows/clean-up.ts).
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
      show: (model, recipe, inputs) =>
        asked(
          model,
          "/show",
          { model: asItStands(model), recipe, inputs: inputs.map((text) => ({ text })) },
          shownBack,
        ),
      lookAtTraining: (model, data, rank, aim, attention, recipe, tests) =>
        asked(
          model,
          "/train/look",
          {
            model: asItStands(model),
            data,
            rank,
            recipe: recipe ?? LANGUAGE_RECIPE,
            ...(aim === "forget" ? { aim } : {}),
            ...(attention ? { attention } : {}),
            // Each test's input is tried on the recipe's `show` before anyone is asked.
            ...(tests && tests.length > 0
              ? {
                  tests: tests.map((test) => ({
                    ...("text" in test.input ? { text: test.input.text } : { row: test.input.row }),
                    must_refuse: test.mustRefuse === true,
                  })),
                }
              : {}),
          },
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
      async train(person, model, request) {
        await start(train, [{ person, model, request }]);
      },
      async method(person, model, request) {
        await start(changeOfAKind, [{ person, model, request }]);
      },
      async publish(person, model, request) {
        await start(publish, [{ person, model, request }]);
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
      // The machine a plan names: the records pick it from what Hugging Face offers now.
      async machineFor(person, model) {
        if (!engineIsAJob()) return null;
        let offered: Awaited<ReturnType<typeof machines>>;
        try {
          offered = await machines();
        } catch (error) {
          if (error instanceof HuggingFaceRefused) throw new EngineRefused(error.reason);
          throw error;
        }
        const convex = await convexAsServer();
        return await convex.query(api.engines.machineFor, {
          person,
          model: model as Id<"models">,
          machines: offered,
        });
      },
    },
    examples: EXAMPLES,
    // A picture or clip the records keep, by the address they handed out: read whole, under
    // the size one answer takes, for the agent to see beside what a tool answers.
    async media(address, most) {
      try {
        const answer = await fetch(address, { signal: AbortSignal.timeout(10_000) });
        if (!answer.ok) return null;
        const data = Buffer.from(await answer.arrayBuffer()).toString("base64");
        const mimeType = (answer.headers.get("content-type") ?? "").split(";")[0]?.trim() ?? "";
        return data.length > most || mimeType === "" ? null : { data, mimeType };
      } catch {
        return null;
      }
    },
    hub: {
      find: (query) => find(query, person),
      // A data set's files and columns, as the Hub says them, with the person's own access
      // where the engine runs in their account: nothing is fetched, and no GPU starts.
      data: async (repo) => await dataOnTheHub(repo, await personsToken(person)),
      // The person's name on Hugging Face, as Hugging Face says it to their own sign-in.
      name: async () => {
        const convex = await convexAsServer();
        return await nameOf((await convex.action(api.huggingFace.tokenFor, { person })).token);
      },
    },
    // The window is always opened at its one address.
    window: (path) => new URL(path, need("NEXT_PUBLIC_SITE_URL")).toString(),
  };
}
