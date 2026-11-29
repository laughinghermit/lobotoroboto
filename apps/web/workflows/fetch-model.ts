// The job that brings a model in from the Hugging Face Hub.
//
// It is a workflow: it goes on by itself once started, survives a restart of the app, and
// tries its step again when the engine could not be reached. Its one step asks the engine
// to copy the model into the store and to check every file, and writes into Convex how
// that goes. The window shows each line at once. While the person's GPU comes up, the
// workflow waits for it its own way (until-up.ts).
//
// The step is safe to run twice. The engine skips a file that is already there whole, and
// writing a model's files down a second time changes nothing.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { fetched } from "@lobotoroboto/tools";
import { FatalError } from "workflow";
import { convexAsServer } from "@/lib/server/as-server";
import {
  callEngineOrStarting,
  EngineRefused,
  isStarting,
  type Starting,
} from "@/lib/server/engine";
import { personsToken } from "@/lib/server/hub";
import { untilUp } from "./until-up";

export type FetchModel = {
  person: string;
  model: string;
  repo: string;
  revision: string;
  // A model only its own code opens, which the person was told of and accepted: the
  // engine then fetches its code with it, and refuses it otherwise.
  runsOwnCode?: true;
};

async function copyAndCheck(job: FetchModel): Promise<"done" | Starting> {
  "use step";
  const convex = await convexAsServer();
  const model = job.model as Id<"models">;
  // Where the engine is a job in the person's own account, the model is mounted there with
  // their own access, and their token reads what the Hub records of it: a gated or private
  // model is checked as a public one is. Nothing is fetched with it.
  const token = await personsToken(job.person);
  try {
    const result = await callEngineOrStarting(
      { person: job.person, model: job.model },
      "/fetch",
      {
        repo: job.repo,
        revision: job.revision,
        ...(job.runsOwnCode ? { runs_own_code: true } : {}),
      },
      fetched,
      {
        ...(token === null ? {} : { hubToken: token }),
        onLine: async (line) => {
          await convex.mutation(api.models.tell, { person: job.person, model, line });
        },
      },
    );
    if (isStarting(result)) return result;
    await convex.mutation(api.models.fetched, { person: job.person, model, files: result.files });
    return "done";
  } catch (error) {
    if (error instanceof EngineRefused) {
      // The engine said no, and why. Trying again would get the same answer.
      await convex.mutation(api.models.failed, { person: job.person, model, line: error.reason });
      throw new FatalError(error.reason);
    }
    throw error;
  }
}

async function giveUp(job: FetchModel): Promise<void> {
  "use step";
  const convex = await convexAsServer();
  await convex.mutation(api.models.failed, {
    person: job.person,
    model: job.model as Id<"models">,
    line: "The model could not be fetched. Ask the doctor to try again.",
  });
}

export async function fetchModel(job: FetchModel): Promise<void> {
  "use workflow";
  try {
    await untilUp(() => copyAndCheck(job));
  } catch (error) {
    // A refusal was already written down with its reason. Anything else is written down
    // here, once the tries have run out.
    if (!(error instanceof FatalError)) await giveUp(job);
  }
}
