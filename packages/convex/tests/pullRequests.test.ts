// A pull request with a changed model on a repository of the Hub's, anyone's: under the
// person's yes, as strict as a push to their own repository, with the permission Hugging
// Face asks for it, and told in words the window knows (who can read what goes).

import { afterEach, describe, expect, it } from "vitest";
import { api, components } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import { openedLine } from "../convex/publications";
import { PULL_REQUEST, read, type ShownPublish } from "../convex/shown";
import {
  PULL_REQUESTS_NOT_ALLOWED,
  PULL_REQUESTS_NOT_HERE,
  SHRINK_NO_PULL_REQUEST,
} from "../convex/yes";
import { aDraft, aModel, kept, yesThroughAgent } from "./visit";
import { asPerson, asServer, world } from "./world";

const RUN = "pull-run-0001";
const OPENED = "e".repeat(40);
const TO = "some-org/the-model";

afterEach(() => {
  Reflect.deleteProperty(process.env, "ENGINE_ON");
});

/** A person's account with Hugging Face, as Better Auth writes it, with these permissions. */
async function signedIn(deployment: ReturnType<typeof world>, person: string, scope: string) {
  await deployment.run(async (ctx) => {
    await ctx.runMutation(components.betterAuth.adapter.create, {
      input: {
        model: "account",
        data: {
          accountId: `hf-${person}`,
          providerId: "huggingface",
          userId: person,
          accessToken: "kept-encrypted",
          scope,
          createdAt: 0,
          updatedAt: 0,
        },
      },
    });
  });
}

/** A model of Ada's with one change committed, where the engine runs in her account. */
async function begun(scope = "openid,profile,jobs,gated-repos,write-discussions,contribute-repos") {
  process.env.ENGINE_ON = "huggingface";
  const deployment = world();
  const ada = asPerson(deployment);
  const server = asServer(deployment);
  const model = await aModel(deployment);
  const fact = await aDraft(deployment);
  const commit = await kept(deployment, ada, model, fact);
  await signedIn(deployment, "ada", scope);
  return { deployment, ada, server, model, commit };
}

const ask = (server: ReturnType<typeof asServer>, model: Id<"models">, to = TO, isPublic = true) =>
  server.mutation(api.requests.askPullRequestFor, {
    person: "ada",
    model,
    to,
    readByAll: isPublic,
  });

describe("asking to open a pull request", () => {
  it("asks in words the window knows: where, what goes, and who can read it", async () => {
    const { ada, server, model, commit } = await begun();
    const { request, repo } = await ask(server, model);
    expect(repo).toBe(TO);
    const shown = (await read(await ada.query(api.requests.one, { request }))) as ShownPublish;
    expect(shown).toMatchObject({
      action: "publish",
      head: commit,
      kept_changes: 1,
      repository: TO,
      pull_request: PULL_REQUEST,
      read_by_all: true,
    });
    // It says nothing of a private repository of the person's own: it is no push there.
    expect("posted" in shown).toBe(false);
    for (const words of [
      "only the weight files this model's commits changed",
      "the yes in the words you typed, and its tests",
      "Your list of facts is not in it",
      "Whoever can see that repository can read both",
      "lobotoroboto-log/, that repository's own log of commits",
      "one file for each of this model's commits it does not hold yet",
      "Its own card there is left as it is",
      "Review and merge happen on Hugging Face",
    ]) {
      expect(PULL_REQUEST).toContain(words);
    }
    // A text that says otherwise is not shown as a question at all.
    const one = await ada.query(api.requests.one, { request });
    const doctored = JSON.stringify({ ...JSON.parse(one.shown), pull_request: "Anything." });
    await expect(read({ ...one, shown: doctored })).rejects.toThrow();
  });

  it("is the person's own to give, through their agent, and is used once by one job", async () => {
    const { deployment, ada, server, model, commit } = await begun();
    const { request } = await ask(server, model, TO, false);
    expect(
      await server.mutation(api.requests.usePublish, { person: "ada", request, run: RUN }),
    ).toEqual({ ok: false, why: "There is no yes to use." });
    expect((await yesThroughAgent(deployment, request)).approved).toBe(true);
    const used = await server.mutation(api.requests.usePublish, {
      person: "ada",
      request,
      run: RUN,
    });
    if (!used.ok) throw new Error(used.why);
    expect(used).toMatchObject({ repo: TO, pull: true, readByAll: false, head: commit });
    expect(await ada.query(api.publications.latest, { model })).toMatchObject({
      state: "posting",
      repo: TO,
      pullRequest: 0,
    });
    // A pull request is written down as opened, never as posted; the address is made here.
    expect(
      await server.mutation(api.publications.posted, { person: "ada", run: RUN, revision: OPENED }),
    ).toBe(false);
    for (const number of [0, -1, 1.5]) {
      expect(
        await server.mutation(api.publications.opened, {
          person: "ada",
          run: RUN,
          pullRequestHead: OPENED,
          number,
          draft: false,
        }),
      ).toBe(false);
    }
    expect(
      await server.mutation(api.publications.opened, {
        person: "ada",
        run: RUN,
        pullRequestHead: OPENED,
        number: 7,
        draft: false,
      }),
    ).toBe(true);
    expect(await server.query(api.publications.latestFor, { person: "ada", model })).toMatchObject({
      state: "posted",
      url: `https://huggingface.co/${TO}/discussions/7`,
      pullRequest: 7,
      draft: false,
      // The pull request's own head is no commit of main: never told as a revision.
      revision: null,
      line: "Opened a pull request, #7. Review and merge happen on Hugging Face.",
    });
  });

  it("says of a pull request left a draft that it is marked ready on Hugging Face before a merge", () => {
    expect(openedLine(7, true)).toBe(
      "Opened a pull request, #7, as a draft: mark it ready on Hugging Face before it can be merged.",
    );
    expect(openedLine(7, false)).not.toContain("draft");
  });

  it("tells a sign-in from before the permission was asked to sign in again, and asks nothing", async () => {
    const { ada, server, model } = await begun("openid,profile,jobs,gated-repos,contribute-repos");
    await expect(ask(server, model)).rejects.toThrow(PULL_REQUESTS_NOT_ALLOWED);
    expect(PULL_REQUESTS_NOT_ALLOWED).toContain("Sign in again in the window, then ask again.");
    expect(await ada.query(api.requests.waiting, {})).toEqual([]);
    // Where the engine runs in the person's account, signing in asks for it. (The sign-in's
    // own file is read once the deployment has its settings.)
    const { askedOfHuggingFace } = await import("../convex/auth");
    expect(askedOfHuggingFace()).toContain("write-discussions");
    Reflect.deleteProperty(process.env, "ENGINE_ON");
    expect(askedOfHuggingFace()).not.toContain("write-discussions");
    // And there no pull request is opened at all, in a sentence that sends nobody in a loop.
    await expect(ask(server, model)).rejects.toThrow(PULL_REQUESTS_NOT_HERE);
  });

  it("refuses a name that is no repository's, and a model a shrink stands in", async () => {
    const { deployment, server, model } = await begun();
    for (const to of ["no-owner", "a/b/c", "org/two--dashes"]) {
      await expect(ask(server, model, to)).rejects.toThrow("That is not a repository's name");
    }
    // The commit that gave the model its tensors is made a shrink by hand, as one would be.
    await deployment.run(async (ctx) => {
      const found = await ctx.db.get(model);
      const by = found?.tensors?.[0]?.by;
      if (by) await ctx.db.patch(by, { kind: "shrink" });
    });
    await expect(ask(server, model)).rejects.toThrow(SHRINK_NO_PULL_REQUEST);
  });
});
