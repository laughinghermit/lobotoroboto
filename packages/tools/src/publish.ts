import { z } from "zod";
import { calledOf, readyModel, tool } from "./doctor";
import { modelName } from "./examine";
import { AGAIN, ASK_THEM, again, THE_YES } from "./operate";

/**
 * Posting a changed model to a private repository in the person's own Hugging Face account,
 * or opening a pull request with it on a repository of the Hub's: the only ways a changed
 * model leaves LobotoRoboto. It only asks, and says how a posting stands. The yes is the
 * person's, and the records hold where the model goes. Review and merge are Hugging Face's.
 */
export const push = tool({
  name: "push",
  title: "Push the model to Hugging Face",
  description: [
    "Push (post, publish, share) a changed model to Hugging Face: ask the person's yes, or `watch` how a push stands.",
    "Give `model`, and `name` (the model's with `-lobotoroboto` when left out): it goes to `<their name>/<name>` in the person's own Hugging Face account, created private, always: LobotoRoboto never makes it public.",
    "Or `pull_request: true` and `to` (`<owner>/<name>`, anyone's): a pull request with the weight files its commits changed, described by its commits' log (not the facts list: whoever sees `to` reads it). Checked first: `to` holds the model this began from, and no file sent changed there since.",
    "Its card is the log of its commits. Nothing in the model changes. Refused when nothing was committed, or while something is staged or under way.",
    THE_YES,
    AGAIN,
    "After the yes a job pushes it: `watch: true` says `posting`, `posted` with its address, or `failed` with why.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    name: z
      .string()
      .regex(/^[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?$/)
      // Hugging Face's own rules besides: never "--" or "..", never ending in ".git".
      .refine((name) => !/--|\.\.|\.git$/.test(name))
      .optional(),
    pull_request: z.literal(true).optional(),
    to: z
      .string()
      .regex(/^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?$/)
      .refine((repo) => !/--|\.\.|\.git$/.test(repo))
      .optional(),
    watch: z.boolean().optional(),
    again,
  }),
  onlyLooks: false,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return { ...model, asked: false as const };
    const no = (why: string) => ({ model: calledOf(model), asked: false as const, why });
    if (input.to !== undefined && input.pull_request === undefined) {
      return no(
        "`to` names the repository a pull request is opened on: give it with `pull_request: true`.",
      );
    }
    if (input.pull_request && !input.watch) {
      if (input.to === undefined) {
        return no(
          "A pull request names the repository it is opened on: give `to` as `<owner>/<name>`.",
        );
      }
      if (input.name !== undefined) return no("A pull request takes `to`, not `name`.");
      const asked = await doctor.records.askPullRequest(
        caller.person,
        model.id,
        input.to,
        input.again,
      );
      await doctor.jobs.publish(caller.person, model.id, asked.request);
      return {
        model: calledOf(model),
        asked: true as const,
        request: asked.request,
        pull_request_on: asked.repo,
        public: asked.public,
        read_by: `Whoever can see ${asked.repo} can read the pull request, its description too: the log of this model's commits, with what was asked, the yes in the person's words and the tests; not their list of facts.${asked.public ? ` ${asked.repo} is public: everyone can.` : ""}`,
        next: `${ASK_THEM} Tell them who can read it. Then \`push\` with \`watch\` says where the pull request is.`,
      };
    }
    if (input.watch) {
      const posting = await doctor.records.publication(caller.person, model.id);
      if (!posting) {
        return { model: calledOf(model), known: false as const, next: "It was never pushed." };
      }
      return {
        model: calledOf(model),
        known: true as const,
        state: posting.state,
        line: posting.line,
        repository: posting.repo,
        address: posting.url,
        ...(posting.pullRequest ? { pull_request: posting.pullRequest } : {}),
        // A pull request left a draft on Hugging Face: nobody can merge it until it is ready.
        ...(posting.pullRequest && posting.draft ? { draft: true as const } : {}),
        // Whether what was posted is the model as its history stands now.
        as_it_stands: posting.current,
        next:
          posting.state === "posting"
            ? "Ask again in a while."
            : posting.state === "posted"
              ? posting.pullRequest
                ? posting.draft
                  ? "Tell the person where the pull request is, and that it is a draft on Hugging Face: Hugging Face did not let LobotoRoboto mark it ready, so it has to be marked ready there before it can be merged. Review and merge happen there. Once it is merged, `examine` with `pull: true` brings the model up to the merged revision, under their yes."
                  : "Tell the person where the pull request is: review and merge happen there, on Hugging Face. Once it is merged, `examine` with `pull: true` brings the model up to the merged revision, under their yes."
                : "Tell the person where it is. It is private, in their own account."
              : "Tell the person why. They may ask again.",
      };
    }
    const asked = await doctor.records.askPublish(caller.person, model.id, input.name, input.again);
    // The job only waits until the person has answered. It can do nothing before a yes.
    await doctor.jobs.publish(caller.person, model.id, asked.request);
    return {
      model: calledOf(model),
      asked: true as const,
      request: asked.request,
      goes_to: asked.repo,
      private: "Always. In the person's own Hugging Face account, seen by nobody else.",
      next: `${ASK_THEM} Then \`push\` with \`watch\` says how the push stands.`,
    };
  },
});
