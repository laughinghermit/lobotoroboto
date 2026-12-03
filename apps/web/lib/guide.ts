// What a person can say to their agent, as a cheat sheet like git's commands, in the order of
// the north (the owner's word, 2026-11-30: change control for AI models): prove, undo, work
// as a team, change, start. One source: the window's page `/guide` reads it, and the site's
// `/llms.txt` links that page, so nothing is said twice. Each entry is a sentence to say, what LobotoRoboto
// then does, and its verb: git's word where git has one (`packages/tools/src/git.ts`), its
// own plain word where git has none. How LobotoRoboto is added to an agent is said once, on
// the first screen of a person with no model (lib/agent.ts): not here.

export type Entry = {
  /** What a person says to their agent. */
  say: string;
  /** What LobotoRoboto then does. */
  does: string;
  /** Its verb: git's word for it, or LobotoRoboto's own plain one. */
  verb: string;
};

export type Section = { name: string; entries: Entry[] };

const SECTIONS: Section[] = [
  {
    name: "Prove",
    entries: [
      {
        verb: "test",
        say: "Test it: it must still say Paris is the capital of France.",
        does: "A test in plain words, run before and after every change.",
      },
      {
        verb: "fact",
        say: "Remember: the capital of Tanzania is Dodoma.",
        does: "Keeps your fact in your words, as a test of every change.",
      },
      {
        verb: "ask",
        say: "What does it say the capital of Tanzania is?",
        does: "Asks it by its recipe, on your GPU, and shows what it gives.",
      },
      {
        verb: "check-up",
        say: "Run the check-up.",
        does: "Runs every test that stands, before against after; your agent judges each.",
      },
      {
        verb: "diff",
        say: "What changed between a1b2c3d and now?",
        does: "Lists the parts of the model that differ, and by how much.",
      },
      {
        verb: "log",
        say: "Give me the log as a file.",
        does: "One sheet: each commit with its tests and hash, then your facts.",
      },
      {
        verb: "report",
        say: "Share a report of this change with my client.",
        does: "A read-only page at a link only you hand out. “Turn it off” closes it.",
      },
      {
        verb: "verify",
        say: "How do I check the log?",
        does: "Hash each commit's text with sha256: it is its hash, chained to its parent.",
      },
    ],
  },
  {
    name: "Undo",
    entries: [
      {
        verb: "revert",
        say: "Revert the last commit.",
        does: "Asks your yes, then lays what it changed back as a new commit.",
      },
      {
        verb: "remove",
        say: "Remove this model.",
        does: "Asks your yes, then deletes it with its log. It cannot be undone.",
      },
    ],
  },
  {
    name: "Work as a team",
    entries: [
      {
        verb: "branch",
        say: "Branch it as try-two from the tag wiki-one.",
        does: "Starts a model of its own with the commits up to there.",
      },
      {
        verb: "merge",
        say: "Merge try-two into this one.",
        does: "Lays its commits over this one; where both changed a part, adds both, and tests decide.",
      },
      {
        verb: "pull request",
        say: "Send it as a pull request to my-team/model.",
        does: "Opens it there with the log; your team reviews and merges on Hugging Face.",
      },
      {
        verb: "pull",
        say: "Pull what my team merged.",
        does: "Brings their changes in whole; your commits stay on top.",
      },
      {
        verb: "push",
        say: "Push it to my Hugging Face account.",
        does: "Posts the model to a private repository of yours, its card with it.",
      },
      {
        verb: "tag",
        say: "Tag this commit wiki-one.",
        does: "Names a point of the log. A tag never moves.",
      },
    ],
  },
  {
    name: "Change",
    entries: [
      {
        verb: "teach",
        say: "Teach it to write like Wikipedia, from Salesforce/wikitext.",
        does: "Writes its recipe from Hugging Face's own material, with tests and a cap.",
      },
      {
        verb: "commit",
        say: "I approve.",
        does: "Your one yes: it trains on your GPU, tests, and commits if nothing was found.",
      },
      {
        verb: "forget",
        say: "Make it forget owner/data, keeping owner/other as it is.",
        does: "Trains it worse on that text while what it keeps holds.",
      },
      {
        verb: "refuse",
        say: "Make it refuse more, from owner/data.",
        does: "Teaches it from that data set; less is committed only in your app's form.",
      },
      {
        verb: "stop",
        say: "Stop the GPU.",
        does: "Stops it at once. The model stays as it was.",
      },
    ],
  },
  {
    name: "Start",
    entries: [
      {
        verb: "clone",
        say: "Clone HuggingFaceTB/SmolLM2-360M-Instruct.",
        does: "Fetches the model from Hugging Face and says what it is made of.",
      },
      {
        verb: "search",
        say: "Find a small model for cooking.",
        does: "Searches Hugging Face for models.",
      },
    ],
  },
];

/** The whole guide. */
/** The order a person works in: the guide's cells in one column, and the page's own order. */
export const GUIDE_ORDER = ["Start", "Change", "Prove", "Undo", "Work as a team"];

export function guide(): Section[] {
  return SECTIONS;
}
