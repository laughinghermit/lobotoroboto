// What a person can say to their agent, as a cheat sheet like git's commands. One source:
// the window's page `/guide` and the site's `/llms.txt` both read it, so nothing is said
// twice. Each entry is a sentence to say, what LobotoRoboto then does, and the git word it
// speaks for it (`packages/tools/src/git.ts`). Where something is kept for the window, the
// entry says so.

import { setupStep } from "./agent";

export type Entry = {
  /** What a person types to their agent. A command typed as it stands has `command`. */
  say: string;
  /** What LobotoRoboto then does. */
  does: string;
  /** The git word for it, where git has one. */
  git?: string;
  command?: true;
};

export type Section = { name: string; entries: Entry[] };

/** The first section: the line that adds LobotoRoboto is `setupStep`'s, the first screen's own. */
function start(origin: string): Section {
  const entries: Entry[] = setupStep(origin).lines.map((say) => ({
    say,
    command: true,
    does: "Adds LobotoRoboto to Claude Code: its tools, and the skills it serves.",
  }));
  entries.push(
    {
      say: "/mcp",
      command: true,
      does: "Choose lobotoroboto: your browser opens, and you sign in with Hugging Face.",
    },
    {
      say: "Allow",
      command: true,
      does: "Pressed in the window, once: lets this agent work for you. Settings removes it.",
    },
  );
  return { name: "Start", entries };
}

const REST: Section[] = [
  {
    name: "Clone and look",
    entries: [
      {
        say: "Clone HuggingFaceTB/SmolLM2-360M-Instruct.",
        does: "Fetches the model from Hugging Face and checks that it opens.",
        git: "clone",
      },
      { say: "Find a small model for cooking.", does: "Searches Hugging Face for models." },
      {
        say: "What does it say the capital of Tanzania is?",
        does: "Asks the model and shows what it answers, and how sure it is.",
      },
      {
        say: "What does it get wrong of my facts?",
        does: "Tests the model against the facts you stated.",
      },
      {
        say: "Run the full check-up.",
        does: "Benchmarks, a safety sample and your tests, before against after.",
      },
      {
        say: "Show where that answer forms inside it.",
        does: "Shows which layers shape the answer.",
      },
    ],
  },
  {
    name: "Change it",
    entries: [
      {
        say: "Teach it to write like Wikipedia, from Salesforce/wikitext, into its weights.",
        does: "Asks your yes to fine-tune it with LoRA on that Hub data set.",
      },
      {
        say: "I approve.",
        does: "Trains it, merges it, runs the full check-up, and commits it with a hash.",
        git: "commit",
      },
      {
        say: "Teach it this style, from owner/images.",
        does: "For an image model: asks your yes to teach it with LoRA from those pictures.",
      },
      {
        say: "Make it a specialist in cooking, with owner/data-set.",
        does: "Teaches it for that one use from the data set, under your yes.",
      },
      {
        say: "Make it forget owner/data-set.",
        does: "Trains it worse on that text, and ordinary text held still.",
      },
      {
        say: "Remember: the capital of Tanzania is Dodoma.",
        does: "Writes your fact down in your words, as a test of every change.",
      },
      {
        say: "Make it refuse less.",
        does: "Plans it. Only your press in the window keeps it, and history says so.",
      },
      {
        say: "Make it refuse more.",
        does: "Plans it. It may refuse harmless requests too.",
      },
      {
        say: "Shrink it to one use, with owner/data-set.",
        does: "Silences the layers that use needs least; they are left out when posted.",
      },
    ],
  },
  {
    name: "Undo and history",
    entries: [
      {
        say: "Show me the log.",
        does: "Lists the commits, newest first, with their hashes.",
        git: "log",
      },
      {
        say: "Revert the last commit.",
        does: "Asks your yes, then lays its tensors back as a new commit.",
        git: "revert",
      },
      {
        say: "What changed between a1b2c3d and now?",
        does: "Lists the tensors that differ, and by how much.",
        git: "diff",
      },
      {
        say: "Tag this commit wiki-one.",
        does: "Names a point of the log. A tag never moves.",
        git: "tag",
      },
      {
        say: "Remove this model.",
        does: "Asks your yes, then deletes it with its log. This cannot be undone.",
      },
    ],
  },
  {
    name: "Branches",
    entries: [
      {
        say: "Branch it as try-two from the tag wiki-one.",
        does: "Starts a model of its own with the commits up to there.",
        git: "branch",
      },
      {
        say: "Merge try-two into this one.",
        does: "Lays its commits over this one; refused if both changed a tensor.",
        git: "merge",
      },
    ],
  },
  {
    name: "With a team",
    entries: [
      {
        say: "Push it to my Hugging Face account.",
        does: "Posts the model to a private repository of yours.",
        git: "push",
      },
      {
        say: "Send it as a pull request to my-team/model.",
        does: "Opens it there with the log; the team reviews and merges on Hugging Face.",
        git: "pull request",
      },
      {
        say: "Pull what my team merged.",
        does: "Brings their changes in whole; your commits stay on top.",
        git: "pull",
      },
    ],
  },
  {
    name: "The audit export",
    entries: [
      {
        say: "Give me the log as a file.",
        does: "Saves one sheet: each commit with its tests, then your facts.",
        git: "log",
      },
      {
        say: "Give me what it knows as a knowledge graph.",
        does: "Saves a folder of linked pages: your subjects, its commits, its data sets.",
        git: "log",
      },
      {
        say: "How do I check the sheet?",
        does: "Hash each commit's text with sha256: it must be its hash, chained to its parent.",
      },
    ],
  },
  {
    name: "Cost and GPU",
    entries: [
      {
        say: "Where is it running, and what does it cost?",
        does: "Says where the GPU runs, its machine and its price.",
      },
      {
        say: "Stop the GPU.",
        does: "Stops it at once. The model stays as it was.",
      },
      {
        say: "Use a GPU above $1 an hour.",
        does: "Waits for your press in the window. Below that it starts by itself.",
      },
    ],
  },
];

/** The whole guide, for the address the person is on. */
export function guide(origin: string): Section[] {
  return [start(origin), ...REST];
}
