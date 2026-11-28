import { describe, expect, it } from "vitest";
import { askedFor, type Brief, type Past, storyOf, turnsOf } from "./visit";

type Log = NonNullable<Brief["case"]>["log"];

function visit(log: Log): Brief {
  return {
    case: {
      id: "case-1" as NonNullable<Brief["case"]>["id"],
      complaint: "It says the capital of Tanzania is Dar es Salaam",
      openedAt: 1,
      open: true,
      index: {
        said: 0,
        asked_the_model: 0,
        planned: 0,
        planned_a_training: 0,
        planned_a_method: 0,
        asked_for_a_yes: 0,
        kept: 0,
        undone: 0,
      },
      log,
    },
    earlier: [],
    loose: null,
  };
}

const NO_INDEX = {
  said: 0,
  asked_the_model: 0,
  planned: 0,
  planned_a_training: 0,
  planned_a_method: 0,
  asked_for_a_yes: 0,
  kept: 0,
  undone: 0,
};

const request = "request-1" as Extract<Log[number], { what: "asked_for_a_yes" }>["request"];
const commit = "commit-1" as Extract<Log[number], { what: "kept" }>["commit"];
// A request other than the ones a test asks about.
const other = "request-9" as typeof request;
const plan = "plan-1" as Extract<Log[number], { what: "planned" }>["plan"];

describe("the conversation about a model", () => {
  it("starts with what the person said is wrong, and tells a visit in order", () => {
    const story = storyOf(
      visit([
        {
          at: 2,
          what: "said",
          by: "doctor",
          text: "Asked it to go on from: The capital of Tanzania is",
        },
        {
          at: 3,
          what: "asked_the_model",
          prompt: "The capital of Tanzania is",
          answer: " Dar es Salaam",
          sure: 0.73,
        },
        { at: 4, what: "said", by: "doctor", text: "Planned a change: make it say Dodoma" },
        { at: 5, what: "planned", plan, goal: "g", prompt: "p", target: "Dodoma" },
        {
          at: 6,
          what: "asked_for_a_yes",
          request,
          action: "change",
          by: "doctor",
          stands: "used",
          answered: 9,
          why: null,
        },
        { at: 10, what: "said", by: "job", text: "Making the change on a working copy." },
        {
          at: 11,
          what: "asked_for_a_yes",
          request,
          action: "keep",
          by: "doctor",
          stands: "waiting",
          answered: null,
          why: null,
        },
      ]),
    );
    expect(story.map((item) => item.is)).toEqual(["you", "doctor", "answered", "note"]);
    expect(story[0]).toMatchObject({ text: "It says the capital of Tanzania is Dar es Salaam" });
    // What the doctor did in a row is one turn of the conversation. The line that only
    // says what was asked gives way to the answer, which is told with its question, and
    // the model's answer comes without the space it began with.
    expect(story[1]).toMatchObject({
      said: [
        { prompt: "The capital of Tanzania is", answer: "Dar es Salaam", sure: 0.73 },
        { text: "Planned a change: make it say Dodoma" },
      ],
    });
    expect(story[1]?.is === "doctor" && story[1].said).toHaveLength(2);
    // A yes is told with the moment it was given. A request that waits is not told here:
    // it is the sheet at the end.
    expect(story[2]).toMatchObject({ yes: true, action: "change", at: 9, why: null });
  });

  it("tells an answer once, also when the line about asking was written after it", () => {
    const [, doctor] = storyOf(
      visit([
        { at: 2, what: "asked_the_model", prompt: "Two plus two is", answer: " four", sure: null },
        { at: 3, what: "said", by: "doctor", text: "Asked it to go on from: Two plus two is" },
        { at: 4, what: "said", by: "doctor", text: "Asked it to go on from: Two plus two is" },
      ]),
    );
    // The first such line repeats the answer's question and is left out. A second one is
    // something the doctor said again, and stays.
    expect(doctor).toMatchObject({
      said: [
        { prompt: "Two plus two is", answer: "four" },
        { text: "Asked it to go on from: Two plus two is" },
      ],
    });
    expect(doctor?.is === "doctor" && doctor.said).toHaveLength(2);
  });

  it("tells a yes where the person gave it, not where it was asked for", () => {
    const story = storyOf(
      visit([
        {
          at: 2,
          what: "asked_for_a_yes",
          request,
          action: "change",
          by: "doctor",
          stands: "used",
          answered: 8,
          why: null,
        },
        // The tool writes its line a moment after it raised the request.
        { at: 3, what: "said", by: "doctor", text: "Asked for your yes to the planned change." },
        { at: 9, what: "said", by: "job", text: "Making the change on a working copy." },
      ]),
    );
    expect(story.map((item) => item.is)).toEqual(["you", "doctor", "answered", "note"]);
    expect(story.map((item) => item.at)).toEqual([1, 3, 8, 9]);
  });

  it("tells a kept change once: the yes that wrote it is not told as well", () => {
    const keep = "request-2" as typeof request;
    const story = storyOf(
      visit([
        {
          at: 2,
          what: "asked_for_a_yes",
          request,
          action: "change",
          by: "doctor",
          stands: "used",
          answered: 3,
          why: null,
        },
        {
          at: 4,
          what: "asked_for_a_yes",
          request: keep,
          action: "keep",
          by: "doctor",
          stands: "used",
          answered: 5,
          why: null,
        },
        {
          at: 5,
          what: "kept",
          commit,
          request: keep,
          goal: "g",
          tensors: ["t"],
          edit: { prompt: "The capital of Tanzania is", was: "Dar es Salaam", target: "Dodoma" },
          data: null,
          said: null,
        },
      ]),
    );
    // The yes to the change is told: a job followed it. The yes to keep is the kept change.
    expect(story.map((item) => item.is)).toEqual(["you", "answered", "kept"]);
    expect(story[1]).toMatchObject({ action: "change", yes: true });
  });

  it("tells a no, a request that was taken back, a kept change and an undo", () => {
    const asked = { what: "asked_for_a_yes", request, by: "doctor", answered: null } as const;
    const story = storyOf(
      visit([
        { ...asked, at: 2, action: "change", stands: "denied", answered: 3, why: null },
        {
          ...asked,
          at: 4,
          action: "keep",
          stands: "withdrawn",
          why: "The change was thrown away.",
        },
        {
          at: 5,
          what: "kept",
          commit,
          request: other,
          goal: "g",
          tensors: ["t"],
          edit: { prompt: "The capital of Tanzania is", was: "Dar es Salaam", target: "Dodoma" },
          data: null,
          said: null,
        },
        {
          at: 6,
          what: "undone",
          commit,
          request: other,
          goal: "g",
          tensors: ["t"],
          edit: null,
          data: null,
          said: null,
        },
      ]),
    );
    expect(story.slice(1)).toMatchObject([
      { is: "answered", yes: false, action: "change", at: 3, why: null },
      { is: "answered", yes: false, action: "keep", at: 4, why: "The change was thrown away." },
      { is: "kept", commit, at: 5, edit: { target: "Dodoma" }, data: null },
      { is: "undone", at: 6, back: { tensors: ["t"], was: null, method: null } },
    ]);
  });

  it("tells what happened to a model for which no visit was opened", () => {
    const story = storyOf({
      case: null,
      earlier: [],
      loose: {
        index: NO_INDEX,
        log: [
          { at: 1, what: "said", by: "doctor", text: "Fetching the model." },
          { at: 2, what: "asked_the_model", prompt: "The sky is", answer: " blue", sure: 0.5 },
          {
            at: 3,
            what: "asked_for_a_yes",
            request,
            action: "change",
            by: "you",
            stands: "used",
            answered: 4,
            why: null,
          },
        ],
      },
    });
    // No complaint opens it, and a yes is told all the same.
    expect(story).toMatchObject([
      {
        is: "doctor",
        said: [
          { text: "Fetching the model." },
          { prompt: "The sky is", answer: "blue", sure: 0.5 },
        ],
      },
      { is: "answered", yes: true, action: "change", at: 4 },
    ]);
    expect(storyOf({ case: null, earlier: [], loose: null })).toEqual([]);
  });
});

describe("a model's history, before the case of now", () => {
  const first = "case-1" as NonNullable<Past[number]["id"]>;
  const second = "case-2" as typeof first;

  it("tells each earlier request with what came of it, oldest first", () => {
    const turns = turnsOf([
      {
        id: first,
        complaint: "It says the capital of Tanzania is Dar es Salaam",
        openedAt: 10,
        log: [
          {
            at: 11,
            what: "asked_for_a_yes",
            request,
            action: "change",
            by: "doctor",
            stands: "used",
            answered: 12,
            why: null,
          },
          {
            at: 13,
            what: "kept",
            commit,
            request,
            goal: "Make it say Dodoma",
            tensors: ["model.layers.3.mlp.down_proj.weight"],
            edit: { prompt: "The capital of Tanzania is", was: "Dar es Salaam", target: "Dodoma" },
            data: null,
            said: null,
          },
        ],
      },
      { id: second, complaint: "Something else", openedAt: 20, log: [] },
    ]);
    expect(turns.map((turn) => turn.items.map((item) => item.is))).toEqual([
      ["you", "kept"],
      ["you"],
    ]);
    // A yes that wrote a kept change is told by that change, once.
    // And it says what changed: what the model answered before, and what after.
    expect(turns[0]?.items[1]).toMatchObject({
      is: "kept",
      commit,
      edit: { prompt: "The capital of Tanzania is", was: "Dar es Salaam", target: "Dodoma" },
    });
    // The page says when nothing came of a request, and only then.
    expect(turns.map((turn) => turn.nothing)).toEqual([false, true]);
    // Two turns never share a name on the page.
    const keys = turns.flatMap((turn) => turn.items.map((item) => item.key));
    expect(new Set(keys).size).toBe(keys.length);
  });

  it("tells what happened before any case was opened, without words the person never said", () => {
    const [before] = turnsOf([
      {
        id: null,
        complaint: null,
        openedAt: 0,
        log: [
          {
            at: 5,
            what: "asked_for_a_yes",
            request,
            action: "change",
            by: "you",
            stands: "denied",
            answered: 6,
            why: null,
          },
        ],
      },
    ]);
    expect(before?.items.map((item) => item.is)).toEqual(["answered"]);
    expect(before?.items[0]).toMatchObject({ is: "answered", yes: false });
    expect(before?.nothing).toBe(false);
  });

  it("says that nothing was changed where a yes led to no kept change", () => {
    const [turn] = turnsOf([
      {
        id: first,
        complaint: "Make it say Dodoma",
        openedAt: 10,
        log: [
          {
            at: 11,
            what: "asked_for_a_yes",
            request,
            action: "change",
            by: "doctor",
            stands: "used",
            answered: 12,
            why: null,
          },
        ],
      },
    ]);
    expect(turn?.items.map((item) => item.is)).toEqual(["you", "answered"]);
    expect(turn?.nothing).toBe(true);
  });

  it("tells a kept change of a kind with its settings and what was made, and a forgetting by both errors", () => {
    const method = {
      settings: { kind: "refuse_less" as const },
      made: {
        kind: "refuse_less" as const,
        layer: 9,
        measure: 3.2,
        harmfulRead: 60,
        harmlessRead: 60,
        drift: null,
      },
    };
    const taught = {
      steps: 20,
      rank: 8,
      learningRate: "0.0002",
      before: 3.2,
      after: 5,
      aim: "forget" as const,
      ordinary: { before: 2.9, after: 2.92 },
    };
    const story = storyOf(
      visit([
        {
          at: 5,
          what: "kept",
          commit,
          request,
          goal: "g",
          tensors: ["t"],
          edit: null,
          data: null,
          said: null,
          method,
        },
        {
          at: 6,
          what: "kept",
          commit,
          request: other,
          goal: "g",
          tensors: ["t"],
          edit: null,
          data: "owner/secrets",
          said: null,
          taught,
        },
      ]),
    );
    expect(story.filter((item) => item.is === "kept")).toMatchObject([
      { method, taught: null },
      { method: null, taught },
    ]);
  });
});

describe("a no to a push", () => {
  it("is said in git's words, as a pull request where it was one", () => {
    expect(askedFor("publish")).toBe("pushing it to your Hugging Face account");
    expect(askedFor("publish", true)).toBe("opening a pull request with it on Hugging Face");
  });
});
