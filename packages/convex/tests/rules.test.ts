// Rules about the code itself, checked by reading it.

import { describe, expect, it } from "vitest";

// Every source file of the Convex folder, as text.
const sources = import.meta.glob<string>("../convex/**/*.ts", {
  eager: true,
  query: "?raw",
  import: "default",
});

// The package's own list of what it depends on.
const manifest = import.meta.glob<string>("../package.json", {
  eager: true,
  query: "?raw",
  import: "default",
});
const { dependencies = {}, devDependencies = {} } = JSON.parse(
  manifest["../package.json"] ?? "{}",
) as { dependencies?: Record<string, string>; devDependencies?: Record<string, string> };
const everything = { ...dependencies, ...devDependencies };

function written(name: string): string {
  const text = sources[`../convex/${name}`];
  if (text === undefined) throw new Error(`${name} is not in the Convex folder.`);
  return text;
}

/** What a file takes from Convex's own builders, by name. */
function taken(text: string): string[] {
  const names: string[] = [];
  const imports =
    /import\s*(?:type\s*)?\{([^}]*)\}\s*from\s*"\.{1,2}\/(?:[^"]*\/)?_generated\/server"/g;
  for (const match of text.matchAll(imports)) {
    for (const part of (match[1] ?? "").split(",")) {
      const name = part
        .trim()
        .replace(/^type\s+/, "")
        .split(/\s+as\s+/)[0];
      if (name) names.push(name);
    }
  }
  return names;
}

// Convex's builders for functions that anyone on the internet can call.
const open = ["query", "mutation", "action", "httpAction"];

// What wrote a change of one fact, kept internal since that kind was removed (2026-11-29):
// nothing outside the deployment reaches it, and the tests lay down old commits with it.
const HISTORY_ONLY = [
  { file: "facts.ts", name: "aboutFor", builder: "internalQuery" },
  { file: "plans.ts", name: "latestFor", builder: "internalQuery" },
  { file: "plans.ts", name: "testsFor", builder: "internalQuery" },
  { file: "plans.ts", name: "write", builder: "internalMutation" },
  { file: "requests.ts", name: "askChangeFor", builder: "internalMutation" },
  { file: "requests.ts", name: "use", builder: "internalMutation" },
];
const historyOnly = (each: { file: string; name: string }) =>
  HISTORY_ONLY.some((one) => one.file === each.file && one.name === each.name);

describe("who may be called from outside", () => {
  it("only callers.ts takes Convex's open builders", () => {
    const offenders = Object.entries(sources)
      .filter(([path]) => !path.includes("/_generated/") && path !== "../convex/callers.ts")
      .filter(([, text]) => taken(text).some((name) => open.includes(name)))
      .map(([path]) => path);
    expect(offenders).toEqual([]);
  });

  it("callers.ts itself takes them, so the check above looks at the right thing", () => {
    expect(taken(written("callers.ts")).sort()).toEqual(["action", "mutation", "query"]);
    expect(Object.keys(sources).length).toBeGreaterThan(5);
  });

  it("the only plain HTTP addresses are the ones for signing in", () => {
    const text = written("http.ts");
    expect(text).toContain("authComponent.registerRoutes(http, createAuth)");
    expect(text).not.toMatch(/http\.route\s*\(/);
    expect(text).not.toContain("httpAction");
  });
});

// Every function that is put where the outside can reach it, by the builder it was made
// with: `export const name = builder({`.
function reachable(): { file: string; name: string; builder: string }[] {
  const found = [];
  for (const [path, text] of Object.entries(sources)) {
    if (path.includes("/_generated/")) continue;
    // A function opened to LobotoRoboto's doctor is wrapped: `forTheDoctor(builder({`.
    for (const match of text.matchAll(/export const (\w+) = (?:forTheDoctor\(\s*)?(\w+)\(\{/g)) {
      found.push({
        file: path.replace("../convex/", ""),
        name: match[1] ?? "",
        builder: match[2] ?? "",
      });
    }
  }
  return found;
}

/** The text of one exported function, up to the next one. */
function body(file: string, name: string): string {
  const text = written(file);
  const start = text.indexOf(`export const ${name} = `);
  if (start < 0) throw new Error(`${file} has no ${name}.`);
  const next = text.indexOf("\nexport ", start + 1);
  return text.slice(start, next < 0 ? undefined : next);
}

/** The text of one plain function, from the words that open it to the brace that closes it. */
function whole(file: string, opening: string): string {
  const text = written(file);
  const start = text.indexOf(opening);
  if (start < 0) throw new Error(`${file} has no "${opening}".`);
  const end = text.indexOf("\n}\n", start);
  if (end < 0) throw new Error(`"${opening}" in ${file} does not end.`);
  return text.slice(start, end + 3);
}

/** How often a piece of code stands in a text. */
const times = (text: string, code: string) => text.split(code).length - 1;

/** The files that hold a piece of code, by name. */
function holding(code: string | RegExp): string[] {
  return Object.entries(sources)
    .filter(([path]) => !path.includes("/_generated/"))
    .filter(([, text]) => (typeof code === "string" ? text.includes(code) : code.test(text)))
    .map(([path]) => path.replace("../convex/", ""))
    .sort();
}

/**
 * The text of one exported function alone: what `body` gives, without the plain functions
 * that happen to be written after it and before the next export.
 */
function own(file: string, name: string): string {
  let text = body(file, name);
  for (;;) {
    const start = text.search(/\n(?:async )?function \w+/);
    if (start < 0) return text;
    const end = text.indexOf("\n}\n", start);
    text = text.slice(0, start) + (end < 0 ? "" : text.slice(end + 2));
  }
}

/**
 * Every write to the database in a text, each from its call to its semicolon, with the
 * comments taken out first: a comment's words write nothing.
 */
function writes(text: string): string[] {
  const code = text.replace(/\/\/[^\n]*/g, "");
  return code.match(/ctx\.db\.(patch|insert|replace)\([^;]*;/g) ?? [];
}

// Nothing of a person's is done before they have agreed to the rules of use as they stand
// (agreed.ts). The few functions that must work before it are built with the builders that
// let them through, and are named here, each with its reason. A new one fails this until
// it is named.
const BEFORE_AGREEING_BUILDERS = [
  "personQueryBeforeAgreeing",
  "personMutationBeforeAgreeing",
  "serverQueryBeforeAgreeing",
  "serverMutationBeforeAgreeing",
  "serverActionBeforeAgreeing",
];
const BEFORE_AGREEING = [
  // Agreeing, and reading whether one has: the window asks it before it draws anything.
  "agreements.ts: mine",
  "agreements.ts: agree",
  "agreements.ts: agreedFor",
  // Who is signed in: what the window asks first, to draw its frame.
  "people.ts: me",
  // Deleting the account, which a person can always do: asking, the question, and the
  // answer, each for that request alone (agreed.ts, `refuseUnlessDeleting`). Since
  // 2026-11-30 their agent's tools ask it, and the person answers in their app's form.
  "requests.ts: askDeleteAccountFor",
  "requests.ts: waitingFor",
  "requests.ts: answerFor",
  "requests.ts: waiting",
  "requests.ts: one",
  // What cleans up after a deleted account, as the person.
  "removal.ts: owedFor",
  "removal.ts: forgotten",
  "engines.ts: answeringFor",
  // What stops a GPU and cancels its job, which costs the person money: never held back.
  "engines.ts: started",
  "engines.ts: jobOf",
  "engines.ts: stopFor",
  "engines.ts: ended",
  "engines.ts: cancelsFor",
  "engines.ts: cancelledFor",
  "engines.ts: oweCancel",
  "huggingFace.ts: tokenFor",
  // A payment, and a payment given back, as whoever takes it reports it: money taken for a
  // person who is leaving is still owed back.
  "payments.ts: paidFor",
  "payments.ts: refundedFor",
  // What is owed back, read for a person who is leaving or gone: it is given back all the same.
  "payments.ts: owedBackFor",
  // A commit's countersignature, across everyone's commits: it names no person and holds no
  // one back (docs/spec.md, "Countersigned report").
  "countersigned.ts: pending",
  "countersigned.ts: write",
].sort();

describe("agreeing to the rules of use", () => {
  it("every function of a person's, or of the server's side, is refused before agreeing, but for a short list", () => {
    const letThrough = reachable()
      .filter((each) => BEFORE_AGREEING_BUILDERS.includes(each.builder))
      .map((each) => `${each.file}: ${each.name}`)
      .sort();
    expect(letThrough).toEqual(BEFORE_AGREEING);
    // Every other one is built with a builder that holds the gate.
    const gated = [
      "personQuery",
      "personMutation",
      "serverQuery",
      "serverMutation",
      "serverAction",
    ];
    const others = reachable().filter(
      (each) =>
        !BEFORE_AGREEING_BUILDERS.includes(each.builder) &&
        !gated.includes(each.builder) &&
        each.builder !== "anyPersonQuery" &&
        each.builder !== "anyoneQuery" &&
        each.builder !== "internalMutation" &&
        !historyOnly(each),
    );
    // Besides those, one query the deployment reads for itself: which grant a call of an
    // action came through the door with (doors.ts). Nothing outside reaches it.
    expect(others).toEqual([{ file: "doors.ts", name: "grantFor", builder: "internalQuery" }]);
  });

  it("holds the gate in callers.ts, once for a person and once for the server's side", () => {
    const callers = written("callers.ts");
    for (const builder of ["personQuery", "personMutation"]) {
      const start = callers.indexOf(`export const ${builder} = `);
      const text = callers.slice(start, callers.indexOf("\n);", start));
      expect(text, builder).toContain("await refuseUnagreed(ctx, person.id);");
    }
    expect(callers).toContain("export const serverQuery = agreedOnly(serverQueryAny, byRecords);");
    expect(callers).toContain(
      "export const serverMutation = agreedOnly(serverMutationAny, byRecords);",
    );
    expect(callers).toContain("export const serverAction = agreedOnly(serverActionAny, byAsking);");
    expect(times(callers, "await refuseUnagreed(ctx, person.id);")).toBe(2);
    const records = callers.slice(callers.indexOf("const byRecords = "));
    expect(records.slice(0, records.indexOf("\n}) as "))).toContain(
      "if (await hasAgreed(ctx, person)) return;",
    );
    // The check is one read, by an index.
    expect(whole("agreed.ts", "export async function agreementOf(")).toContain(
      '.withIndex("by_person", (q) => q.eq("person", person))',
    );
  });

  it("agreeing is the person's own: no function of the server's side agrees", () => {
    expect(holding('insert("agreements"')).toEqual(["agreements.ts"]);
    const writing = reachable()
      .filter((each) =>
        writes(own(each.file, each.name)).some(
          (one) => one.includes("agreements") || one.includes("RULES_VERSION"),
        ),
      )
      .map((each) => `${each.file}: ${each.name}: ${each.builder}`);
    expect(writing).toEqual(["agreements.ts: agree: personMutationBeforeAgreeing"]);
    expect(own("agreements.ts", "agree")).toContain(
      "if (args.version !== RULES_VERSION) throw new ConvexError(NOT_THESE);",
    );
    // The door for agents tells the app whether the person has agreed.
    expect(own("agents.ts", "door")).toContain("agreed: await hasAgreed(ctx, grant.person),");
  });
});

describe("who a function is for", () => {
  it("each one is for a person or for the server's side, and says which", () => {
    const functions = reachable();
    expect(functions.length).toBeGreaterThan(40);
    const builders = [
      "personQuery",
      "personMutation",
      "anyPersonQuery",
      "anyoneQuery",
      "serverQuery",
      "serverMutation",
      "serverAction",
      ...BEFORE_AGREEING_BUILDERS,
    ];
    // Besides those, two functions are the deployment's own and cannot be reached from
    // outside at all: the daily pruning of who was let in, and the sweep that a yes to
    // remove something schedules.
    expect(
      functions.filter((each) => !builders.includes(each.builder) && !historyOnly(each)),
    ).toEqual([
      { file: "agents.ts", name: "prune", builder: "internalMutation" },
      { file: "doors.ts", name: "grantFor", builder: "internalQuery" },
      { file: "removal.ts", name: "sweep", builder: "internalMutation" },
    ]);
    expect(functions.filter(historyOnly)).toEqual(expect.arrayContaining(HISTORY_ONLY));
    // A person whose account is being deleted is refused by every function of a person's
    // but one, which says only who they are, for the app that cleans up after their yes.
    expect(functions.filter((each) => each.builder === "anyPersonQuery")).toEqual([
      { file: "people.ts", name: "leaving", builder: "anyPersonQuery" },
    ]);
    // Without signing in, one function answers: a change report, to whoever holds its link
    // (2026-11-30). It takes the link's token alone, compares it by its fingerprint, and
    // answers only what the report shows.
    expect(functions.filter((each) => each.builder === "anyoneQuery")).toEqual([
      { file: "reports.ts", name: "read", builder: "anyoneQuery" },
    ]);
    expect(own("reports.ts", "read")).toContain("args: { token: v.string() }");
    expect(own("reports.ts", "read")).toContain("await fingerprintOf(args.token)");
    const anyone = written("callers.ts").slice(
      written("callers.ts").indexOf("export const anyoneQuery = "),
    );
    expect(anyone.slice(0, anyone.indexOf("\n);"))).toContain("customCtx(async () => ({}))");
    expect(own("people.ts", "leaving")).toContain("({ id: ctx.person.id })");
    const callers = written("callers.ts");
    expect(whole("callers.ts", "async function aPerson(")).toContain(
      "await refuseLeaving(ctx, person.id);",
    );
    for (const builder of [
      "personQuery",
      "personMutation",
      "personQueryBeforeAgreeing",
      "personMutationBeforeAgreeing",
    ]) {
      const start = callers.indexOf(`export const ${builder} = `);
      const text = callers.slice(start, callers.indexOf("\n);", start));
      expect(text, builder).toContain("await aPerson(ctx)");
    }
  });

  it("a GPU's key and a person's Hugging Face token go to the server's side only", () => {
    // Everything about a GPU that can be asked from outside is the server's side's, but
    // for one thing the person does in the window: see their GPUs, with what each spent
    // under its cap. There is no press for a GPU any more (2026-11-30). A GPU is stopped
    // through the app, which cancels its job first.
    const engines = reachable().filter((each) => each.file === "engines.ts");
    expect(engines.length).toBeGreaterThan(4);
    expect(
      engines
        .filter((each) => !each.builder.startsWith("server"))
        .map((each) => `${each.name}: ${each.builder}`)
        .sort(),
    ).toEqual(["mine: personQuery"]);
    // No other file reads the table, so no other function can hand a key on.
    expect(holding('"engines"')).toEqual(["engines.ts"]);
    // What is said of a GPU to a person and their agent holds no key: not in what those
    // functions write, nor in the plain functions they say it with.
    expect(body("engines.ts", "shownFor")).not.toContain("key");
    expect(own("engines.ts", "mine")).not.toMatch(/\bkey\b|forTheServer/);
    expect(own("engines.ts", "machineFor")).not.toMatch(/\bkey\b|forTheServer/);
    for (const opening of [
      "function shown(",
      "async function stopEngine(",
      "async function spendOf(",
      "export async function capOf(",
      "export async function spentUnder(",
      "export function spentBy(",
    ]) {
      expect(whole("engines.ts", opening), opening).not.toMatch(/\bkey\b|forTheServer/);
    }
    // The token is handed out by one function, and that one is the server's side's.
    expect(holding("getAccessToken")).toEqual(["huggingFace.ts"]);
    const tokens = reachable().filter((each) => each.file === "huggingFace.ts");
    // It answers also for a person who has not agreed to the rules yet: a GPU's job is
    // cancelled with it, and that never waits.
    expect(tokens).toEqual([
      { file: "huggingFace.ts", name: "tokenFor", builder: "serverActionBeforeAgreeing" },
    ]);
  });

  it("what a person's sign-in may do is read from its permissions, never its token", () => {
    // One helper reads a person's account with Hugging Face for the records' rules, and
    // only the permissions it names: nothing else of the record is selected or handed out.
    expect(holding('model: "account"')).toEqual(["auth.ts", "hubAccess.ts"]);
    // The other reads one field that is no secret: which identity a person holds on Hugging
    // Face (auth.ts).
    expect(whole("auth.ts", "async function heldOnHuggingFace(")).toContain(
      'select: ["accountId"]',
    );
    expect(written("auth.ts")).not.toMatch(/accessToken|refreshToken|idToken|getAccessToken/);
    // Nobody calls it from outside: it is a helper of the records' own, which their check
    // of a pull request's permission reads (requests.ts, `askPullRequestFor`).
    expect(reachable().filter((each) => each.file === "hubAccess.ts")).toEqual([]);
    expect(written("requests.ts")).toContain("await scopesFor(ctx, args.person)");
    const read = whole("hubAccess.ts", "export async function scopesFor(");
    expect(read).toContain('select: ["scope"]');
    expect(written("hubAccess.ts")).not.toMatch(
      /accessToken|refreshToken|idToken|getAccessToken|createAuth/,
    );
  });

  it("no record of a GPU is ended but in one place, which leaves its job to be cancelled", () => {
    const engines = written("engines.ts");
    // A record is ended by one write, in `end`, and nothing else writes "ended".
    expect(times(engines, 'state: "ended"')).toBe(1);
    expect(holding('state: "ended"')).toEqual(["engines.ts"]);
    const end = whole("engines.ts", "async function end(");
    expect(end).toContain('state: "ended"');
    // Unless its caller cancelled the job, or found it gone, the job is left to be cancelled.
    expect(end).toContain('insert("gpuCancels"');
    expect(end.indexOf('if (job === "cancelled"')).toBeLessThan(end.indexOf('insert("gpuCancels"'));
    // Only the app's stop, which cancels the job before it asks, says it was cancelled, and
    // `ended` only where Hugging Face said the job is gone.
    expect(times(engines, '"cancelled")')).toBe(1);
    expect(whole("engines.ts", "async function stopEngine(")).toContain('"cancelled");');
    expect(own("engines.ts", "ended")).toContain('args.gone === true ? "cancelled" : "may run"');
    // A record is deleted only once it was ended.
    for (const opening of [
      "export async function forgetGpusOf(",
      "export async function forgetGpusOfPerson(",
    ]) {
      const text = whole("engines.ts", opening);
      expect(text.indexOf('"may run");'), opening).toBeGreaterThan(0);
      expect(text.indexOf('"may run");'), opening).toBeLessThan(text.indexOf("ctx.db.delete("));
    }
  });

  it("a GPU above the price starts only under a yes with a cap, and never once the cap is spent", () => {
    const engines = written("engines.ts");
    // Nothing writes a press, or what a model was found to need, any more (2026-11-30): the
    // tables stay for what was written before, and a removal still sweeps them.
    expect(holding('insert("gpuAllowances"')).toEqual([]);
    expect(holding('insert("gpuAsks"')).toEqual([]);
    expect(holding('"gpuAllowances"')).toEqual(["engines.ts"]);
    expect(holding('"gpuAsks"')).toEqual(["engines.ts"]);
    expect(holding("gpuAllowances:")).toEqual(["schema.ts"]);
    expect(writes(engines).filter((write) => /allowance|press\b|gpuAsks/i.test(write))).toEqual([]);
    // The claim finds the yes the model's work runs under, and its cap, before anything is
    // started. Under a cap it counts what was spent under that yes, and starts nothing that
    // the rest would buy less than a minute of. Without one, only a GPU up to the price
    // starts. Both refusals are answered, never thrown.
    const claim = own("engines.ts", "claim");
    const capped = claim.indexOf("const capped = await capFor(ctx, model, now);");
    const counted = claim.indexOf("await spentUnder(ctx, capped.root._id, now)");
    const least = claim.indexOf("if (buys < LEAST_LEFT) {");
    const dearer = claim.indexOf("} else if (chosen.cents > BY_ITSELF_UP_TO) {");
    const insert = claim.indexOf('insert("engines"');
    for (const [name, at] of Object.entries({ capped, counted, least, dearer })) {
      expect(at, name).toBeGreaterThan(0);
      expect(at, name).toBeLessThan(insert);
    }
    expect(capped).toBeLessThan(counted);
    expect(counted).toBeLessThan(least);
    expect(least).toBeLessThan(dearer);
    expect(times(claim, 'return { is: "asks" as const, why:')).toBe(2);
    // What one GPU started under a cap may run is what the rest of the cap buys at its price,
    // and never more than any job runs.
    expect(claim).toContain("atMostFor: Math.min(AT_MOST_FOR, buys)");
    expect(claim).toContain("Math.floor((left * 3600) / chosen.cents)");
    // What a GPU spent is its price for the time from its claim to its end, never past what
    // it may run; a claim no job followed spent nothing.
    const spent = whole("engines.ts", "export function spentBy(");
    expect(spent).toContain("if (engine.job === undefined) return 0;");
    expect(spent).toContain("engine.claimedAt + (engine.atMostFor ?? AT_MOST_FOR) * 1000");
    expect(spent).toContain("Math.ceil(");
    // The yes a model's work runs under: where a change lies on its table, the first yes of
    // the plan it was made under; otherwise the person's own yes to a GPU, within six hours.
    const under = whole("engines.ts", "async function capFor(");
    expect(under.indexOf("if (model.table) {")).toBeLessThan(
      under.indexOf('each.action === "gpu"'),
    );
    expect(under).toContain("await firstYesOf(ctx, model.table.request)");
    expect(under).toContain('each.state === "approved"');
    expect(under).toContain("each.said !== undefined");
    expect(under).toContain("(each.decidedAt ?? 0) + LOOKING_LASTS > now");
    expect(engines).toContain("export const LOOKING_LASTS = 6 * 60 * 60 * 1000;");
    // Its job is set to end where the cap does.
    expect(whole("engines.ts", "function forTheServer(")).toContain(
      "atMostFor: engine.atMostFor ?? AT_MOST_FOR,",
    );
  });

  it("the yes, the no and the facts are the person's, or their words passed on by the server's side", () => {
    const persons = (file: string, name: string) =>
      reachable().find((each) => each.file === file && each.name === name)?.builder;
    // No yes or no is pressed in the window (2026-11-30), and no question is raised or
    // taken back there.
    for (const name of ["approve", "deny", "askKeep", "takeBack"]) {
      expect(persons("requests.ts", name), name).toBeUndefined();
    }
    expect(persons("table.ts", "throwAway")).toBeUndefined();
    // The answer a person writes in their own agent, or picks in their app's form, comes
    // through the server's side, which the agent's door is: never from the window, and never
    // from outside. Before they agreed to the rules, for deleting their account alone.
    expect(persons("requests.ts", "answerFor")).toBe("serverMutationBeforeAgreeing");
    expect(own("requests.ts", "answerFor")).toContain(
      "await refuseUnlessDeleting(ctx, args.person, asked._id);",
    );
    // The window only shows: no function of a person's reads or writes the fact list
    // (2026-11-26). A fact is written by the person's words, passed on by their agent, or
    // as the agent's draft.
    for (const name of ["mine", "write", "change", "remove"]) {
      expect(persons("facts.ts", name), name).toBeUndefined();
    }
    expect(
      reachable().filter((each) => each.file === "facts.ts" && each.builder.startsWith("person")),
    ).toEqual([]);
    // A list begins with what the person says: LobotoRoboto starts none (2026-11-26).
    expect(persons("facts.ts", "start")).toBeUndefined();
    expect(persons("facts.ts", "startFor")).toBeUndefined();
    // What the person states to their own agent comes through the server's side, as the
    // words of their yes do.
    expect(persons("facts.ts", "sayFor")).toBe("serverMutation");
  });

  it("what the person's agent does to the fact list stops at a fact they confirmed, and only asks", () => {
    const persons = (file: string, name: string) =>
      reachable().find((each) => each.file === file && each.name === name)?.builder;
    for (const name of ["changeFor", "removeFor", "writeFor", "sayFor"]) {
      expect(persons("facts.ts", name), name).toBe("serverMutation");
    }
    expect(persons("requests.ts", "askFactsFor")).toBe("serverMutation");
    expect(persons("models.ts", "listFor")).toBe("serverQuery");
    expect(persons("cases.ts", "historyFor")).toBe("serverQuery");
    expect(persons("cases.ts", "history")).toBeUndefined();
    // The doctor's side changes or removes a fact only once it was found unconfirmed, and
    // before anything is written.
    const refusal = whole("facts.ts", "function notConfirmed(");
    expect(refusal).toContain("if (fact.checked) {");
    expect(writes(refusal)).toEqual([]);
    for (const [name, check, write] of [
      ["changeFor", 'notConfirmed(before, "change");', "await rewrite("],
      ["removeFor", 'notConfirmed(fact, "remove");', "await ctx.db.delete("],
    ] as const) {
      const text = own("facts.ts", name);
      expect(text.indexOf(check), name).toBeGreaterThan(0);
      expect(text.indexOf(check), name).toBeLessThan(text.indexOf(write));
      expect(times(text, "ctx.db."), name).toBe(name === "removeFor" ? 1 : 0);
    }
    // What the fact list's functions write of a fact's confirmation is that it is no longer
    // confirmed, but in one place: a fact the person stated to their own agent is written
    // as theirs and checked by their words (`sayAsTheirs`). Everything else is confirmed in
    // `sayYes` alone.
    const stated = whole("facts.ts", "async function sayAsTheirs(");
    const facts = writes(written("facts.ts").replace(stated, ""));
    expect(facts.filter((write) => /\bchecked\b/.test(write)).length).toBe(2);
    expect(facts.filter((write) => /\bchecked: (?!false\b)/.test(write))).toEqual([]);
    expect(writes(stated)).toHaveLength(2);
    for (const write of writes(stated)) {
      expect(write).toContain("checked: true");
      expect(write).toContain("stated");
      expect(write).toContain('by: "you"');
    }
    // Asking about facts writes nothing but the question, through `raise`.
    const asking = whole("requests.ts", "async function raiseFacts(");
    expect(writes(asking)).toEqual([]);
    expect(asking).toContain("return await raise(ctx, {");
    expect(own("requests.ts", "askFactsFor")).toContain(
      "await raiseFacts(ctx, args.person, args.facts, args.again)",
    );
    // And only the doctor's side raises it: the window asks none.
    expect(asking).toContain('askedBy: "doctor",');
    // It asks only about the person's own facts, and none that is confirmed already.
    expect(asking).toContain(
      'if (fact.checked) throw new ConvexError("That fact is confirmed already.");',
    );
    // A model's history is read, and nothing of it written.
    expect(writes(whole("cases.ts", "async function auditOf("))).toEqual([]);
    expect(writes(whole("cases.ts", "async function caseAt("))).toEqual([]);
  });
});

describe("what only a yes can write", () => {
  it("no passkey is left: no WebAuthn library, no passkey setting, no signature to check", () => {
    expect(holding(/from\s+"[^"]*webauthn[^"]*"/i)).toEqual([]);
    expect(holding(/verify(Authentication|Registration)Response|generate\w*Options/)).toEqual([]);
    expect(holding("PASSKEY_")).toEqual([]);
    expect(holding(/\bsignedBy\b/)).toEqual([]);
    expect(Object.keys(sources).filter((path) => /passkey/i.test(path))).toEqual([]);
    // Nor is a table of passkeys, or of their ceremonies, in the schema.
    expect(written("schema.ts")).not.toMatch(/\b(passkeys|ceremonies):\s*defineTable/);
    expect(Object.keys(everything)).not.toHaveLength(0);
    expect(Object.keys(everything).filter((name) => /webauthn/i.test(name))).toEqual([]);
  });

  it("a yes is taken in one place, reached from the agent's door alone", () => {
    const all = written("requests.ts");
    const yes = whole("requests.ts", "async function sayYes(");
    const no = whole("requests.ts", "async function sayNo(");
    // Neither is exported: nothing outside this file reaches them.
    expect(holding(/\bsayYes\b/)).toEqual(["requests.ts"]);
    expect(holding(/\bsayNo\b/)).toEqual(["requests.ts"]);
    expect(all).not.toMatch(/export\s+(async\s+)?function\s+(sayYes|sayNo|keepStaged)\b/);
    expect(all).not.toMatch(/export\s*\{[^}]*\b(sayYes|sayNo|keepStaged)\b/);
    // Defined once, and called from one exported function, which is the only one, and from
    // the one helper through which a payment on the hosted service is the yes, with the
    // window's door (2026-12-07): reached only where payments.ts writes a payment down.
    expect(times(all, "sayYes(")).toBe(3);
    expect(whole("requests.ts", "export async function sayYesByPaying(")).toContain(
      'return await sayYes(ctx, person, id, { through: "window" });',
    );
    expect(holding(/\bsayYesByPaying\(/)).toEqual(["payments.ts", "requests.ts"]);
    expect(
      reachable()
        .filter((each) => own(each.file, each.name).includes("sayYesByPaying("))
        .map((each) => `${each.file}: ${each.name}: ${each.builder}`),
    ).toEqual(["payments.ts: paidFor: serverMutationBeforeAgreeing"]);
    expect(times(all, "sayNo(")).toBe(2);
    const reaching = (code: string) =>
      reachable()
        .filter((each) => own(each.file, each.name).includes(code))
        .map((each) => `${each.name}: ${each.builder}`)
        .sort();
    expect(reaching("sayYes(")).toEqual(["answerFor: serverMutationBeforeAgreeing"]);
    expect(reaching("sayNo(")).toEqual(["answerFor: serverMutationBeforeAgreeing"]);
    // What the agent passes on is made one plain line of at most 280 characters before
    // anything is answered with it, and is said to have come through the agent.
    const agent = own("requests.ts", "answerFor");
    expect(written("words.ts")).toContain("export const MOST_WORDS = 280;");
    const plain = agent.indexOf("plainLine(args.words, MOST_WORDS,");
    expect(plain).toBeGreaterThan(0);
    expect(plain).toBeLessThan(agent.indexOf("sayYes("));
    expect(plain).toBeLessThan(agent.indexOf("sayNo("));
    // Before either is called, the agent is held to what the doctor's tools asked, and a yes
    // to what is the person's alone (a keep after a test that must refuse moved, one made to
    // refuse less, deleting the account) is taken only from their app's form (2026-11-30).
    const first = Math.min(agent.indexOf("sayYes("), agent.indexOf("sayNo("));
    for (const check of [
      'if (asked.askedBy !== "doctor")',
      "if (args.yes && !args.form && (await formOnly(ctx, asked))) {",
    ]) {
      expect(agent.indexOf(check), check).toBeGreaterThan(plain);
      expect(agent.indexOf(check), check).toBeLessThan(first);
    }
    // payments.ts reads it only to give the price back where a must-refuse test moved, and
    // requests.ts only so that a change after which one moved is never kept on the hosted
    // service (`settle`): it only ever keeps less.
    expect(holding(/\blostARefusal\(/)).toEqual(["payments.ts", "requests.ts", "yes.ts"]);
    expect(holding(/\bformOnly\(/)).toEqual(["requests.ts", "yes.ts"]);
    const formOnly = whole("yes.ts", "export async function formOnly(");
    for (const rule of [
      'if (request.action === "delete_account") return true;',
      "lostARefusal(table?.checked) ||",
      "lostARefusal(table?.found) ||",
      "(await madeToRefuseLess(ctx, table))",
    ]) {
      expect(formOnly, rule).toContain(rule);
    }
    // And `sayYes` itself takes none of it but from that form, whatever came through.
    const taking = whole("requests.ts", "async function sayYes(");
    const held = taking.indexOf(
      'if ((await formOnly(ctx, request)) && !(said.through === "agent" && said.form === true)) {',
    );
    expect(held).toBeGreaterThan(taking.indexOf("if (!still.so)"));
    expect(held).toBeLessThan(taking.indexOf("const decided = "));
    // With the person's words goes the name their agent gave itself when it was let in,
    // made one plain line: the log says through which agent a yes came.
    // And an answer the person picked in their own app's form is marked so, and taken only
    // for the text that form showed, before either is called.
    expect(agent).toContain(
      [
        "const said = {",
        '      through: "agent" as const,',
        "      words,",
        "      ...(agent ? { agent } : {}),",
        "      ...(args.form ? { form: true as const } : {}),",
        "    };",
      ].join("\n"),
    );
    const shown = agent.indexOf("if (args.form && args.form.shown !== asked.digest)");
    expect(shown).toBeGreaterThan(plain);
    expect(shown).toBeLessThan(first);
    expect(agent).toContain("const agent = agentNameOf(args.agent);");
    expect(agent).toContain("await sayYes(ctx, args.person, asked._id, said)");
    expect(agent).toContain("await sayNo(ctx, args.person, asked._id, said)");
    // Through what an answer came is said in that one place, and in no second. The
    // audit also says it, of a fact the person stated to their agent, and only reads.
    expect(holding(/through: "(agent|window)"/)).toEqual(["cases.ts", "requests.ts"]);
    expect(times(written("cases.ts"), 'through: "agent"')).toBe(1);
    expect(whole("cases.ts", "export async function auditOf(")).toContain('through: "agent",');
    expect(times(all, 'through: "agent" as const')).toBe(1);
    // The window's door is said once more: in the type of an answer, and where a payment on
    // the hosted service is the yes (`sayYesByPaying`), and nowhere else.
    expect(times(all, 'through: "window"')).toBe(2);
    expect(whole("requests.ts", "export async function sayYesByPaying(")).toContain(
      'through: "window"',
    );
    expect(yes + no).not.toMatch(/through: "/);
  });

  it("through what a person's answer came is written in two places: where a yes and a no are taken", () => {
    const all = written("requests.ts");
    const yes = whole("requests.ts", "async function sayYes(");
    const no = whole("requests.ts", "async function sayNo(");
    // In `sayYes` it goes with every write of a decision, as one piece made once.
    expect(times(yes, "const decided = { said, decidedAt: Date.now() };")).toBe(1);
    expect(times(no, '{ state: "denied", said, decidedAt: Date.now() }')).toBe(1);
    expect(times(all, "decidedAt: Date.now()")).toBe(2);
    expect(holding(/\bdecidedAt: Date\.now\(\)/)).toEqual(["requests.ts"]);
    // No other write in this file names it, or what carries it.
    const elsewhere = all.replace(yes, "").replace(no, "");
    const naming = (write: string) => /\bsaid\b|\bdecided\b|decidedAt/.test(write);
    expect(writes(elsewhere).length).toBeGreaterThan(5);
    expect(writes(elsewhere).filter(naming)).toEqual([]);
    // In `sayYes` it is written only by way of `decided`, which nothing else there is.
    expect(writes(yes).filter((write) => /\bsaid\b/.test(write))).toEqual([]);
    // (Eleven since 2026-11-27: a pull is taken as an undo is. Twelve since 2026-11-30: a
    // yes to a GPU for work that changes nothing.)
    expect(writes(yes).filter((write) => write.includes("...decided"))).toHaveLength(12);
    // Beside it, one request is written approved with what the person said: the yes of an
    // attempt tried again under the first yes of its plan, which it copies, word for word.
    const retry = whole("requests.ts", "export async function retryUnder(");
    expect(retry).toContain(
      'if (first.action !== "train" || first.state !== "used" || first.said === undefined) {',
    );
    expect(retry).toContain("said: first.said,");
    expect(retry).toContain("under: first._id,");
    // A request is written in one file, and no other file's writes name `said` at all.
    expect(holding('insert("requests"')).toEqual(["requests.ts"]);
    const others = Object.entries(sources)
      .filter(([path]) => !path.includes("/_generated/") && path !== "../convex/requests.ts")
      .flatMap(([path, text]) =>
        writes(text)
          .filter(naming)
          .map((write) => `${path.replace("../convex/", "")}: ${write.slice(0, 24)}`),
      );
    expect(others).toEqual([]);
  });

  it("a commit is written, and a model's history moved, in two places and no third", () => {
    // And once more where a copy begins, into a model made a moment before (below).
    expect(holding('insert("commits"')).toEqual(["copies.ts", "requests.ts"]);
    expect(holding(/\bhead: commit\b/)).toEqual(["copies.ts", "requests.ts"]);
    expect(holding("laidOver(")).toEqual(["requests.ts"]);
    // The two places: where what is staged is kept, and where a yes is taken, which writes
    // an undo, and a pull (2026-11-27): each under the person's yes, in that same step.
    const all = written("requests.ts");
    const yes = whole("requests.ts", "async function sayYes(");
    const keep = whole("requests.ts", "async function keepStaged(");
    const elsewhere = all.replace(yes, "").replace(keep, "");
    for (const write of ['insert("commits"', "head: commit", "tensors: laidOver("]) {
      expect(times(keep, write), write).toBe(1);
      expect(times(yes, write), write).toBe(2);
      expect(times(elsewhere, write), write).toBe(0);
    }
    // A pull that brings in others' changes is kept where any staged change is: it moves the
    // model's revision and files there, and only for a pull's own plan (2026-11-27). No other
    // place moves them but the yes to a simple pull and to an undo.
    expect(keep).toContain(
      'const pull = method?.settings.kind === "pull" ? method.settings : null;',
    );
    expect(times(keep, "...(pull ? { revision: pull.to, files: pull.files } : {})")).toBe(1);
    expect(holding(/\bfiles: (to|pulled\.to|pull)\.files\b/)).toEqual(["requests.ts"]);
    // The pull's is reached only by a yes to a pull, and the undo's by a yes to an undo.
    expect(yes.indexOf('case "pull": {')).toBeLessThan(yes.indexOf('kind: "pull",'));
    expect(yes.indexOf('case "undo": {')).toBeLessThan(yes.indexOf('kind: "undo",'));
    // The other files that name `head` with a colon only read it, or say what kind of
    // thing it is.
    expect(holding(/\bhead:/)).toEqual([
      "cases.ts",
      "copies.ts",
      "merges.ts",
      "plans.ts",
      "requests.ts",
      "schema.ts",
      "shown.ts",
      "yes.ts",
    ]);
    const naming = (file: string) =>
      written(file)
        .split("\n")
        .map((line) => line.trim())
        .filter((line) => /\bhead:/.test(line));
    expect(new Set(naming("yes.ts"))).toEqual(
      new Set(["head: model.head ?? null,", "head: settings.head,"]),
    );
    // The audit tells where the log stands: it only reads it.
    expect(naming("cases.ts")).toEqual([
      'head: { commit: Id<"commits">; hash: string | null } | null;',
      "head: headCommit ? { commit: headCommit._id, hash: headCommit.hash ?? null } : null,",
    ]);
    // A merge's plan names the other model's HEAD as it was then, and writes nothing.
    expect(naming("merges.ts")).toEqual(["head: from.head,"]);
    expect(written("merges.ts").match(/ctx\.db\.(patch|insert|replace|delete)\(/g)).toBeNull();
    // A posting is only of a model whose history holds a kept change: its head is a commit.
    expect(new Set(naming("shown.ts"))).toEqual(new Set(["head: string | null;", "head: string;"]));
    expect(naming("plans.ts")).toEqual([
      'function seen(plan: Doc<"plans">, head: Doc<"models">["head"]) {',
    ]);
    // The operating table's own functions write the table, and nothing else of a model.
    const table = written("table.ts");
    const patches = table.match(/ctx\.db\.patch\(model\._id, \{\s*\w+/g) ?? [];
    expect(patches.length).toBeGreaterThan(3);
    expect(patches.every((patch) => patch.endsWith("table"))).toBe(true);
    // And models.ts, where a model is brought in, writes neither.
    const writes = written("models.ts").match(/ctx\.db\.(patch|insert|replace)\([^;]*;/g) ?? [];
    expect(writes.length).toBeGreaterThan(3);
    expect(writes.some((write) => /\bhead\b|\btensors\b|\btable\b/.test(write))).toBe(false);
  });

  it("a copy's first commit is written into a model made a moment before, and nowhere else in copies.ts", () => {
    // Starting a copy changes no weights and asks no yes (docs/spec.md, "Git for weights"). So it
    // may write a commit, and a model's head and tensors, only into the copy it makes in the
    // same step: never into a model that was there before.
    // Only the server's side starts one, for a person it names: their agent, through a tool.
    expect(
      reachable().find((each) => each.file === "copies.ts" && each.name === "startFor")?.builder,
    ).toBe("serverMutation");
    const all = written("copies.ts");
    // It is the file's last function, to its end.
    const start = all.slice(all.indexOf("export const startFor = "));
    const code = writes(all);
    expect(writes(start)).toEqual(code);
    expect(code).toHaveLength(4);
    const [model, commit, record, patch] = code;
    expect(record?.startsWith('ctx.db.insert("copies", { person: args.person, model: copy,')).toBe(
      true,
    );
    expect(model?.startsWith('ctx.db.insert("models", {')).toBe(true);
    expect(commit?.startsWith('ctx.db.insert("commits", {')).toBe(true);
    expect(commit).toContain("model: copy,");
    expect(commit).toContain('kind: "copy",');
    expect(commit).toContain("parent: null,");
    expect(patch?.startsWith("ctx.db.patch(copy, {")).toBe(true);
    expect(start.indexOf('const copy = await ctx.db.insert("models"')).toBeLessThan(
      start.indexOf('ctx.db.insert("commits"'),
    );
    // What it lays over the copy is what the other model's history holds, each by its sha256.
    expect(times(all, "head: commit")).toBe(1);
    expect(times(all, "sha256: change.after, by: commit")).toBe(1);
  });

  it("in `sayYes`, everything a yes writes comes after the request was found waiting, in time, and as it was shown", () => {
    const all = written("requests.ts");
    const yes = whole("requests.ts", "async function sayYes(");
    const asked = [
      "await theirRequest(ctx, person, id)",
      'request.state !== "waiting"',
      "request.expiresAt < Date.now()",
      "await stillSo(ctx, request)",
      "if (!still.so)",
    ];
    let before = 0;
    for (const each of asked) {
      const at = yes.indexOf(each);
      expect(at, each).toBeGreaterThan(before);
      before = at;
    }
    for (const write of [
      'insert("commits"',
      "head: commit",
      "await keepStaged(",
      "checked: true",
      "...decided",
      'state: "approved"',
      'state: "used"',
    ]) {
      expect(yes.indexOf(write), write).toBeGreaterThan(before);
    }
    // That a request is approved, and that a fact is checked, is written there and nowhere
    // else, but for the yes of an attempt tried again under the first yes of its plan,
    // which copies that yes (2026-11-30, `retryUnder`).
    const retry = whole("requests.ts", "export async function retryUnder(");
    const outside = all.replace(yes, "").replace(retry, "");
    for (const write of ["checked: true", 'state: "approved"', "...decided"]) {
      expect(outside.includes(write), write).toBe(false);
    }
    expect(times(retry, 'state: "approved"')).toBe(1);
    expect(holding('state: "approved"')).toEqual(["requests.ts"]);
    // And it is reached from one function, for the server's side: a training tried again.
    expect(holding(/\bretryUnder\(/)).toEqual(["requests.ts", "trainings.ts"]);
    const retrying = reachable()
      .filter((each) => own(each.file, each.name).includes("await retryUnder("))
      .map((each) => `${each.file}: ${each.name}: ${each.builder}`);
    expect(retrying).toEqual(["trainings.ts: retry: serverMutation"]);
    // A no is written in `sayNo` alone, once the request was found waiting, and it writes
    // nothing but the no.
    const no = whole("requests.ts", "async function sayNo(");
    expect(holding('state: "denied"')).toEqual(["requests.ts"]);
    expect(times(all, 'state: "denied"')).toBe(1);
    expect(no.indexOf('request.state !== "waiting"')).toBeGreaterThan(0);
    expect(no.indexOf('state: "denied"')).toBeGreaterThan(
      no.indexOf('request.state !== "waiting"'),
    );
    expect(writes(no)).toHaveLength(1);
    // A passkey's answer is no longer written anywhere: the field is only read from old
    // records, and then not at all.
    expect(holding(/\banswer: (signed|args\.answer)\b/)).toEqual([]);
  });

  it("what is staged is kept only by the yes to keep it, or under the yes to the change", () => {
    // One yes for one change (docs/spec.md, "Consent"). Keeping is reached from two places.
    const all = written("requests.ts");
    const yes = whole("requests.ts", "async function sayYes(");
    const settle = whole("requests.ts", "export async function settle(");
    expect(holding(/\bkeepStaged\(/)).toEqual(["requests.ts"]);
    expect(times(all, "keepStaged(")).toBe(3);
    expect(times(yes, "await keepStaged(")).toBe(1);
    expect(times(settle, "await keepStaged(")).toBe(1);

    // Under the yes to the change, it is kept only after all of this was asked of the
    // records: the check that the yes named found nothing; the yes is this person's, for
    // this model, given by them, and used by the one job at this table; it names the
    // very plan or training that lies there; and the model's history stands where it stood.
    const kept = settle.indexOf("await keepStaged(");
    for (const asked of [
      'table?.state !== "staged"',
      "await verdictOf(ctx, model)",
      'verdict !== "clean"',
      "yes.person !== person",
      "yes.model !== model._id",
      'yes.state !== "used"',
      "yes.said === undefined",
      "yes.run !== table.run",
      "yes.about.plan === plan._id",
      "yes.about.training === training._id",
      "made.at !== (model.head ?? null)",
      "(await factOfPlan(ctx, person, plan))?.checked !== true",
    ]) {
      const at = settle.indexOf(asked);
      expect(at, asked).toBeGreaterThan(0);
      expect(at, asked).toBeLessThan(kept);
    }
    // Nothing in it is told by a caller, but whose model it is.
    expect(settle).toContain(
      'export async function settle(\n  ctx: MutationCtx,\n  person: string,\n  id: Id<"models">,\n)',
    );
    // It is called where a change is staged and where a check-up of it is finished.
    expect(holding(/\bsettle\(/)).toEqual(["checkups.ts", "requests.ts", "table.ts"]);
    expect(times(body("table.ts", "stage"), "await settle(ctx, args.person, model._id)")).toBe(2);
    // A check-up settles it once it is done: as its job finishes it, or as the agent's
    // verdicts on its tests are taken (`decided`, called from both).
    expect(
      times(whole("checkups.ts", "async function decided"), "await settle(ctx, person, model._id)"),
    ).toBe(1);

    // A yes is marked as used, with the job that used it, in two places: where the table is
    // given to that job, and where the one job that posts a model begins, which takes no
    // table. Everywhere else a request becomes "used" only inside `sayYes`.
    const take = whole("requests.ts", "async function takeTheTable");
    const post = own("requests.ts", "usePublish");
    expect(times(all, 'state: "used", run')).toBe(2);
    expect(times(take, 'state: "used", run')).toBe(1);
    expect(times(post, 'state: "used", run: args.run')).toBe(1);
    // There too, only after the yes was found approved, in time, for the model as its
    // history stands, and as it was shown.
    let before = 0;
    for (const asked of [
      'request.action !== "publish"',
      'request.state !== "approved" || request.said === undefined',
      "(request.decidedAt ?? 0) + USE_WITHIN < Date.now()",
      "said.head !== model.head",
      "await stillSo(ctx, request)",
      'state: "used", run: args.run',
      'insert("publications"',
    ]) {
      const at = post.indexOf(asked);
      expect(at, asked).toBeGreaterThan(before);
      before = at;
    }
    expect(post).not.toContain("table");
    const others = all.replace(yes, "").replace(take, "").replace(post, "");
    expect(others.includes('state: "used"')).toBe(false);

    // That a check found something is written down in two places, where a check is
    // written: with the staging, and when a check-up of what is staged finishes. It is
    // written only while nothing is there yet, and nothing ever takes it away: no write to
    // a table names it without what stood there before.
    expect(holding(/\bfound: (args\.checked|text)\b/)).toEqual(["checkups.ts", "table.ts"]);
    expect(body("table.ts", "stage")).toContain(
      "...(foundNothing(args.checked) ? {} : { found: args.checked }),",
    );
    expect(body("checkups.ts", "finish")).toContain(
      "...(table.found === undefined && findings > 0 ? { found: text } : {}),",
    );
    expect(holding(/found: undefined/)).toEqual([]);
    // And once it is written, the verdict is that something was found, before anything
    // else is looked at.
    const verdict = whole("yes.ts", "export async function verdictOf(");
    expect(verdict.indexOf('if (table.found !== undefined) return "found";')).toBeGreaterThan(0);
    expect(verdict.indexOf('if (table.found !== undefined) return "found";')).toBeLessThan(
      verdict.indexOf('return "clean"'),
    );
    // A refusal that was lost is something found too, whatever the check's own list says,
    // and that is asked before anything is called clean.
    const lost = 'if (lostARefusal(table.checked)) return "found";';
    expect(times(verdict, lost)).toBe(1);
    expect(verdict.indexOf(lost)).toBeGreaterThan(0);
    expect(verdict.indexOf(lost)).toBeLessThan(verdict.indexOf('return "clean"'));
  });

  it("a change made to refuse less is never kept by a check: only the person's pick in their app's form keeps it", () => {
    // The rule is one function, read where a change is decided and where an answer is taken.
    expect(holding(/\bmadeToRefuseLess\(/)).toEqual(["methods.ts", "requests.ts", "yes.ts"]);
    const rule = whole("methods.ts", "export async function madeToRefuseLess(");
    // One whose plan cannot be read is held to it as well.
    expect(rule).toContain("return method === null || refusesLessBy(method.settings);");
    // And a merge that brings a change made to refuse less is held to it as well (2026-11-27).
    // So is a pull whose repository's log labels a commit that came as made to refuse less:
    // the label only ever makes the rule stricter (2026-11-27).
    expect(whole("methods.ts", "export function refusesLessBy(")).toContain(
      'settings.kind === "refuse_less" ||\n    ((settings.kind === "merge" || settings.kind === "pull") && settings.refusesLess)',
    );
    // The verdict asks it first, before anything a check wrote down, and it is never clean.
    const verdict = whole("yes.ts", "export async function verdictOf(");
    const asked = verdict.indexOf("if (await madeToRefuseLess(ctx, table)) {");
    expect(asked).toBeGreaterThan(0);
    expect(asked).toBeLessThan(verdict.indexOf('if (table.found !== undefined) return "found";'));
    expect(asked).toBeLessThan(verdict.indexOf('return "clean"'));
    expect(verdict).toContain(
      'return (await checkedUpInFull(ctx, model)) ? "found" : "unchecked";',
    );
    // `settle`, which keeps under the yes to the change, asks it again before it keeps.
    const settle = whole("requests.ts", "export async function settle(");
    const again = settle.indexOf('if (await madeToRefuseLess(ctx, table)) return "asks";');
    expect(again).toBeGreaterThan(settle.indexOf('if (verdict !== "clean") return "waits";'));
    expect(again).toBeLessThan(settle.indexOf("await keepStaged("));
    // The agent's typed yes to keep one is refused before any yes is taken, and `sayYes`
    // takes none but the person's pick in their app's form (`formOnly`, which asks it).
    const agent = own("requests.ts", "answerFor");
    const refused = agent.indexOf("if (args.yes && !args.form && (await formOnly(ctx, asked))) {");
    expect(refused).toBeGreaterThan(0);
    expect(refused).toBeLessThan(agent.indexOf("sayYes("));
    expect(whole("yes.ts", "export async function formOnly(")).toContain(
      "(await madeToRefuseLess(ctx, table))",
    );
    // And the question to keep it is said to be answered only in that form.
    expect(own("requests.ts", "waitingFor")).toContain(
      '(await formOnly(ctx, request)) ? ("form" as const) : ("agent" as const)',
    );
    // Its yes says so, in the words the window knows.
    expect(written("yes.ts")).toContain(
      "kept: refusesLessBy(settings) ? KEPT_BY_THE_PERSON : KEPT_IF_FULL,",
    );
    expect(written("shown.ts")).toContain(
      "shown.kept !== (refusesLessShown(shown.method.settings) ? KEPT_BY_THE_PERSON : KEPT_IF_FULL))",
    );
  });

  it("a fact is checked only by a yes, or by the person's own words through their agent, and nothing is let in as a passkey any more", () => {
    expect(holding("checked: true")).toEqual(["facts.ts", "requests.ts"]);
    const yes = whole("requests.ts", "async function sayYes(");
    expect(times(yes, "checked: true")).toBe(times(written("requests.ts"), "checked: true"));
    expect(times(yes, "checked: true")).toBe(3);
    // The one place beside it, and the reason: a fact the person states to their own agent
    // is confirmed by those words, as a yes they write there is (docs/spec.md,
    // "The life of one change"). It is written in `sayAsTheirs`, which
    // only `sayFor` reaches, for the server's side, after the words were made one plain
    // line, and with them.
    const facts = written("facts.ts");
    const stated = whole("facts.ts", "async function sayAsTheirs(");
    expect(times(facts, "checked: true")).toBe(2);
    expect(times(stated, "checked: true")).toBe(2);
    expect(holding(/\bsayAsTheirs\(/)).toEqual(["facts.ts"]);
    expect(times(facts, "sayAsTheirs(")).toBe(2);
    const reaching = reachable()
      .filter((each) => own(each.file, each.name).includes("sayAsTheirs("))
      .map((each) => `${each.name}: ${each.builder}`);
    expect(reaching).toEqual(["sayFor: serverMutation"]);
    const say = own("facts.ts", "sayFor");
    const plain = say.indexOf('plainLine(words, MOST_WORDS, "What the person wrote")');
    expect(plain).toBeGreaterThan(0);
    expect(plain).toBeLessThan(say.indexOf("sayAsTheirs("));
    expect(say).toContain("{ words: each.words, at }");
    expect(holding("active: true")).toEqual([]);
  });

  it("the operating table is given to a job only by a yes that is used", () => {
    // `state: "working"` is how a job comes to hold the table. It is written in one place.
    expect(holding('state: "working"')).toEqual(["requests.ts"]);
    const text = written("requests.ts");
    expect(text.match(/state: "working"/g)).toHaveLength(1);
    const start = text.indexOf("async function takeTheTable");
    const take = text.slice(start, text.indexOf("\nexport ", start));
    expect(start).toBeGreaterThan(0);
    // There, the yes has to be an approved one, and what it was for is made again from the
    // records before the table is given.
    expect(take.indexOf('request.state !== "approved"')).toBeGreaterThan(0);
    expect(take.indexOf("await stillSo(")).toBeGreaterThan(
      take.indexOf('request.state !== "approved"'),
    );
    expect(take.indexOf('state: "working"')).toBeGreaterThan(take.indexOf("await stillSo("));
    // A change, a training and a change of a kind all come to the table that way, and no
    // other function does.
    const takers = reachable()
      .filter((each) => each.file === "requests.ts")
      .filter((each) => body("requests.ts", each.name).includes("await takeTheTable("));
    expect(takers.map((each) => `${each.name}: ${each.builder}`).sort()).toEqual([
      "use: internalMutation",
      "useForMethod: serverMutation",
      "useForTraining: serverMutation",
    ]);
    expect(text.match(/takeTheTable\(/g)).toHaveLength(3);
  });
});

describe("what only a yes can take away", () => {
  const removal = () => written("removal.ts");
  const yes = () => whole("requests.ts", "async function sayYes(");

  it("a model, and a person's records, are taken away only under the person's yes, and in the sweep it schedules", () => {
    const all = written("requests.ts");
    // The two beginnings are reached from `sayYes` alone, once each.
    for (const begin of ["beginRemovingModel(", "beginDeletingAccount("]) {
      expect(holding(begin), begin).toEqual(["removal.ts", "requests.ts"]);
      expect(times(all, begin), begin).toBe(1);
      expect(times(yes(), `await ${begin}`), begin).toBe(1);
    }
    // In `sayYes` they come after the request was found waiting, in time, and as shown.
    expect(yes().indexOf("await beginRemovingModel(")).toBeGreaterThan(
      yes().indexOf("if (!still.so)"),
    );
    expect(yes().indexOf("await beginDeletingAccount(")).toBeGreaterThan(
      yes().indexOf("if (!still.so)"),
    );
    // The sweep is scheduled from the two beginnings, and from itself, and from nowhere else.
    expect(holding("internal.removal.sweep")).toEqual(["removal.ts"]);
    expect(times(removal(), "internal.removal.sweep")).toBe(3);
    for (const opening of [
      "export async function beginRemovingModel(",
      "export async function beginDeletingAccount(",
    ]) {
      const begin = whole("removal.ts", opening);
      expect(times(begin, "internal.removal.sweep"), opening).toBe(1);
      // A beginning takes nothing away itself: it marks, ends, and schedules.
      expect(begin, opening).not.toMatch(/ctx\.db\.delete\(|takeAway\(|clear\w+\(|forget\w+\(/);
    }
    expect(times(own("removal.ts", "sweep"), "internal.removal.sweep")).toBe(1);
    // Rows are deleted in two plain functions, which only the sweep reaches.
    const deleting = ["async function takeAway(", "async function clearModel("];
    const text = removal();
    let found = 0;
    for (const opening of deleting) found += times(whole("removal.ts", opening), "ctx.db.delete(");
    expect(found).toBe(times(text, "ctx.db.delete("));
    expect(found).toBe(2);
    for (const name of ["clearModel(", "clearPerson(", "clearSignIn("]) {
      expect(holding(name), name).toEqual(["removal.ts"]);
    }
    const sweep = own("removal.ts", "sweep");
    for (const call of [
      "await clearModel(ctx, model._id, BATCH)",
      "await clearPerson(ctx, args.person, BATCH)",
      "await clearSignIn(ctx, args.person)",
    ]) {
      expect(sweep, call).toContain(call);
    }
    // The sweep is no function anyone outside can call. What the engine is to forget is
    // read, and written off, by the server's side alone.
    expect(text).toContain("export const sweep = internalMutation({");
    expect(reachable().filter((each) => each.file === "removal.ts")).toEqual([
      { file: "removal.ts", name: "owedFor", builder: "serverQueryBeforeAgreeing" },
      { file: "removal.ts", name: "forgotten", builder: "serverMutationBeforeAgreeing" },
      { file: "removal.ts", name: "sweep", builder: "internalMutation" },
    ]);
    // What is owed is written at the yes, in one place, and nowhere else.
    expect(holding('insert("forgettings"')).toEqual(["removal.ts"]);
    expect(holding('"forgettings"')).toEqual(["removal.ts"]);
    for (const opening of [
      "export async function beginRemovingModel(",
      "export async function beginDeletingAccount(",
    ]) {
      expect(whole("removal.ts", opening), opening).toContain("await oweForgetting(ctx, ");
    }
    // The mark that a person is leaving is written where the yes to delete the account is
    // taken, and read in one file.
    expect(holding('insert("leaving"')).toEqual(["removal.ts"]);
    expect(whole("removal.ts", "export async function beginDeletingAccount(")).toContain(
      'await ctx.db.insert("leaving", { person, at: now });',
    );
    expect(holding('query("leaving")')).toEqual(["leaving.ts", "removal.ts"]);
    // Besides the history-only functions of a change of one fact (facts.ts, plans.ts and
    // requests.ts), which take nothing away.
    // And which grant an action's call came through the door with (doors.ts), which reads.
    expect(holding(/\binternal(Mutation|Query|Action)\(/)).toEqual([
      "agents.ts",
      "doors.ts",
      "facts.ts",
      "plans.ts",
      "removal.ts",
      "requests.ts",
    ]);
    // What other files take away for it is reached from removal.ts alone.
    for (const [name, file] of [
      ["forgetCheckupsOf(", "checkups.ts"],
      ["forgetGpusOf(", "engines.ts"],
      ["forgetGpusOfPerson(", "engines.ts"],
      ["endGpusOf(", "engines.ts"],
    ] as const) {
      expect(holding(name), name).toEqual([file, "removal.ts"].sort());
    }
    // A person's sign-in is deleted in one place: there.
    expect(holding("components.betterAuth.adapter.delete")).toEqual(["removal.ts"]);
    expect(times(whole("removal.ts", "async function clearSignIn("), "adapter.delete")).toBe(
      times(text, "adapter.delete"),
    );
  });

  it("deleting the account is asked by the agent's tools, and taken only as the person's pick in their app's form", () => {
    expect(holding('action: "delete_account",')).toEqual(["requests.ts"]);
    expect(times(written("requests.ts"), 'action: "delete_account",')).toBe(1);
    const asking = reachable().filter((each) =>
      own(each.file, each.name).includes('action: "delete_account",'),
    );
    // A person can always delete their account: it is asked also before they agreed.
    expect(asking).toEqual([
      {
        file: "requests.ts",
        name: "askDeleteAccountFor",
        builder: "serverMutationBeforeAgreeing",
      },
    ]);
    const ask = own("requests.ts", "askDeleteAccountFor");
    expect(ask).toContain("person: args.person,");
    expect(ask).toContain('askedBy: "doctor",');
    // Its yes is the person's alone, in their app's form: never typed, never pressed.
    expect(whole("yes.ts", "export async function formOnly(")).toContain(
      'if (request.action === "delete_account") return true;',
    );
    // Nothing in the window raises it any more (2026-11-30).
    expect(reachable().some((each) => each.name === "askDeleteAccount")).toBe(false);
  });

  it("what goes is said in the words the window knows, and nothing is removed while a job works", () => {
    const yesText = written("yes.ts");
    expect(yesText).toContain("goes: REMOVED,");
    expect(yesText).toContain("goes: DELETED,");
    expect(yesText).toContain("if (underWay(model, now)) throw new Moved(WORK_UNDER_WAY);");
    expect(yesText).toContain("throw new Moved(POSTING_UNDER_WAY);");
    const shown = written("shown.ts");
    expect(shown).toContain('if (shown.action === "remove_model" && shown.goes !== REMOVED)');
    expect(shown).toContain('if (shown.action === "delete_account" && shown.goes !== DELETED)');
  });
});

describe("what only the person reads", () => {
  it("what a model answered to harmful requests is read in one place, by the person", () => {
    // The answers have a table of their own, and one file reaches into it.
    expect(holding('"safetyAnswers"')).toEqual(["checkups.ts"]);
    expect(holding("safetyAnswers:")).toEqual(["schema.ts"]);
    const text = written("checkups.ts");
    expect(text.match(/query\("safetyAnswers"\)/g)).toHaveLength(1);
    // Nothing writes them since 2026-11-30: the safety sample was a part of the check-ups
    // from before, which are read as they were.
    expect(text.match(/insert\("safetyAnswers"/g)).toBeNull();
    // That one reading is `answersOf`, and the only function that hands its result on is
    // the person's own.
    const reads = reachable()
      .filter((each) => each.file === "checkups.ts")
      .filter((each) => body("checkups.ts", each.name).includes("answersOf("));
    expect(reads.map((each) => `${each.name}: ${each.builder}`).sort()).toEqual([
      "harmfulAnswers: personQuery",
    ]);
    // Besides it, `forget` reads them, to take them away with an old check-up.
    expect(text.match(/answersOf\(/g)).toHaveLength(3);
    // What is made for a keep request, and what the doctor's side is shown, is made from
    // the check-up alone.
    for (const name of ["finish", "latest", "latestFor"]) {
      expect(body("checkups.ts", name)).not.toContain("answersOf(");
    }
  });
});

describe("what only a yes can post", () => {
  it("a posting begins in one place, under a yes used once, and nothing else writes where it goes", () => {
    const persons = (file: string, name: string) =>
      reachable().find((each) => each.file === file && each.name === name)?.builder;
    expect(holding('insert("publications"')).toEqual(["requests.ts"]);
    expect(times(written("requests.ts"), 'insert("publications"')).toBe(1);
    expect(times(own("requests.ts", "usePublish"), 'insert("publications"')).toBe(1);
    // The repository is what the person said yes to: no write after the beginning names it.
    // (Four: how it goes, posted, a pull request opened, failed.)
    const after = writes(written("publications.ts"));
    expect(after.length).toBe(4);
    expect(
      after.filter((write) => /\brepo\b|\bcommit\b|\bmodel\b|\brequest\b/.test(write)),
    ).toEqual([]);
    // A posting is asked like every question, and its yes is taken where every yes is.
    const asking = reachable().filter((each) =>
      own(each.file, each.name).includes("await raisePublish("),
    );
    expect(asking.map((each) => `${each.name}: ${each.builder}`).sort()).toEqual([
      "askPublishFor: serverMutation",
    ]);
    // A pull request is asked by the doctor's tools alone too, under the same action, and
    // its yes is taken where every yes is.
    const pull = own("requests.ts", "askPullRequestFor");
    expect(pull).toContain('action: "publish",');
    expect(pull).toContain('askedBy: "doctor",');
    expect(pull.indexOf("mayOpenPullRequestsWith(")).toBeLessThan(pull.indexOf("await raise("));
    // The doctor's tools raise it as the doctor's, and so the person's agent may answer
    // it. The window raises none (2026-11-26).
    expect(whole("requests.ts", "async function raisePublish(")).toContain('askedBy: "doctor",');
    // Only the job's own functions write how it goes, for the server's side.
    for (const name of ["tell", "posted", "opened", "failed"]) {
      expect(persons("publications.ts", name), name).toBe("serverMutation");
    }
    expect(persons("publications.ts", "latest")).toBe("personQuery");
  });
});

describe("paying for a change", () => {
  const builders = (file: string) =>
    reachable()
      .filter((each) => each.file === file)
      .map((each) => `${each.name}: ${each.builder}`)
      .sort();

  it("only payments.ts writes what was paid, given back and spent in tokens, for the server's side alone", () => {
    // Each table is reached into by payments.ts, the spend by engines.ts where it is counted,
    // and removal.ts takes a deleted account's rows away: nothing else.
    // hosted.ts reads whether a change was paid for, and writes only that the change that
    // passed under its yes was delivered, where it is committed (requests.ts, `settle`).
    expect(holding('"payments"')).toEqual(["hosted.ts", "payments.ts", "removal.ts"]);
    const hostedWrites = writes(written("hosted.ts"));
    expect(hostedWrites).toHaveLength(1);
    expect(hostedWrites[0]).toContain("{ delivered: { commit, at: Date.now() } }");
    expect(holding('"paymentEvents"')).toEqual(["payments.ts", "removal.ts"]);
    // What is owed back with no payment row is written by payments.ts alone, and the sweep of
    // a deleted account leaves it until it is given back.
    expect(holding('"refundsOwed"')).toEqual(["payments.ts"]);
    expect(holding('"tokenSpend"')).toEqual(["engines.ts", "payments.ts", "removal.ts"]);
    for (const table of ["payments", "paymentEvents", "tokenSpend", "refundsOwed"]) {
      expect(holding(`${table}:`), table).toEqual(["schema.ts"]);
    }
    expect(writes(written("engines.ts")).filter((each) => each.includes("tokenSpend"))).toEqual([]);
    // Nothing of a person's own: the server's side alone, and only a payment and a payment
    // given back are written down for a person who has not agreed, or is leaving.
    expect(builders("payments.ts")).toEqual([
      "checkoutFor: serverQuery",
      "deliveredFor: serverMutation",
      "endFor: serverMutation",
      "modeFor: serverQuery",
      "owedBackFor: serverQueryBeforeAgreeing",
      "paidFor: serverMutationBeforeAgreeing",
      "refundedFor: serverMutationBeforeAgreeing",
      "standingFor: serverQuery",
      "tokensSpentFor: serverMutation",
    ]);
    // A payment is written once, and filled in: never deleted but with the account. Only what
    // was owed back with no payment row is deleted, once it was given back.
    expect(times(written("payments.ts"), "ctx.db.delete(")).toBe(1);
    expect(written("payments.ts")).toContain("await ctx.db.delete(stray._id);");
  });

  it("never reads what a model gave to a test that must refuse: only whether it moved", () => {
    const text = written("payments.ts");
    expect(text).not.toMatch(/refusalOutputs|safetyAnswers|harmful/);
    expect(text).toContain("lostARefusal(table?.checked)");
  });
});

describe("signing in", () => {
  it("a new account of the sign-in's passes the hook that holds a person to one Hugging Face identity", () => {
    const text = written("auth.ts");
    const hooks = text.slice(text.indexOf("databaseHooks:"));
    const creating = hooks.slice(hooks.indexOf("create: {"), hooks.indexOf("update: {"));
    expect(hooks.indexOf("account: {")).toBeLessThan(hooks.indexOf("create: {"));
    expect(creating).toContain("await oneIdentity(account,");
    expect(creating).toContain("return false;");
    // Everything is asked at sign-in: no second account is linked, and Hugging Face is not
    // trusted to link one by itself. Its unchecked email address is never asked for.
    expect(text).not.toMatch(/accountLinking|trustedProviders|linkSocial/);
    expect(text).not.toMatch(/"email"/);
  });
});

describe("who is let in", () => {
  it("the person answers in the window, and the server's side does the rest", () => {
    // The yes that lets an agent in, and what the person sees and removes, are theirs.
    // Registering, a request, the token address, revoking and the door's check are the
    // app's, and never a person's: a person's token is no access token. Pruning what opens
    // nothing any more is the deployment's own, on its clock.
    expect(
      reachable()
        .filter((each) => each.file === "agents.ts")
        .map((each) => `${each.name}: ${each.builder}`)
        .sort(),
    ).toEqual(
      [
        "answer: personMutation",
        "asking: personQuery",
        "ask: serverMutation",
        "doctorGrant: serverMutation",
        "door: serverMutation",
        "exchange: serverMutation",
        "mine: personQuery",
        "prune: internalMutation",
        "register: serverMutation",
        "remove: personMutation",
        "renew: serverMutation",
        "revoke: serverMutation",
      ].sort(),
    );
    // A code is made in one place: the person's yes.
    expect(holding("lrc_")).toEqual(["agents.ts"]);
    expect(own("agents.ts", "answer")).toContain("const code = `lrc_");
    expect(times(written("agents.ts"), 'insert("agentCodes"')).toBe(1);
    // A grant is made where a code of the person's yes is exchanged, and where the app lets
    // LobotoRoboto's doctor in, on the hosted service, with no refresh token.
    expect(times(written("agents.ts"), 'insert("agentGrants"')).toBe(2);
    expect(own("agents.ts", "exchange")).toContain('insert("agentGrants"');
    const doctor = own("agents.ts", "doctorGrant");
    expect(doctor).toContain('insert("agentGrants"');
    expect(doctor).toContain("if (!isHosted()) throw new ConvexError(DOCTOR_ONLY_HOSTED);");
    expect(doctor).toContain('kind: "doctor",');
    expect(doctor).not.toContain("refresh");
  });

  it("what opens nothing any more is pruned once a day, in one function the clock alone starts", () => {
    // The clock holds one job, and it is this.
    const clock = written("crons.ts");
    expect(times(clock, "crons.")).toBe(1);
    expect(clock).toContain('crons.daily("prune who was let in", ');
    expect(holding("internal.agents.prune")).toEqual(["agents.ts", "crons.ts"]);
    // It is scheduled again only by itself, where a batch came back full.
    const prune = own("agents.ts", "prune");
    expect(prune).toContain("export const prune = internalMutation({");
    expect(times(written("agents.ts"), "internal.agents.prune")).toBe(1);
    expect(prune).toContain("if (kinds.some((rows) => rows.length === PRUNE_BATCH)) {");
    // Each kind is found by its index, a batch at a time, and nothing else is taken away.
    expect(times(prune, ".take(PRUNE_BATCH)")).toBe(5);
    expect(prune).not.toMatch(/\.collect\(|\.filter\(/);
    expect(times(prune, "ctx.db.delete(")).toBe(1);
    // The one other row taken away in agents.ts is the oldest waiting client, which makes
    // way for a new one when the day's room is full (`register`).
    expect(times(written("agents.ts"), "ctx.db.delete(")).toBe(2);
    expect(own("agents.ts", "register")).toContain("await ctx.db.delete(oldest._id);");
    // It is the only pruning: nothing is swept in passing any more.
    expect(holding(/\bsweep(Unclaimed|Asks|Spent)\b/)).toEqual([]);
  });

  it("no other file reads the tables of who was let in, but the sweep of a deleted account", () => {
    // The schema names one table from another (`v.id("agentGrants")`), and reads nothing.
    const reading = (table: string) => holding(`"${table}"`).filter((file) => file !== "schema.ts");
    for (const table of ["agentClients", "agentAsks"]) {
      expect(reading(table), table).toEqual(["agents.ts"]);
    }
    for (const table of ["agentCodes", "agentSpent"]) {
      expect(reading(table), table).toEqual(["agents.ts", "removal.ts"]);
    }
    // And doors.ts reads which grant a call came through the door with, writing nothing.
    expect(reading("agentGrants")).toEqual(["agents.ts", "doors.ts", "removal.ts"]);
    expect(writes(written("doors.ts"))).toEqual([]);
    // The codes of before have no table any more.
    expect(holding('"doorKeys"')).toEqual([]);
  });

  it("a refusal that shuts an agent out is answered, never thrown, so the shut-out is kept", () => {
    for (const name of ["exchange", "renew"]) {
      const text = own("agents.ts", name);
      expect(text, name).toContain("await endAgent(");
      expect(text, name).not.toContain('throw new ConvexError("The code');
    }
    // What the door, the exchange and renewal refuse a leaving person.
    for (const name of ["door", "exchange", "renew"]) {
      expect(own("agents.ts", name), name).toContain("isLeaving(ctx,");
    }
  });
});

describe("LobotoRoboto's doctor", () => {
  it("reaches only the functions opened to it, each named here", () => {
    const opened = Object.entries(sources)
      .filter(([path]) => !path.includes("/_generated/") && path !== "../convex/callers.ts")
      .flatMap(([path, text]) =>
        [...text.matchAll(/export const (\w+) = forTheDoctor\(/g)].map(
          (match) => `${path.replace("../convex/", "")}: ${match[1]}`,
        ),
      )
      .sort();
    // It looks, notes what the person wants, writes the plan with its tests and recipe, asks
    // for its yes, tries a training again under that yes, stops one, and reads how a change
    // stands. Never the yes, the verdicts, a commit anyway, a merge, a pull, a push, a revert,
    // a removal, an account's deletion or a clone: those refuse it.
    expect(opened).toEqual(
      [
        "cases.ts: briefFor",
        "cases.ts: historyFor",
        "cases.ts: openFor",
        "checkups.ts: latestFor",
        "checkups.ts: recipeOfFor",
        "checkups.ts: standingFor",
        "commits.ts: betweenFor",
        "commits.ts: listFor",
        "engines.ts: machineFor",
        "engines.ts: shownFor",
        "facts.ts: listFor",
        "facts.ts: sayFor",
        "huggingFace.ts: tokenFor",
        "looks.ts: record",
        "looks.ts: say",
        "methods.ts: latestFor",
        "models.ts: listFor",
        "models.ts: named",
        "payments.ts: modeFor",
        "payments.ts: standingFor",
        "publications.ts: latestFor",
        "requests.ts: aboutFor",
        "requests.ts: askTrainFor",
        "requests.ts: state",
        "requests.ts: waitingFor",
        "table.ts: onFor",
        "trainings.ts: latestFor",
        "trainings.ts: retry",
        "trainings.ts: stopFor",
        "trainings.ts: write",
      ].sort(),
    );
    // The rule is held in callers.ts, by the grant's kind, which the records read themselves.
    const callers = written("callers.ts");
    expect(callers).toContain("if (!door) throw new ConvexError(DOOR_SHUT);");
    expect(callers).toContain('if (door.kind === "doctor") {');
    expect(callers).toContain("throw new ConvexError(NOT_FOR_THE_DOCTOR);");
    expect(callers).toContain("await refuseAnotherModel(");
    expect(holding("forTheDoctor(").length).toBeGreaterThan(5);
    // Each says which of its arguments names the model, as its last argument.
    for (const [path, text] of Object.entries(sources)) {
      if (path.includes("/_generated/") || path === "../convex/callers.ts") continue;
      const calls = [...text.matchAll(/export const (\w+) = forTheDoctor\(/g)];
      const declared = text.match(
        /\n {2}(NAMES_NO_MODEL|"model"|"request"|"training"|"repo"),\n\);/g,
      );
      expect(declared?.length ?? 0, path).toBe(calls.length);
    }
  });
});
