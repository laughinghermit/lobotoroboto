// The door: where a person's own agent reaches the doctor's tools and skills, over MCP.
// LobotoRoboto is this one MCP server: adding it is the whole setup.
//
// It opens for an access token that LobotoRoboto's own sign-in gave an agent the person let
// in, in the window, and for nothing else (app/oauth, packages/convex/convex/agents.ts).
// An agent that comes without one is told where to sign in (RFC 9728). Whoever holds one
// acts as that person's agent: it can start work, read what happened, and pass on the
// person's own yes or no to what it asked (the tool `answer`). No tool gives a yes of its
// own.
//
// It speaks the protocol's revision 2026-07-28, and the revisions before it to an app that
// still speaks those (the SDK's own handler, stateless for both). On 2026-07-28 it also
// serves, where the person's app takes them:
// - its skills (the Skills extension), the very files of the repository's `skills/` folder;
// - long work as a task (the Tasks extension), read each time from the records;
// - the question that waits for the person's yes as a form their own app shows them
//   (elicitation), which their agent cannot fill. Where their app shows no form, the agent
//   passes on the person's own words, and LobotoRoboto cannot tell those from the agent's:
//   the owner chose it so, knowing it (docs/spec.md, "Consent"). What is the person's
//   alone (deleting the account; committing a change whose tests that must refuse moved, or
//   that refuses less) is answered only in that form: no typed yes counts for it.

import { api } from "@lobotoroboto/convex/api";
import {
  type Caller,
  contentOf,
  formOf,
  forTheirApp,
  INSTRUCTIONS,
  LONG_WORK,
  type LongWork,
  noForm,
  POLL_MS,
  pickedIn,
  refusedToTheDoctor,
  TASKS_EXTENSION,
  type Tool,
  takeAnswer,
  taskIdOf,
  taskNow,
  taskOfId,
  tools,
  VERSION,
  type Watched,
  whileItStarts,
} from "@lobotoroboto/tools";
import {
  type CallToolResult,
  type Implementation,
  inputRequired,
  inputResponse,
  ProtocolError,
  ProtocolErrorCode,
} from "@modelcontextprotocol/server";
import { memorySkillFiles, SkillsExtension } from "@modelcontextprotocol/server/ext/skills";
import { ConvexError } from "convex/values";
import { createMcpHandler, experimental_setToolOutcome, withMcpAuth } from "mcp-handler";
import { z } from "zod";
import { convexAsServer } from "@/lib/server/as-server";
import { countersignAfterAnswering } from "@/lib/server/countersign";
import { theDoctor } from "@/lib/server/doctor";
import { EngineFailed, EngineRefused, EngineStarting, EngineStopped } from "@/lib/server/engine";
import {
  type FormState,
  formStateCodec,
  NO_FORM_KEY,
  verifyFormState,
} from "@/lib/server/form-state";
import {
  ACCESS,
  elsewhere,
  fingerprint,
  originsOf,
  RESOURCE_METADATA_PATH,
  SCOPE,
} from "@/lib/server/oauth";
import { SKILL_FILES } from "@/lib/server/skills.generated";

/** What went wrong, as a sentence the doctor can pass on. Never the inside of a fault. */
function plainly(
  error: unknown,
  tool: string,
  ctx: Parameters<typeof experimental_setToolOutcome>[0],
): string {
  // Why it failed, on the call's trace where the app records one: what was asked could not be
  // done, the engine or its GPU failed, or the door itself broke.
  const said = (why: "request_error" | "api_error", sentence: string): string => {
    experimental_setToolOutcome(ctx, { outcome: why });
    return sentence;
  };
  if (error instanceof EngineRefused) return said("request_error", error.reason);
  if (error instanceof EngineStopped || error instanceof EngineFailed)
    return said("api_error", error.message);
  if (error instanceof ConvexError && typeof error.data === "string")
    return said("request_error", error.data);
  experimental_setToolOutcome(ctx, { outcome: "execution_failure" });
  console.error("A tool failed", error);
  // What failed, why, and what to do (2026-11-30): an agent is never left with a dead end.
  return `\`${tool}\` failed on LobotoRoboto's side, not because of what you sent. Nothing was changed. Call it again once, as it was; if it fails again, tell the person LobotoRoboto could not do it now, and \`job\` says how the model stands.`;
}

/** What the SDK hands a handler, as far as the door reads it. */
type Context = {
  http?: { authInfo?: { extra?: Record<string, unknown> } };
  mcpReq?: { envelope?: Record<string, unknown>; inputResponses?: Record<string, unknown> };
};

function callerOf(ctx: Context): Caller {
  const extra = ctx.http?.authInfo?.extra;
  const person = extra?.person;
  const agent = extra?.agent;
  const grant = extra?.grant;
  if (typeof person !== "string" || typeof agent !== "string" || typeof grant !== "string") {
    throw new Error("The door let a call through without saying whose it is.");
  }
  const doctor = extra?.kind === "doctor";
  return {
    person,
    agent,
    grant,
    kind: doctor ? "doctor" : "agent",
    ...(doctor ? { model: typeof extra?.model === "string" ? extra.model : null } : {}),
  };
}

/**
 * The doctor's tools for one caller: every call of theirs to the records names the grant it
 * came through the door with, so that the records hold their rules by its kind.
 */
function doctorFor(caller: Caller) {
  return theDoctor(caller.person, { agentGrant: caller.grant });
}

/**
 * Where the person has not agreed to the rules of use as they stand, the sentence that says
 * where to agree: every tool answers with it, and does nothing. Agreeing is the person's
 * own, in the window: no tool does it. The records refuse the same on their side.
 */
function notAgreed(ctx: Context): string | null {
  const said = ctx.http?.authInfo?.extra?.notAgreed;
  return typeof said === "string" ? said : null;
}

/**
 * What the person's agent may still do for them before they agreed to the rules as they
 * stand: delete their account, which a person can always do (2026-11-30). Asking it, and
 * passing on their answer to it; the records hold every other answer back themselves
 * (agreed.ts, `refuseUnlessDeleting`).
 */
function mayBeforeAgreeing(tool: string, input: Record<string, unknown>): boolean {
  if (tool === "answer") return true;
  return tool === "remove" && input.account === true && input.model === undefined;
}

/**
 * What the person's app said, with this very request, that it takes: tasks, and forms. Only
 * the revision 2026-07-28 carries it; an app on an earlier one gets neither.
 */
function appTakes(ctx: Context): { tasks: boolean; forms: boolean } {
  const said = ctx.mcpReq?.envelope?.["io.modelcontextprotocol/clientCapabilities"];
  const can = typeof said === "object" && said !== null ? (said as Record<string, unknown>) : {};
  const extensions = can.extensions as Record<string, unknown> | undefined;
  const elicitation = can.elicitation as Record<string, unknown> | undefined;
  return {
    tasks: typeof extensions === "object" && extensions !== null && TASKS_EXTENSION in extensions,
    // A bare `elicitation: {}` is form mode, as the protocol reads it. Where the door has no
    // key to sign a form's state with, it asks in none: the app is taken as one that shows
    // no form, so typed answers are taken and what is the person's alone waits.
    forms:
      formStateCodec() !== null &&
      typeof elicitation === "object" &&
      elicitation !== null &&
      (Object.keys(elicitation).length === 0 || "form" in elicitation),
  };
}

const text = (value: unknown) => ({
  content: [{ type: "text" as const, text: JSON.stringify(value) }],
});

/**
 * A task, as a call that starts long work answers with it at once. The SDK has no type for
 * a task's answer on this revision (the Tasks extension is not its own): it passes the
 * object on as it is.
 */
function aTask(watched: Watched, line: string): CallToolResult {
  const at = Date.now();
  const when = new Date(at).toISOString();
  const task = {
    resultType: "task" as const,
    taskId: taskIdOf(watched, at),
    status: "working" as const,
    statusMessage: line,
    createdAt: when,
    lastUpdatedAt: when,
    // A task is kept as long as the records are: it reads them.
    ttlMs: null,
    pollIntervalMs: POLL_MS,
  };
  return task as unknown as CallToolResult;
}

// The key of the one form in an answer that asks for one.
const FORM = "yes";

/**
 * The tool `answer`, for an app that shows forms: the person is asked in a form, and what
 * they pick is the answer, and what the agent sent as `approve` and `words` is not used. Where
 * the form comes back closed or cancelled, or could not be shown, those typed words are
 * taken instead, as on an app with no forms, but for what is the person's alone to answer in
 * the form (2026-11-30: deleting the account, and committing a change whose tests that must
 * refuse moved, or that refuses less): there no typed yes is taken, and nothing is done; a
 * typed no still is. Where the yes starts work of some minutes and the app takes tasks, the
 * answer is a task.
 *
 * The form travels back from the app with its answer (`requestState`): the request it asked
 * and the digest of the text it showed, signed by the door, bound to this agent, for fifteen
 * minutes (form-state.ts). The SDK refuses one that does not verify before this runs; one for
 * another request is refused here. The records hold the digest against the request as it
 * reads now. A form is only as trustworthy as the person's own app that shows it.
 */
async function answerInForm(
  input: { request: string; approve?: boolean; words?: string },
  caller: Caller,
  ctx: Context & { mcpReq: { requestState: () => FormState | undefined } },
  takes: { tasks: boolean },
) {
  const doctor = doctorFor(caller);
  const waiting = await doctor.records.waiting(caller.person);
  const asked = waiting.find((each) => each.id === input.request.trim());
  if (!asked) {
    return text({
      answered: "not",
      why: "No request of the person's waits under that name. `models` lists what waits, each with its `request`.",
    });
  }
  const codec = formStateCodec();
  if (!codec) return text({ answered: "not", why: NO_FORM_KEY });
  const response = inputResponse(ctx.mcpReq.inputResponses, FORM);
  const state = ctx.mcpReq.requestState();
  if (state !== undefined && state.request !== asked.id) {
    return text({
      answered: "not",
      why: "The form that came back was asked for another request. Nothing was taken, and the request still waits.",
      next: "Call `answer` with this `request` alone again, and the person's app asks them.",
    });
  }
  if (response.kind === "missing" || state === undefined) {
    return inputRequired({
      inputRequests: { [FORM]: inputRequired.elicit(await formOf(asked)) },
      requestState: await codec.mint(
        { request: asked.id, digest: asked.digest },
        ctx as unknown as Parameters<typeof codec.mint>[1],
      ),
    });
  }
  const shown = state.digest;
  const picked = response.kind === "elicit" ? pickedIn(response) : null;
  if (!picked) {
    // The form came back closed or cancelled, or the app could not show it. What is the
    // person's alone to answer in it takes no typed yes: nothing is done, and a typed no is
    // still the person's no.
    if (asked.answeredIn === "form") {
      if (input.approve === false && input.words !== undefined) {
        return text({ ...(await takeAnswer(doctor, caller, asked.id, false, input.words)) });
      }
      return text({ answered: "not", why: noForm(asked), next: NO_FORM_NEXT });
    }
    // Elsewhere the person's typed words, where the agent passed them on, are taken as they
    // always were.
    if (input.approve !== undefined && input.words !== undefined) {
      const said = await takeAnswer(doctor, caller, asked.id, input.approve, input.words);
      return await afterYes(said, asked, takes, NO_FORM);
    }
    return text({
      answered: "not",
      why: "No form could be shown, or the person closed it. Nothing was taken, and the request still waits.",
      next: "Tell the person what is asked. When they write their answer to you, call `answer` with this `request`, `approve` and their `words`, word for word.",
    });
  }
  const said = await takeAnswer(doctor, caller, asked.id, picked.yes, picked.words, { shown });
  return await afterYes(said, asked, takes, "Given in the person's own app's form.");
}

/** What the agent is told after the form, once it was not answered there. */
const NO_FORM = "No form could be shown; the person's typed words are taken instead.";

/** What the agent does where only the person's form answers, and none was answered. */
const NO_FORM_NEXT =
  "Tell the person that only they answer this, in the form their app shows. When they want to, call `answer` with this `request` alone again, and their app asks them.";

/** An answer taken: a task where a yes starts long work and the app takes tasks. */
async function afterYes(
  said: Awaited<ReturnType<typeof takeAnswer>>,
  asked: { id: string; action: string; model: string | null },
  takes: { tasks: boolean },
  given: string,
) {
  if (said.answered === "yes" && takes.tasks) {
    const work = longWorkOf(asked);
    if (work) return aTask(work, `${given} The yes is taken. The work begins.`);
  }
  return text({ ...said, given });
}

/** The work a yes to this request starts, as a task watches it, where it takes minutes. */
function longWorkOf(asked: { id: string; action: string; model: string | null }): Watched | null {
  if (asked.model === null || !(LONG_WORK as readonly string[]).includes(asked.action)) return null;
  return { kind: "work", model: asked.model, request: asked.id, action: asked.action as LongWork };
}

/** The tools that read from or write to Hugging Face as they run (`openWorldHint`). */
const OPEN_WORLD = ["search", "examine", "push"] as const;

// Every skill of the repository's `skills/` folder, as the build packed it: the same bytes.
const skills = SkillsExtension.load(memorySkillFiles(SKILL_FILES), { strict: true });

// Who the server is, to the agents' apps. Typed as the SDK's own `Implementation`, which
// has a title and icons; mcp-handler's narrower type names only the name and version, and
// hands the whole on.
const SERVER_INFO: Implementation = {
  name: "lobotoroboto",
  // The name as a person reads it, in the agents' apps that show one.
  title: "LobotoRoboto",
  version: VERSION,
  // The mark, served by the site (app/icon.svg), for the agents' apps that show a
  // server's icon: the same drawing as the window's.
  ...(process.env.NEXT_PUBLIC_SITE_URL
    ? {
        icons: [
          {
            src: new URL("/icon.svg", process.env.NEXT_PUBLIC_SITE_URL).toString(),
            mimeType: "image/svg+xml",
            sizes: ["any"],
          },
        ],
      }
    : {}),
};

const handler = createMcpHandler(
  async (server) => {
    (await skills).attach(server);
    for (const each of tools as readonly Tool[]) {
      server.registerTool(
        each.name,
        {
          title: each.title,
          description: each.description,
          inputSchema: each.input,
          // Hints for the agent. They are not what protects a model: Convex's rules are.
          annotations: {
            readOnlyHint: each.onlyLooks,
            // A call that only looks may be sent again when the connection drops.
            idempotentHint: each.onlyLooks,
            // The one tool that carries a yes is the one an agent's app should ask about.
            destructiveHint: each.name === "answer",
            // The tools that reach the Hub themselves as they run, and bring its text back or
            // write to it; the rest answer from the records.
            openWorldHint: (OPEN_WORLD as readonly string[]).includes(each.name),
          },
          // The one tool an agent has whole from the start: `models`. The rest it finds by
          // searching their descriptions.
          ...(each.alwaysLoad ? { _meta: { "anthropic/alwaysLoad": true } } : {}),
        },
        async (given, sdk) => {
          const input = given as Record<string, unknown>;
          const ctx = sdk as unknown as Context & {
            mcpReq: { requestState: () => FormState | undefined };
          };
          const refused = notAgreed(ctx);
          if (refused !== null && !mayBeforeAgreeing(each.name, input))
            return { isError: true, content: [{ type: "text", text: refused }] };
          try {
            const caller = callerOf(ctx);
            // LobotoRoboto's doctor shows no forms, and is told at once what is not its to do:
            // the records refuse it all the same, by its grant's kind.
            const takes =
              caller.kind === "doctor" ? { ...appTakes(ctx), forms: false } : appTakes(ctx);
            if (caller.kind === "doctor") {
              const why = refusedToTheDoctor(each.name, input);
              if (why !== null) return { isError: true, content: [{ type: "text", text: why }] };
            }
            if (each.name === "answer" && takes.forms) {
              return await answerInForm(
                input as { request: string; approve?: boolean; words?: string },
                caller,
                ctx,
                takes,
              );
            }
            const doctor = doctorFor(caller);
            // What a typed yes is to, read before it is taken: whether it starts long work.
            const asked =
              each.name === "answer" && takes.tasks
                ? (await doctor.records.waiting(caller.person)).find(
                    (one) => one.id === String(input.request).trim(),
                  )
                : undefined;
            const result = await each.run(doctor, caller, input);
            if (takes.tasks) {
              const work =
                asked && (result as { answered?: string }).answered === "yes"
                  ? longWorkOf(asked)
                  : each.name === "evaluate" && (result as { started?: boolean }).started === true
                    ? ({ kind: "check-up", model: String(input.model) } as const)
                    : null;
              if (work) return aTask(work, "The work begins.");
            }
            // Its text, then each picture or clip it hands to be seen, as MCP's own content.
            return contentOf(takes.forms ? forTheirApp(result) : result);
          } catch (error) {
            // A GPU that is coming up for the person's model is no fault. The agent is
            // told what is starting and what it costs, and asks again in a while; an app
            // that takes tasks is handed one that ends when the GPU is up.
            if (error instanceof EngineStarting) {
              // (A model not cloned yet has no record to watch: it is asked again, as before.)
              if (
                appTakes(ctx).tasks &&
                typeof input.model === "string" &&
                (await doctorFor(callerOf(ctx)).records.model(callerOf(ctx).person, input.model))
              ) {
                return aTask({ kind: "gpu", model: input.model, tool: each.name }, error.short);
              }
              return text(whileItStarts(error.line));
            }
            return {
              isError: true,
              content: [{ type: "text", text: plainly(error, each.name, sdk) }],
            };
          }
        },
      );
    }

    // A task, read from the records each time it is asked about. Cancelling one only says
    // that it was heard: work on a model is stopped with `gpu`, and nothing else.
    const raw = server.server;
    raw.registerCapabilities({ extensions: { [TASKS_EXTENSION]: {} } });
    raw.setRequestHandler(
      "tasks/get",
      { params: z.object({ taskId: z.string() }) },
      async (params, sdk) => {
        const ctx = sdk as unknown as Context;
        const refused = notAgreed(ctx);
        if (refused !== null) throw new ProtocolError(ProtocolErrorCode.InvalidRequest, refused);
        const named = taskOfId(params.taskId);
        if (!named) {
          throw new ProtocolError(ProtocolErrorCode.InvalidParams, "No task of that name.");
        }
        const caller = callerOf(ctx);
        const now = await taskNow(doctorFor(caller), caller, named.watched, named.at);
        return {
          taskId: params.taskId,
          status: now.status,
          statusMessage: now.line,
          createdAt: new Date(named.at).toISOString(),
          lastUpdatedAt: new Date().toISOString(),
          ttlMs: null,
          pollIntervalMs: POLL_MS,
          ...(now.status === "completed" ? { result: contentOf(now.result) } : {}),
          // Where the work did not finish: why, and what to do, as an error of its own.
          ...(now.status === "failed" ? { error: { code: -32603, message: now.error } } : {}),
        };
      },
    );
    for (const method of ["tasks/update", "tasks/cancel"]) {
      raw.setRequestHandler(
        method,
        { params: z.object({ taskId: z.string() }).loose() },
        async (params) => {
          if (!taskOfId(params.taskId)) {
            throw new ProtocolError(ProtocolErrorCode.InvalidParams, "No task of that name.");
          }
          return {};
        },
      );
    }
  },
  {
    serverInfo: SERVER_INFO,
    instructions: INSTRUCTIONS,
    // A form's state that comes back is checked before any tool runs: signed by this door,
    // for this agent, in the last fifteen minutes (form-state.ts).
    requestState: { verify: verifyFormState },
  },
);

/**
 * Whose agent holds this access token, by its fingerprint: the records' check (agents.ts).
 * Nobody's, if it was never given, ran out, was removed, or was given for another door.
 * The token itself goes no further than this function.
 */
async function whose(request: Request, bearer?: string) {
  if (bearer === undefined || !ACCESS.test(bearer)) return undefined;
  const own = originsOf(request);
  if (!own) return undefined;
  const { door } = own;
  const convex = await convexAsServer();
  const holder = await convex.mutation(api.agents.door, {
    access: fingerprint(bearer),
    resource: door,
  });
  if (!holder) return undefined;
  return {
    token: "held by the door",
    clientId: holder.agent,
    scopes: [SCOPE],
    expiresAt: holder.expiresAt,
    resource: new URL(door),
    extra: {
      person: holder.person,
      agent: holder.name,
      // The grant, its kind, and the model of the doctor's change: every call to the records
      // names the grant, and the records read its kind from it themselves.
      grant: holder.agent,
      kind: holder.kind,
      ...(holder.model === null ? {} : { model: holder.model }),
      ...(holder.agreed ? {} : { notAgreed: holder.notAgreed }),
    },
  };
}

/**
 * The door, at the site's own address only. A request that came to another host (a
 * deployment's own address, 127.0.0.1 on a laptop) gets nothing: no challenge, no metadata.
 */
async function door(request: Request): Promise<Response> {
  const own = originsOf(request);
  if (!own) return elsewhere();
  const answer = await withMcpAuth(handler, whose, {
    required: true,
    requiredScopes: [SCOPE],
    resourceMetadataPath: RESOURCE_METADATA_PATH,
    resourceUrl: own.issuer,
  })(request);
  // The hosted service countersigns the commits that wait, once the agent is answered: a commit
  // never waits on it (docs/spec.md, "Countersigned report").
  await countersignAfterAnswering();
  return answer;
}

export { door as DELETE, door as GET, door as POST };
