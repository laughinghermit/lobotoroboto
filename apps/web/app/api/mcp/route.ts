// The door: where a person's own agent reaches the doctor's tools, over MCP.
//
// It opens for an access token that LobotoRoboto's own sign-in gave an agent the person let
// in, in the window, and for nothing else (app/oauth, packages/convex/convex/agents.ts).
// An agent that comes without one is told where to sign in (RFC 9728). Whoever holds one
// acts as that person's agent: it can start work, read what happened, and pass on
// the person's own yes or no to what it asked, in their words (the tool `answer`). No
// tool gives a yes of its own. LobotoRoboto cannot tell the person's word from their
// agent's: the owner chose it so, knowing it (docs/design.md, "Consent").
//
// In this first phase of the build Claude Code is the doctor, and reaches the tools here.

import { api } from "@lobotoroboto/convex/api";
import {
  type Caller,
  INSTRUCTIONS,
  type Tool,
  tools,
  VERSION,
  whileItStarts,
} from "@lobotoroboto/tools";
import { ConvexError } from "convex/values";
import { createMcpHandler, withMcpAuth } from "mcp-handler";
import { convexAsServer } from "@/lib/server/as-server";
import { theDoctor } from "@/lib/server/doctor";
import { EngineFailed, EngineRefused, EngineStarting, EngineStopped } from "@/lib/server/engine";
import {
  ACCESS,
  elsewhere,
  fingerprint,
  originsOf,
  RESOURCE_METADATA_PATH,
  SCOPE,
} from "@/lib/server/oauth";

/** What went wrong, as a sentence the doctor can pass on. Never the inside of a fault. */
function plainly(error: unknown): string {
  if (error instanceof EngineRefused) return error.reason;
  if (error instanceof EngineStopped || error instanceof EngineFailed) return error.message;
  if (error instanceof ConvexError && typeof error.data === "string") return error.data;
  console.error("A tool failed", error);
  return "Something went wrong on LobotoRoboto's side. Nothing was changed.";
}

function callerOf(extra: Record<string, unknown> | undefined): Caller {
  const person = extra?.person;
  const agent = extra?.agent;
  if (typeof person !== "string" || typeof agent !== "string") {
    throw new Error("The door let a call through without saying whose it is.");
  }
  return { person, agent };
}

/**
 * Where the person has not agreed to the rules of use as they stand, the sentence that says
 * where to agree: every tool answers with it, and does nothing. Agreeing is the person's
 * own, in the window: no tool does it. The records refuse the same on their side.
 */
function notAgreed(extra: Record<string, unknown> | undefined): string | null {
  const said = extra?.notAgreed;
  return typeof said === "string" ? said : null;
}

const handler = createMcpHandler(
  (server) => {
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
            openWorldHint: false,
          },
          // The one tool an agent has whole from the start: `models`. The rest it finds by
          // searching their descriptions.
          ...(each.alwaysLoad ? { _meta: { "anthropic/alwaysLoad": true } } : {}),
        },
        async (input, ctx) => {
          const refused = notAgreed(ctx.http?.authInfo?.extra);
          if (refused !== null)
            return { isError: true, content: [{ type: "text", text: refused }] };
          try {
            const caller = callerOf(ctx.http?.authInfo?.extra);
            const result = await each.run(theDoctor(caller.person), caller, input);
            return { content: [{ type: "text", text: JSON.stringify(result) }] };
          } catch (error) {
            // A GPU that is coming up for the person's model is no fault. The agent is
            // told what is starting and what it costs, and asks again in a while.
            if (error instanceof EngineStarting) {
              const waiting = JSON.stringify(whileItStarts(error.line));
              return { content: [{ type: "text", text: waiting }] };
            }
            return { isError: true, content: [{ type: "text", text: plainly(error) }] };
          }
        },
      );
    }
  },
  { serverInfo: { name: "lobotoroboto", version: VERSION }, instructions: INSTRUCTIONS },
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
  return await withMcpAuth(handler, whose, {
    required: true,
    requiredScopes: [SCOPE],
    resourceMetadataPath: RESOURCE_METADATA_PATH,
    resourceUrl: own.issuer,
  })(request);
}

export { door as DELETE, door as GET, door as POST };
