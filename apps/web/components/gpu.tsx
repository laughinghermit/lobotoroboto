"use client";

// Where the model runs, and what it costs. In the cloud a model is worked on by a GPU in
// the person's own Hugging Face account, which bills them by the minute. It shows only where
// there is one: on a laptop the engine runs on the computer.
//
// The records' own price text is used as it stands: "$0.40 an hour". Nothing here is
// pressed: a GPU above $1 an hour starts only under the person's yes with a cap, given in
// their agent (the owner's word, 2026-11-30), and the agent stops a GPU.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { dollarsOf } from "@lobotoroboto/convex/shown";
import { Circle } from "lucide-react";
import { useQuery } from "@/lib/live";

/**
 * What stands beside a model's history while a GPU of the person's is on its way or running
 * for it, with a grey dot that breathes: where it runs, what it costs, and where it runs under a yes with a
 * cap, the cap and what was spent under it. It is only said: the agent stops a GPU, with its
 * tool. The line goes when the records say the GPU ended.
 */
export function WhereItRuns({ model }: { model: Id<"models"> }) {
  const engines = useQuery(api.engines.mine);
  const engine = engines?.find((each) => each.model === model);
  if (!engine) return null;
  return (
    <aside className="grid gap-1" aria-label="GPU">
      <p className="text-[0.8125rem] font-medium text-muted-foreground">GPU</p>
      <p className="flex items-baseline gap-2 text-sm text-muted-foreground">
        <Circle
          aria-hidden="true"
          className="size-2 flex-none fill-current motion-safe:animate-pulse"
        />
        <span>
          {engine.state === "running" ? "Running on" : "Starting"} a GPU in your Hugging Face
          account: {engine.machine}, {engine.price}.
          {engine.cap === null ? null : (
            <>
              {" "}
              Cap {dollarsOf(engine.cap)}, {dollarsOf(engine.spent ?? 0)} spent.
            </>
          )}
        </span>
      </p>
    </aside>
  );
}
