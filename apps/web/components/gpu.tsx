"use client";

// Where the model runs, and what it costs. In the cloud a model is worked on by a GPU in
// the person's own Hugging Face account, which bills them by the minute. Both parts here
// show only where there is one: on a laptop the engine runs on the computer.
//
// The records' own price text is used as it stands: "$0.40 an hour".

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { Button } from "@ui-sdk/react/button";
import { useMutation } from "convex/react";
import { useState } from "react";
import { Heading, Moment } from "@/components/history";
import * as L from "@/components/looks";
import { Trouble, useNotBefore } from "@/components/sheets";
import { useQuery } from "@/lib/live";
import { sentence } from "@/lib/yes";

const NOT_ALLOWED = "The press could not be taken.";

/**
 * What stands at the end of the status line while a GPU of the person's is on its way or
 * running for this model: where it runs, and what it costs. It is only said: the agent
 * stops a GPU, with its tool. The line goes when the records say the GPU ended.
 */
export function WhereItRuns({ model }: { model: Id<"models"> }) {
  const engines = useQuery(api.engines.mine);
  const engine = engines?.find((each) => each.model === model);
  if (!engine) return null;
  return (
    <span className="gpu">
      {engine.state === "running" ? "Running on" : "Starting"} a GPU in your Hugging Face account:{" "}
      {engine.machine}, {engine.price}.
    </span>
  );
}

/**
 * The press for a GPU that costs more than $1 an hour, which never starts by itself. It
 * stands where what waits for the person stands. The press is for this machine at exactly
 * this price. Afterwards it says, quietly, what happens next.
 */
export function Larger({ model }: { model: Id<"models"> }) {
  const needs = useQuery(api.engines.needs, { model });
  const allow = useMutation(api.engines.allow);
  const [trouble, setTrouble] = useState<string | null>(null);
  const waiting = Boolean(needs && !needs.allowed);
  const press = useNotBefore(waiting, async () => {
    if (!needs) return;
    setTrouble(null);
    try {
      await allow({ model, cents: needs.cents });
    } catch (error) {
      setTrouble(sentence(error, NOT_ALLOWED));
    }
  });
  if (!needs) return null;

  if (needs.allowed) {
    return (
      <Moment>
        <p className={L.say}>
          It starts with the next work on this model. Tell your agent to go on.
        </p>
      </Moment>
    );
  }
  return (
    <Moment kind="waits">
      <section className={L.matter}>
        <Heading>Start a larger GPU?</Heading>
        <div className={L.lines}>
          <p>
            This model needs {needs.machine}, at {needs.price}. Hugging Face bills it to you by the
            minute, and it stops after five idle minutes.
          </p>
        </div>
        <div className={L.acts}>
          <Button className={L.btnBlue} onClick={press}>
            Start it at {needs.price}
          </Button>
        </div>
        <Trouble>{trouble}</Trouble>
      </section>
    </Moment>
  );
}
