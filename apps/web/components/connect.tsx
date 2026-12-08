"use client";

// The one question that lets an agent in: whether this agent may work for the person. It
// is asked here, in the window, and answered with a press: it guards the account, so no
// agent answers it. An agent's program sent the person's browser here (app/oauth/
// authorize), and the answer sends it back there (packages/convex/convex/agents.ts).
//
// The name is the agent's program's own, text from outside, and stands in quotation
// marks. Where it answers is said plainly, from the address the records checked.

import { api } from "@lobotoroboto/convex/api";
import { BY_ITSELF_UP_TO, priceOf } from "@lobotoroboto/convex/shown";
import { useMutation } from "convex/react";
import { useEffect, useId, useRef, useState } from "react";
import { Head, Page } from "@/components/page";
import { Button } from "@/components/ui/button";
import { armWhenSeen } from "@/lib/arming";
import { THE_PERSONS } from "@/lib/bridge";
import { engineIsAJob } from "@/lib/engine-on";
import { useQuery } from "@/lib/live";
import { NOT_BEFORE } from "@/lib/one-yes";
import { sentence } from "@/lib/yes";

export function Connect({ handle }: { handle: string }) {
  const asked = useQuery(api.agents.asking, { handle });
  const answer = useMutation(api.agents.answer);
  const [going, setGoing] = useState(false);
  const [over, setOver] = useState(false);
  const [trouble, setTrouble] = useState<string | null>(null);
  const only = useId();
  // "Allow" counts only once the page has stood visible and focused for a while: a page
  // opened under someone's double-click elsewhere is not pressed by its second click.
  const [armed, setArmed] = useState(false);
  useEffect(() => armWhenSeen(window, NOT_BEFORE, setArmed), []);
  // The question as it stood when it was answered: the live query turns to "over" as soon
  // as the answer lands, while the browser is still on its way back to the agent.
  const last = useRef<Extract<NonNullable<typeof asked>, { over: false }> | null>(null);
  if (asked && !asked.over) last.current = asked;
  const question = going ? last.current : asked && !asked.over ? asked : null;

  async function say(allow: boolean) {
    if (allow && !armed) return;
    setTrouble(null);
    setGoing(true);
    try {
      const answered = await answer({ handle, allow });
      if (answered.over) {
        setOver(true);
        setGoing(false);
        return;
      }
      // Back to the agent's program, which takes it from there. `going` stays true, so the
      // request, now answered, is not shown as one that ran out while the browser leaves, and
      // the button stays pending (the UI SDK's own way: its Promise never settles) till then.
      window.location.assign(answered.to);
      await new Promise<never>(() => {});
    } catch (error) {
      setTrouble(sentence(error, "That did not go through."));
      setGoing(false);
    }
  }

  return (
    <>
      <title>Let an agent in · LobotoRoboto</title>
      {asked === undefined ? null : question === null || over ? (
        <Page reads>
          <Head title="This request has run out" />
          <p>Start it again from your agent.</p>
        </Page>
      ) : (
        <Page reads>
          <Head title="Let this agent work for you?">
            <p id={only}>Only you can answer this. Your agent cannot.</p>
          </Head>
          <section className="flex flex-col gap-6 border-t pt-6">
            <div className="flex flex-col gap-3 leading-7">
              <p>
                <q>{question.name}</q>
                {question.from === null ? null : ` (${question.from})`} asks to work on your models:
                to look at them, to plan changes, and to pass on your yes when you write that you
                approve.
              </p>
              {engineIsAJob() ? (
                <p>
                  It can start a GPU on your Hugging Face account, up to {priceOf(BY_ITSELF_UP_TO)}.
                </p>
              ) : null}
              <p>
                {question.answersAt === null
                  ? "It answers on this computer."
                  : `It answers at ${question.answersAt}.`}
              </p>
              <p>You can remove it in Settings at any time.</p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              {/* Pending while the answer goes, by the UI SDK's own way (`say` returns its
                  Promise); reachable while it waits to count, and saying whose it is. */}
              <Button
                size="lg"
                disabled={!armed}
                focusableWhenDisabled
                aria-describedby={only}
                data-agent-confirm={THE_PERSONS.allow}
                onClick={() => say(true)}
              >
                Allow
              </Button>
              <Button
                size="lg"
                variant="outline"
                data-agent-confirm={THE_PERSONS.refuse}
                onClick={() => say(false)}
              >
                Do not allow
              </Button>
            </div>
            {trouble ? (
              <p className="text-sm text-muted-foreground" role="alert">
                {trouble}
              </p>
            ) : null}
          </section>
        </Page>
      )}
    </>
  );
}
