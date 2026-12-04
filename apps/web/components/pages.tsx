"use client";

// Settings: the agents the person let in, the plan, and the account. The window
// only shows, so these are what is pressed here: what an agent cannot do, or must not.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { Button } from "@ui-sdk/react/button";
import { useMutation } from "convex/react";
import Link from "next/link";
import { useState } from "react";
import { AgreedVersion } from "@/components/agree";
import { Chevron } from "@/components/icons";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { DeleteAccount } from "@/components/removal";
import { Trouble } from "@/components/sheets";
import { Title, useWindow, Waiting } from "@/components/shell";
import { authClient } from "@/lib/auth-client";
import { THE_PERSONS } from "@/lib/bridge";
import { useQuery } from "@/lib/live";
import { HOSTED } from "@/lib/tiers";
import { clock } from "@/lib/words";
import { sentence } from "@/lib/yes";

const NOT_THROUGH = "That did not go through. Nothing changed.";

// ---------------------------------------------------------------------------------------
// Settings: one page, with everything on it.

export function Settings() {
  const { name } = useWindow();
  // Each part's rows come from the records: the page waits for them all, holding its room, so
  // nothing moves once they come.
  const agents = useQuery(api.agents.mine);
  const plan = useQuery(api.subscriptions.mine);
  const agreed = useQuery(api.agreements.mine);
  if (agents === undefined || plan === undefined || agreed === undefined) return <Waiting />;
  return (
    <Page>
      <Title where="Settings" />
      <Head title="Settings">
        <p className={L.headSays}>Only you can change what is here.</p>
      </Head>
      <div className={L.settings}>
        <Agent />
        <Plan />
        <section className={L.set}>
          <div className={L.setHead}>
            <h2 className={L.setTitle}>Account</h2>
          </div>
          <div className={L.setBody}>
            <div className={L.group}>
              <div className={L.row}>
                <span className={L.grow}>
                  {name ? `${name}, signed in` : "Signed in"} with Hugging Face
                </span>
                <Button
                  className={L.btnPlainSmall}
                  data-agent-confirm={THE_PERSONS.signOut}
                  onClick={() => authClient.signOut()}
                >
                  Sign out
                </Button>
              </div>
              <Link href="/rules" className={L.rowGo}>
                <span className={L.grow}>
                  Rules of use
                  <AgreedVersion />
                </span>
                <Chevron />
              </Link>
              <DeleteAccount.Row />
            </div>
            <DeleteAccount.Question />
          </div>
        </section>
      </div>
    </Page>
  );
}

/**
 * The agents the person let in, each of which works on their models for them and passes
 * on their yes when they write that they approve. An agent is let in from the agent
 * itself, through the person's browser, and removed here: nothing is copied or shown.
 */
function Agent() {
  const agents = useQuery(api.agents.mine);
  const remove = useMutation(api.agents.remove);
  const [trouble, setTrouble] = useState<string | null>(null);

  async function take(agent: Id<"agentGrants">) {
    setTrouble(null);
    try {
      await remove({ agent });
    } catch (error) {
      setTrouble(sentence(error, NOT_THROUGH));
    }
  }

  return (
    <section className={L.set}>
      <div className={L.setHead}>
        <h2 className={L.setTitle}>Your agents</h2>
        <p className={L.setWhy}>
          An agent you let in works on your models for you, and passes on your yes when you write
          that you approve.
        </p>
      </div>
      <div className={L.setBody}>
        {agents === undefined ? null : agents.length > 0 ? (
          <div className={L.group}>
            {agents.map((agent) => (
              <div key={agent.id} className={L.row}>
                <span className={L.grow}>
                  <q>{agent.name}</q>
                  <small className={L.rowSmall}>
                    let in {clock(agent.letInAt)}
                    {agent.usedAt === null ? null : `, last used ${clock(agent.usedAt)}`}
                  </small>
                </span>
                <Button
                  className={L.btnPlainSmall}
                  aria-label={`Remove “${agent.name}”`}
                  data-agent-confirm={THE_PERSONS.remove}
                  onClick={() => take(agent.id)}
                >
                  Remove
                </Button>
              </div>
            ))}
          </div>
        ) : (
          <p className={L.fine}>None yet. In Claude Code, run /mcp and choose lobotoroboto.</p>
        )}
        <Trouble>{trouble}</Trouble>
        <p className={L.fine}>
          Whatever your agent reads here is sent to the company that makes it.
        </p>
      </div>
    </section>
  );
}

/** The plan, and what a team is: an organization on Hugging Face, kept there. */
function Plan() {
  const plan = useQuery(api.subscriptions.mine);
  const [trouble, setTrouble] = useState<string | null>(null);

  async function subscribe() {
    setTrouble(null);
    try {
      const answer = await fetch("/api/subscribe", { method: "POST" });
      const body = (await answer.json().catch(() => ({}))) as { url?: unknown; refused?: unknown };
      if (answer.ok && typeof body.url === "string") {
        window.location.assign(body.url);
        return;
      }
      setTrouble(
        typeof body.refused === "string" && body.refused
          ? body.refused
          : "That did not go through. Nothing changed.",
      );
    } catch {
      setTrouble("That did not go through. Nothing changed.");
    }
  }

  return (
    <section className={L.set}>
      <div className={L.setHead}>
        <h2 className={L.setTitle}>Plan and team</h2>
      </div>
      <div className={L.setBody}>
        <div className={L.group}>
          {plan?.limited && plan.paid ? (
            <div className={L.row}>
              <span className={L.grow}>
                Subscribed: {plan.price}.
                {plan.until !== null ? (
                  <small className={L.rowSmall}>
                    Paid until{" "}
                    {new Date(plan.until).toLocaleDateString(undefined, {
                      year: "numeric",
                      month: "long",
                      day: "numeric",
                    })}
                    .
                  </small>
                ) : null}
              </span>
            </div>
          ) : plan?.limited ? (
            <div className={L.row}>
              <span className={L.grow}>
                Free: {plan.free === 1 ? "one model" : `${plan.free} models`}.
              </span>
              <Button
                className={L.btnPlainSmall}
                data-agent-confirm={THE_PERSONS.subscribe}
                onClick={subscribe}
              >
                Subscribe for {plan.price}
              </Button>
            </div>
          ) : (
            <div className={L.row}>
              <span className={L.grow}>
                Free for now
                <small className={L.rowSmall}>
                  Paid plans are coming soon: {HOSTED.map((each) => each.name).join(" and ")}.
                </small>
              </span>
            </div>
          )}
          <div className={L.row}>
            <span className={L.grow}>
              Teams
              <small className={L.rowSmall}>
                A team is an organization on Hugging Face, with its members, roles and reviews.
                Models from its repositories are listed under its name.
              </small>
            </span>
          </div>
        </div>
        <Trouble>{trouble}</Trouble>
      </div>
    </section>
  );
}
