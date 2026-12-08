"use client";

// Settings: the agents the person let in, the plan, and the account. The window only shows, so
// these are what is pressed here: what an agent cannot do, or must not. Each part stands in two
// halves, its heading and why at the left, its rows at the right, parted by hairlines.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { useMutation } from "convex/react";
import { ChevronRightIcon } from "lucide-react";
import Link from "next/link";
import { type ReactNode, useState } from "react";
import { AgreedVersion } from "@/components/agree";
import { Head, InText, Page } from "@/components/page";
import { DeleteAccount } from "@/components/removal";
import { Title, useWindow, Waiting } from "@/components/shell";
import { Button } from "@/components/ui/button";
import { Item, ItemActions, ItemContent, ItemDescription, ItemTitle } from "@/components/ui/item";
import { authClient } from "@/lib/auth-client";
import { THE_PERSONS } from "@/lib/bridge";
import { useQuery } from "@/lib/live";
import { HOSTED } from "@/lib/tiers";
import { clock } from "@/lib/words";
import { sentence } from "@/lib/yes";

const NOT_THROUGH = "That did not go through. Nothing changed.";

/** The rows of a part of Settings, one under another. */
const ROWS = "flex flex-col";

/** One row of a part of Settings: a hairline over it, as the landing page's rows. */
const ROW = "rounded-none border-t-border px-0";

// ---------------------------------------------------------------------------------------
// Settings: one page, with everything on it.

export function Settings() {
  const { name } = useWindow();
  // Each part's rows come from the records: the page waits for them all, holding its room, so
  // nothing moves once they come.
  const agents = useQuery(api.agents.mine);
  const agreed = useQuery(api.agreements.mine);
  if (agents === undefined || agreed === undefined) return <Waiting />;
  return (
    <Page>
      <Title where="Settings" />
      <Head title="Settings">
        <p>Only you can change what is here.</p>
      </Head>
      <div className="flex flex-col gap-12">
        <Agent />
        <Plan />
        <Part title="Account">
          <ul className={ROWS}>
            <Item render={<li />} className={ROW}>
              <ItemContent>
                <ItemTitle className="font-normal">
                  {name ? `${name}, signed in` : "Signed in"} with Hugging Face
                </ItemTitle>
              </ItemContent>
              <ItemActions>
                <Button
                  variant="outline"
                  data-agent-confirm={THE_PERSONS.signOut}
                  onClick={() => authClient.signOut()}
                >
                  Sign out
                </Button>
              </ItemActions>
            </Item>
            <li>
              <Item
                className={`${ROW} h-auto justify-start font-normal whitespace-normal`}
                render={<Button variant="ghost" render={<Link href="/rules" />} />}
              >
                <ItemContent>
                  <ItemTitle className="font-normal">Rules of use</ItemTitle>
                  <ItemDescription>
                    <AgreedVersion />
                  </ItemDescription>
                </ItemContent>
                <ItemActions>
                  <ChevronRightIcon aria-hidden="true" />
                </ItemActions>
              </Item>
            </li>
            <DeleteAccount.Row />
          </ul>
          <DeleteAccount.Question />
        </Part>
      </div>
    </Page>
  );
}

/** A part of Settings: its heading and why at the left, its rows at the right. */
function Part({ title, why, children }: { title: string; why?: string; children: ReactNode }) {
  return (
    <section className="grid grid-cols-1 gap-6 md:grid-cols-12">
      <div className="flex flex-col gap-2 md:col-span-4">
        <h2 className="text-xl/[1.625rem] font-title tracking-heading">{title}</h2>
        {why ? <p className="text-sm text-muted-foreground">{why}</p> : null}
      </div>
      <div className="flex flex-col gap-4 md:col-span-8">{children}</div>
    </section>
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
    <Part
      title="Your agents"
      why="An agent you let in works on your models for you, and passes on your yes when you write that you approve."
    >
      {agents === undefined ? null : agents.length > 0 ? (
        <ul className={ROWS}>
          {agents.map((agent) => (
            <Item key={agent.id} render={<li />} className={ROW}>
              <ItemContent>
                <ItemTitle className="font-normal">
                  <q>{agent.name}</q>
                </ItemTitle>
                <ItemDescription>
                  let in {clock(agent.letInAt)}
                  {agent.usedAt === null ? null : `, last used ${clock(agent.usedAt)}`}
                </ItemDescription>
              </ItemContent>
              <ItemActions>
                <Button
                  variant="outline"
                  aria-label={`Remove “${agent.name}”`}
                  data-agent-confirm={THE_PERSONS.remove}
                  onClick={() => take(agent.id)}
                >
                  Remove
                </Button>
              </ItemActions>
            </Item>
          ))}
        </ul>
      ) : (
        <ul className={ROWS}>
          <Item render={<li />} className={ROW}>
            <ItemContent>
              <ItemDescription className="line-clamp-none">
                None yet. <InText href="/">Home</InText> says how to connect your agent.
              </ItemDescription>
            </ItemContent>
          </Item>
        </ul>
      )}
      {trouble ? (
        <p className="text-sm text-muted-foreground" role="alert">
          {trouble}
        </p>
      ) : null}
      <p className="text-sm text-muted-foreground">
        Whatever your agent reads here is sent to the company that makes it.
      </p>
    </Part>
  );
}

/** What the hosted service will cost, and what a team is: an organization on Hugging Face, kept there. */
function Plan() {
  return (
    <Part title="Plan and team">
      <ul className={ROWS}>
        <Item render={<li />} className={ROW}>
          <ItemContent>
            <ItemTitle className="font-normal">Price</ItemTitle>
            <ItemDescription className="line-clamp-none">
              {HOSTED.map((each) => `${each.name} is coming soon: ${each.price}.`).join(" ")}
            </ItemDescription>
          </ItemContent>
        </Item>
        <Item render={<li />} className={ROW}>
          <ItemContent>
            <ItemTitle className="font-normal">Teams</ItemTitle>
            <ItemDescription className="line-clamp-none">
              A team is an organization on Hugging Face, with its members, roles and reviews. Models
              from its repositories are listed under its name.
            </ItemDescription>
          </ItemContent>
        </Item>
      </ul>
    </Part>
  );
}
