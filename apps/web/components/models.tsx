"use client";

// Models: the person's models and branches, each with where it stands, grouped by whose
// repository on Hugging Face they come from (the person's own first, then each
// organization's under its name: a team is an organization on Hugging Face). The list stays
// while a model is picked (it is the layout of app/(window)/models), and the picked one's
// history opens beside it, on the same page: the list in the grid's first three columns,
// the history on the other nine. The list is the UI SDK's navigation menu of plain links,
// upright, in which the arrow keys move from one link to the next; nothing it holds opens on
// top. Moving around answers nothing, so it is ink: the picked model is told by its weight and
// a small mark at its left, never a ground.

import type { Id } from "@lobotoroboto/convex/dataModel";
import { GIT } from "@lobotoroboto/tools/git";
import {
  NavigationMenu,
  NavigationMenuItem,
  NavigationMenuLink,
  NavigationMenuList,
} from "@ui-sdk/react/navigation-menu";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { StateMark } from "@/components/chain";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { Title, useWindow, Waiting } from "@/components/shell";
import { Visit } from "@/components/visit";
import { groupsOf, listedAs, markOf, ownerOf, short } from "@/lib/words";

/** The list of models, and under it what is picked. */
export function ModelsList({ children }: { children: ReactNode }) {
  const { models, name } = useWindow();
  const path = usePathname();
  const named = path.split("/")[2];
  const picked = named ?? models?.[0]?.id;
  const groups = groupsOf(models ?? [], name);
  return (
    <div className={models && models.length > 0 ? L.modelsPage : L.modelsAlone}>
      {models && models.length > 0 ? (
        <NavigationMenu orientation="vertical" aria-label="Your models" className={L.list}>
          <div className={L.listColumns}>
            {groups.map((group, at) => (
              <div key={group.owner} className={L.listGroup}>
                {/* A group's name, only where there is more than one: it names its list. */}
                {groups.length > 1 ? (
                  <p id={`owner-${at}`} className={L.listOwner}>
                    {group.owner}
                  </p>
                ) : null}
                <NavigationMenuList aria-labelledby={groups.length > 1 ? `owner-${at}` : undefined}>
                  {group.models.map((each) => {
                    const { mark, says } = markOf(each.stands);
                    return (
                      <NavigationMenuItem key={each.id} className={L.holds}>
                        <NavigationMenuLink
                          render={<Link href={`/models/${each.id}`} />}
                          className={L.model}
                          title={each.name ?? each.repo}
                          current={each.id === picked}
                        >
                          <StateMark mark={mark} />
                          <span className={L.modelName}>{listedAs(each)}</span>
                          <span className={L.modelFrom}>
                            {each.name !== null
                              ? `a ${GIT.branch} of ${short(each.repo)}`
                              : groups.length > 1
                                ? null
                                : ownerOf(each.repo)}
                          </span>
                          {says ? (
                            <span
                              className={
                                mark === "waits"
                                  ? L.modelSaysYou
                                  : mark === "warn"
                                    ? L.modelSaysLook
                                    : L.modelSays
                              }
                            >
                              {says}
                            </span>
                          ) : null}
                        </NavigationMenuLink>
                      </NavigationMenuItem>
                    );
                  })}
                </NavigationMenuList>
              </div>
            ))}
          </div>
        </NavigationMenu>
      ) : null}
      <div className={models && models.length > 0 ? L.modelsMain : undefined}>{children}</div>
    </div>
  );
}

/** The model picked by its address, or the newest where none is named; its history. */
export function Picked({ model }: { model?: Id<"models"> }) {
  const { models } = useWindow();
  if (models === undefined) return <Waiting />;
  if (models.length === 0) {
    return (
      <Page reads>
        <Title where="Models" />
        <Head title="No models yet" />
        <p className={L.say}>
          Your models appear here as your agent works on them. <Link href="/">Home</Link> says how
          to connect it.
        </p>
      </Page>
    );
  }
  const chosen = model === undefined ? models[0] : models.find((each) => each.id === model);
  if (!chosen) {
    return (
      <Page reads>
        <Title where="Models" />
        <Head title="That model is not here" />
        <p className={L.say}>It may have been removed. Your models are listed above.</p>
      </Page>
    );
  }
  return (
    <>
      <Title where={listedAs(chosen)} />
      <Visit key={chosen.id} listed={chosen} />
    </>
  );
}
