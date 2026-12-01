"use client";

// The window: one screen, and nothing on top of it. Your models on the left, with your
// settings at the list's foot. Beside the list, one page at a time: a model's page, what
// is one level in from it, or settings. The window only shows: whatever is asked or
// answered is done in the person's own agent.
//
// It fills the browser's window, whatever its size. Where the window is wide enough for
// panes, a person makes a side pane wider by dragging its edge, and shuts or opens it as in
// an editor of code: by dragging the edge past its middle, or with Enter or a double-click
// on the edge. Nothing else is pressed for it. The window remembers how they left it.
// Each pane moves by itself when it holds a lot.
//
// All of it is made of the UI SDK's parts: its resizable panels, its scroll areas, and for the list at the side its navigation menu, upright and of plain links,
// in which the arrow keys move from one link to the next.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { RULES } from "@lobotoroboto/convex/rulesOfUse";
import {
  NavigationMenu,
  NavigationMenuItem,
  NavigationMenuLink,
  NavigationMenuList,
} from "@ui-sdk/react/navigation-menu";
import { Resizable, ResizableHandle, ResizablePanel } from "@ui-sdk/react/resizable";
import { Authenticated, AuthLoading, Unauthenticated } from "convex/react";
import Link from "next/link";
import { Agreed } from "@/components/agree";
import { Bare } from "@/components/bare";
import { StateMark } from "@/components/chain";
import { SignIn } from "@/components/first";
import { GUIDE_TITLE, Guide } from "@/components/guide";
import * as L from "@/components/looks";
import { Mark } from "@/components/mark";
import { Head, Page, Waiting } from "@/components/page";
import { Settings } from "@/components/pages";
import { Rules } from "@/components/rules";
import { Scroll } from "@/components/scroll";
import { Start } from "@/components/sheets";
import { READ_ONLY, Status, YOURS_ALONE } from "@/components/status";
import { Visit } from "@/components/visit";
import { useQuery } from "@/lib/live";
import { usePanes } from "@/lib/room";
import { groupsOf, listedAs, markOf, tabTitle } from "@/lib/words";

/** What is shown when it is not a model's own page. */
type Shown = "settings" | "rules" | "guide";

type Asked = {
  model?: Id<"models">;
  page?: Shown;
};

export function Window({ model, page }: Asked) {
  return (
    <>
      <AuthLoading>
        <Waiting />
      </AuthLoading>
      <Unauthenticated>
        <SignIn />
      </Unauthenticated>
      <Authenticated>
        <SignedIn model={model} page={page} />
      </Authenticated>
    </>
  );
}

/**
 * The rules of use, at their own address: in the window, with its list beside them, for
 * whoever is signed in; and by themselves for whoever is not, since anyone may read them.
 */
export function RulesInPlace() {
  return (
    <>
      <AuthLoading>
        <Waiting />
      </AuthLoading>
      <Unauthenticated>
        <Bare says={READ_ONLY}>
          <Rules />
        </Bare>
      </Unauthenticated>
      <Authenticated>
        <SignedIn page="rules" />
      </Authenticated>
    </>
  );
}

/** The guide, at its own address: placed as the rules are, for anyone. */
export function GuideInPlace() {
  return (
    <>
      <AuthLoading>
        <Waiting />
      </AuthLoading>
      <Unauthenticated>
        <Bare says={READ_ONLY}>
          <Guide />
        </Bare>
      </Unauthenticated>
      <Authenticated>
        <SignedIn page="guide" />
      </Authenticated>
    </>
  );
}

function SignedIn({ model, page }: Asked) {
  const me = useQuery(api.people.me);
  if (me === undefined) return <Waiting />;
  // Nothing else is shown before the person has agreed to the rules of use as they stand.
  return (
    <Agreed>
      <Frame name={me.name} model={model} page={page} />
    </Agreed>
  );
}

function Frame({ name, model, page: asked }: Asked & { name: string | null }) {
  const models = useQuery(api.window.models);
  // Where the window is wide enough it is laid out in panes: the list, and the page.
  const inPanes = usePanes();
  const page = asked;
  // A page of one's own things names no model. A model that was named is the one shown,
  // on its own page or one level in. With none named, it is the newest.
  const chosen =
    page === "settings" || page === "rules" || page === "guide"
      ? undefined
      : model === undefined
        ? models?.[0]
        : models?.find((each) => each.id === model);

  // The tab says what waits for the person, and where it is: they find it among others.
  const where =
    page === "settings"
      ? "Settings"
      : page === "rules"
        ? RULES.title
        : page === "guide"
          ? GUIDE_TITLE
          : chosen
            ? listedAs(chosen)
            : null;
  const title = tabTitle(models ?? [], where);

  const list = (
    // The list's own parts and its links' holders draw nothing and take no room: the
    // links stand in the list exactly as they would without them.
    <NavigationMenu className={L.side} orientation="vertical" aria-label="LobotoRoboto">
      {/* The name leads home: to the person's models and the first steps. */}
      <Link href="/" className={L.brand} title="Home">
        <Mark small size="1.5em" className={L.markBrand} />
        LobotoRoboto
      </Link>
      <NavigationMenuList render={<div />} className={L.links}>
        <Scroll className={L.models} view={L.modelsView} held={L.modelsHeld}>
          {/* With no model yet, the list says what it is for: it is not left bare. */}
          {models?.length === 0 ? <p className={L.listEmpty}>Your models appear here.</p> : null}
          {groupsOf(models ?? [], name).map((group, _, all) => (
            <div key={group.owner} className={L.listGroup}>
              {/* A group's name, only where there is more than one: whose repository on
                  Hugging Face its models come from, the person's own first. */}
              {all.length > 1 ? <p className={L.listOwner}>{group.owner}</p> : null}
              {group.models.map((each) => {
                const { mark, says } = markOf(each.stands);
                return (
                  <NavigationMenuItem key={each.id} render={<div />} className={L.holds}>
                    <NavigationMenuLink
                      render={<Link href={`/models/${each.id}`} />}
                      className={L.model}
                      title={each.name ?? each.repo}
                      current={each.id === chosen?.id}
                    >
                      <StateMark mark={mark} />
                      <span className={L.modelName}>
                        {listedAs(each)}
                        {says ? (
                          <small
                            className={
                              mark === "waits"
                                ? L.modelSaysYou
                                : mark === "warn"
                                  ? L.modelSaysLook
                                  : L.modelSays
                            }
                          >
                            {says}
                          </small>
                        ) : null}
                      </span>
                    </NavigationMenuLink>
                  </NavigationMenuItem>
                );
              })}
            </div>
          ))}
        </Scroll>
        {/* The foot of the list: what is the person's own. */}
        <div className={L.foot}>
          <NavigationMenuItem render={<div />} className={L.holds}>
            <NavigationMenuLink
              render={<Link href="/guide" />}
              className={L.who}
              current={page === "guide"}
            >
              <span className={L.whoName}>Guide</span>
            </NavigationMenuLink>
          </NavigationMenuItem>
          <NavigationMenuItem render={<div />} className={L.holds}>
            <NavigationMenuLink
              render={<Link href="/settings" />}
              className={L.who}
              current={page === "settings"}
            >
              <span className={L.whoName}>Settings</span>
            </NavigationMenuLink>
          </NavigationMenuItem>
        </div>
      </NavigationMenuList>
    </NavigationMenu>
  );
  // A model's own page is the history of a chat: it opens at its newest part and keeps
  // to it while it fills in, until the person goes back up to read. Any other page
  // opens at its top.
  const chat = page === undefined && chosen !== undefined;
  const shown = (
    <div className={L.stage}>
      <Scroll as={<main />} className={L.main} view={L.mainView} toEnd={chat} underHead>
        {page === "guide" ? (
          <Guide />
        ) : page === "rules" ? (
          <Rules />
        ) : page === "settings" ? (
          <Settings name={name} />
        ) : models === undefined ? null : chosen ? (
          <Visit key={chosen.id} listed={chosen} />
        ) : model === undefined ? (
          // No model yet: how to begin, said once, where a model's page would stand.
          <Page>
            <Head title="Your models" />
            <Start />
          </Page>
        ) : (
          <Page>
            <Head title="That model is not here" />
            <p className={L.say}>
              It may have been removed. <Link href="/">Your models</Link> are listed beside.
            </p>
          </Page>
        )}
      </Scroll>
      {/* The last line of the page, outside what scrolls. */}
      {chat && chosen ? (
        <Status model={chosen.id} />
      ) : (
        <Status says={page === "settings" ? YOURS_ALONE : undefined} />
      )}
    </div>
  );

  // A narrow window: the list, and the page beside it or under it. Nothing to size.
  if (!inPanes) {
    return (
      <div className={L.win}>
        <title>{title}</title>
        {list}
        {shown}
      </div>
    );
  }
  return (
    <Resizable
      className={L.winPanes}
      // Each set of panes keeps the sizes it was left with.
      autoSaveId="lobotoroboto-window-4"
    >
      <title>{title}</title>
      <ResizablePanel
        id="models"
        className={L.pane}
        defaultSize={20}
        minSize={14}
        maxSize={36}
        collapsible
      >
        {list}
      </ResizablePanel>
      <ResizableHandle
        className={L.split}
        aria-label="Resize the list of your models. Enter shuts or opens it."
      />
      <ResizablePanel id="page" className={L.pane} minSize={50}>
        {shown}
      </ResizablePanel>
    </Resizable>
  );
}
