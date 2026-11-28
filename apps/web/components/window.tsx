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
import { Avatar, AvatarFallback } from "@ui-sdk/react/avatar";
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
import { Answers } from "@/components/answers";
import { SignIn } from "@/components/first";
import { GUIDE_TITLE, Guide } from "@/components/guide";
import * as L from "@/components/looks";
import { Mark } from "@/components/mark";
import { Head, Page, Waiting } from "@/components/page";
import { Settings } from "@/components/pages";
import { Rules } from "@/components/rules";
import { Scroll } from "@/components/scroll";
import { Start } from "@/components/sheets";
import { Status, YOURS_ALONE } from "@/components/status";
import { Visit } from "@/components/visit";
import { useQuery } from "@/lib/live";
import { usePanes } from "@/lib/room";
import { happening, listedAs, tabTitle } from "@/lib/words";

/**
 * What is shown when it is not a model's own page. "answers" is one level in from a
 * model's page, and says which model in the address.
 */
type Shown = "settings" | "rules" | "guide" | "answers";

type Asked = {
  model?: Id<"models">;
  page?: Shown;
  /** The check-up whose answers are read, on the page "answers". */
  checkup?: Id<"checkups">;
};

export function Window({ model, page, checkup }: Asked) {
  return (
    <>
      <AuthLoading>
        <Waiting />
      </AuthLoading>
      <Unauthenticated>
        <SignIn />
      </Unauthenticated>
      <Authenticated>
        <SignedIn model={model} page={page} checkup={checkup} />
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
        <Rules />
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
        <Guide />
      </Unauthenticated>
      <Authenticated>
        <SignedIn page="guide" />
      </Authenticated>
    </>
  );
}

function SignedIn({ model, page, checkup }: Asked) {
  const me = useQuery(api.people.me);
  if (me === undefined) return <Waiting />;
  // Nothing else is shown before the person has agreed to the rules of use as they stand.
  return (
    <Agreed>
      <Frame name={me.name} model={model} page={page} checkup={checkup} />
    </Agreed>
  );
}

function Frame({ name, model, page: asked, checkup }: Asked & { name: string | null }) {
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
          {(models ?? []).map((each) => {
            const now = happening(each.stands);
            return (
              <NavigationMenuItem key={each.id} render={<div />} className={L.holds}>
                <NavigationMenuLink
                  render={<Link href={`/models/${each.id}`} />}
                  className={L.model}
                  title={each.name ?? each.repo}
                  current={each.id === chosen?.id}
                >
                  {/* A dot only where the person is waited for: blue, or amber for a finding. */}
                  <i
                    className={now?.sign ? (now.sign === "look" ? L.dotLook : L.dot) : L.dotNone}
                  />
                  <span className={L.modelName}>
                    {listedAs(each)}
                    {now ? (
                      <small
                        className={
                          now.sign === "you"
                            ? L.modelSaysYou
                            : now.sign === "look"
                              ? L.modelSaysLook
                              : L.modelSays
                        }
                      >
                        {now.says}
                      </small>
                    ) : null}
                  </span>
                </NavigationMenuLink>
              </NavigationMenuItem>
            );
          })}
        </Scroll>
        {/* The foot of the list: what is the person's own. */}
        <div className={L.foot}>
          <NavigationMenuItem render={<div />} className={L.holds}>
            <NavigationMenuLink
              render={<Link href="/guide" />}
              className={L.who}
              current={page === "guide"}
            >
              {/* The same round mark as the person's letter beside it: a question's. */}
              <Avatar className={L.face} aria-hidden="true">
                <AvatarFallback>?</AvatarFallback>
              </Avatar>
              <span className={L.whoName}>Guide</span>
            </NavigationMenuLink>
          </NavigationMenuItem>
          <NavigationMenuItem render={<div />} className={L.holds}>
            <NavigationMenuLink
              render={<Link href="/settings" />}
              className={L.who}
              current={page === "settings"}
            >
              {/* The person, as the first letter of their name: the UI SDK's avatar. */}
              <Avatar className={L.face} aria-hidden="true">
                <AvatarFallback>{(name ?? "You").slice(0, 1).toUpperCase()}</AvatarFallback>
              </Avatar>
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
          <Guide inWindow />
        ) : page === "rules" ? (
          <Rules inWindow />
        ) : page === "settings" ? (
          <Settings name={name} />
        ) : models === undefined ? null : chosen ? (
          page === "answers" && checkup ? (
            <Answers key={checkup} listed={chosen} checkup={checkup} />
          ) : (
            <Visit key={chosen.id} listed={chosen} />
          )
        ) : model === undefined ? (
          // No model yet: the first steps stand where a model's page would.
          <Page>
            <Head title="Your models">
              <p className={L.headSays}>You have none yet.</p>
            </Head>
            <Start first />
            <p className={L.fine}>
              <Link href="/guide">The guide</Link> lists what you can ask.
            </p>
          </Page>
        ) : (
          <div className={L.lone}>
            <div>
              <h1 className={L.title}>That model is not here</h1>
              <p className={L.tell}>
                <Link href="/">Your models</Link>
              </p>
            </div>
          </div>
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
