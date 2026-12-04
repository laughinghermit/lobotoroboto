"use client";

// The window's one shell: the bar across the top of every screen, and the page under it. It
// is the layout of every page of the window (app/(window)/layout.tsx), so moving between
// Home, Models, a model, the guide, Settings and the rules swaps the page in place: the bar
// is never drawn again, and the browser never loads a page anew.
//
// The bar: the lockup at its left (the logo and the name together), which is Home; then at
// most three tabs (the owner's word, 2026-12-01: "3 tabs at most"), the UI SDK's tabs, each a
// link whose selection follows the address; and at its right the person's name. Whoever has
// not signed in sees the guide's tab alone, and whoever has not agreed to the rules of use
// sees none: nothing else opens before they agree.
//
// What the window knows of the person is asked here once, for every page: who they are and
// whether they agreed, together, then their models. While the first of these is not known
// the whole screen is the lockup, waiting.

import { api } from "@lobotoroboto/convex/api";
import { Avatar, AvatarFallback } from "@ui-sdk/react/avatar";
import { Progress, ProgressIndicator, ProgressTrack } from "@ui-sdk/react/progress";
import { Tabs, TabsIndicator, TabsList, TabsPanel, TabsTab } from "@ui-sdk/react/tabs";
import { useConvexAuth } from "convex/react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  createContext,
  type ReactNode,
  useContext,
  useEffect,
  useState,
  ViewTransition,
} from "react";
import { Agree } from "@/components/agree";
import { SignIn } from "@/components/first";
import { Lockup, NAME } from "@/components/lockup";
import * as L from "@/components/looks";
import { startBridge } from "@/lib/bridge";
import { engineIsAJob } from "@/lib/engine-on";
import { useQuery } from "@/lib/live";
import { useAgentTabs } from "@/lib/moves";
import { type Listed, tabTitle } from "@/lib/words";

/**
 * Where the person stands with the window: it is still finding out; they have not signed
 * in; they have and not agreed to the rules of use as they stand; or they are in.
 */
export type Standing = "loading" | "out" | "agree" | "in";

type Known = {
  standing: Standing;
  /** Their name on Hugging Face, once signed in. */
  name: string | null;
  /** Their models, newest first, once they are in; undefined while they come. */
  models: Listed[] | undefined;
};

const Shared = createContext<Known>({ standing: "loading", name: null, models: undefined });

/** What the window knows of the person, for any page under the shell. */
export function useWindow(): Known {
  return useContext(Shared);
}

/** The three tabs, in this order. Home is the lockup, not a tab. */
const TABS = [
  { value: "models", name: "Models", href: "/models" },
  { value: "guide", name: "Guide", href: "/guide" },
  { value: "settings", name: "Settings", href: "/settings" },
] as const;

type Tab = (typeof TABS)[number]["value"];

/** Which tab an address is under, if any: Home, the rules and the rest are under none. */
function tabOf(path: string): Tab | null {
  const first = path.split("/")[1] ?? "";
  return TABS.find((each) => each.value === first)?.value ?? null;
}

export function Shell({ children }: { children: ReactNode }) {
  const { isLoading, isAuthenticated } = useConvexAuth();
  // Who they are and whether they agreed are asked together; their models once they agreed.
  const me = useQuery(api.people.me, isAuthenticated ? {} : "skip");
  const mine = useQuery(api.agreements.mine, isAuthenticated ? {} : "skip");
  const agreed = mine?.agreed === true;
  const models = useQuery(api.window.models, agreed ? {} : "skip");
  const standing: Standing =
    isLoading || (isAuthenticated && (me === undefined || mine === undefined))
      ? "loading"
      : !isAuthenticated
        ? "out"
        : agreed
          ? "in"
          : "agree";
  const path = usePathname();
  const router = useRouter();
  // Signing out, or a session that ends, brings the person to the landing page at `/`, its
  // address with it: the address never stays on a signed-in page that shows someone signed out.
  // Until it has moved, the bar is already theirs signed out and the page beneath is empty.
  const [wasIn, setWasIn] = useState(false);
  const leaving = standing === "out" && wasIn && path !== "/";
  useEffect(() => {
    if (standing === "in" || standing === "agree") setWasIn(true);
    else if (standing === "out" && wasIn) {
      if (path === "/") setWasIn(false);
      else router.replace("/");
    }
  }, [standing, wasIn, path, router]);

  // An agent in the person's browser may read the window and move through it (lib/bridge.ts).
  useEffect(() => {
    void startBridge();
  }, []);

  const tabs = standing === "in" ? TABS : standing === "out" ? TABS.slice(1, 2) : [];
  const current = tabOf(path);
  const shown = current !== null && tabs.some((each) => each.value === current) ? current : null;
  // A person moves by the tab's link; an agent in the browser moves by the bridge, and the
  // address follows it, as it would a press, once its move holds (lib/moves.ts).
  const tabs_ = useAgentTabs(shown, (value) => {
    const to = TABS.find((each) => each.value === value)?.href;
    if (to) router.push(to);
  });

  if (standing === "loading") return <Loading />;

  const name = standing === "out" ? null : (me?.name ?? null);
  const waits = (models ?? []).some((each) => each.stands.needsYou);
  // The page comes in with a short fade; the bar stays as it is.
  const page = <ViewTransition name="page">{leaving ? null : children}</ViewTransition>;

  return (
    <Shared.Provider value={{ standing, name, models }}>
      <Tabs
        value={tabs_.value}
        // A person moves by the tab's link; an agent in the browser moves by the bridge, and
        // the address follows it here, as it would a press.
        onValueChange={tabs_.onValueChange}
        render={<div className={L.shell} />}
      >
        <header className={L.topbar}>
          <Link
            href="/"
            className={L.home}
            aria-label={`${NAME}, home`}
            aria-current={path === "/" ? "page" : undefined}
          >
            <Lockup />
          </Link>
          {tabs.length > 0 ? (
            <TabsList aria-label="Pages" className={L.tabs}>
              {tabs.map((tab) => (
                <TabsTab
                  key={tab.value}
                  value={tab.value}
                  render={<Link href={tab.href} />}
                  className={L.tab}
                >
                  {tab.name}
                  {tab.value === "models" && waits ? (
                    <>
                      <span className={L.waitsDot} aria-hidden="true" />
                      <span className="sr-only">, something waits for you</span>
                    </>
                  ) : null}
                </TabsTab>
              ))}
              <TabsIndicator className={L.indicator} />
            </TabsList>
          ) : null}
          {name ? (
            <span className={L.who}>
              {name}
              <Avatar className={L.avatar}>
                {/* The name stands beside it: the initial is not read out a second time. */}
                <AvatarFallback aria-hidden="true">{name.slice(0, 1).toUpperCase()}</AvatarFallback>
              </Avatar>
            </span>
          ) : standing === "out" ? (
            <span className={L.barSays}>
              {engineIsAJob()
                ? "Free for now. Training runs on your own Hugging Face GPU."
                : "Free. Training runs on this computer."}
            </span>
          ) : null}
        </header>
        <main className={L.main}>
          {shown ? (
            <TabsPanel value={shown} className={L.tabPanel}>
              {page}
            </TabsPanel>
          ) : (
            page
          )}
        </main>
      </Tabs>
    </Shared.Provider>
  );
}

/**
 * What a page needs the person signed in and agreed for: the sign-in until they have signed
 * in, and the rules of use until they have agreed to them as they stand. `back` is where the
 * sign-in brings them back to: a page of the window's own, never an address's query.
 */
export function SignedIn({ back, children }: { back?: `/${string}`; children: ReactNode }) {
  const { standing } = useWindow();
  if (standing === "out") return <SignIn back={back} />;
  if (standing === "agree") return <Agree />;
  return <>{children}</>;
}

/** A page anyone may read (the guide, the rules): the rules first, for whoever must agree. */
export function Public({ children }: { children: ReactNode }) {
  const { standing } = useWindow();
  if (standing === "agree") return <Agree />;
  return <>{children}</>;
}

/**
 * What a tab of the browser is called: what waits for the person first, if anything does,
 * then where they are, then the name.
 */
export function Title({ where }: { where: string | null }) {
  const { models } = useWindow();
  return <title>{tabTitle(models ?? [], where)}</title>;
}

/**
 * The whole screen while the window finds out who is there: the lockup in the middle, its
 * eyes blinking once in a while, and a thin line that runs under the name.
 */
export function Loading() {
  return (
    <main className={L.loading} aria-busy="true">
      <title>{NAME}</title>
      <span className={L.loadingStack}>
        <Lockup large />
        <Progress value={null} aria-label="Loading" className={L.loadingLine}>
          <ProgressTrack className={L.track}>
            <ProgressIndicator />
          </ProgressTrack>
        </Progress>
      </span>
    </main>
  );
}

/**
 * A part of a page that waits for the records: it holds the room its page will take, with the
 * page's heading line kept empty and a fine rule where each of its first rows will stand, so
 * that what arrives takes their place and nothing under the bar moves. It is still: the only
 * mark that moves while the window waits is the loading screen's.
 */
export function Waiting() {
  return (
    <div className={L.waiting} aria-busy="true">
      <span className="sr-only" role="status">
        Loading
      </span>
      <span className={L.waitingHead} aria-hidden="true" />
      <span className={L.waitingRows} aria-hidden="true">
        <span className={L.waitingRow} />
        <span className={L.waitingRow} />
        <span className={L.waitingRow} />
      </span>
    </div>
  );
}
