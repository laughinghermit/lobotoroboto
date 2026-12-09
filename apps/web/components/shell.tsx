"use client";

// The window's one shell, the layout of every page of the window (app/(window)/layout.tsx): moving
// between Home, Models, a model, the guide, Settings and the rules swaps the page in place, the
// shell is never drawn again, and the browser never loads a page anew.
//
// For a person who is in, it is shadcn's sidebar, composed as its `sidebar-07` block composes it
// (a sidebar that folds to icons): the lockup at its head, which is Home; Models, Guide and
// Settings; and the person at its foot. Each of these is a link drawn by the Button, so the UI
// SDK's bridge can follow it (lib/bridge.ts). Whoever has not signed in, or has not agreed to the
// rules of use, has no sidebar: a plain header with the lockup, the guide's link for whoever has
// not signed in, and nothing else, since nothing opens before they agree.
//
// What the window knows of the person is asked here once, for every page: who they are and
// whether they agreed, together, then their models. While the first of these is not known the
// whole screen is the lockup, waiting.

import { api } from "@lobotoroboto/convex/api";
import { useConvexAuth } from "convex/react";
import { BookOpenIcon, BoxIcon, Settings2Icon } from "lucide-react";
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
import { Mark } from "@/components/mark";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarRail,
  SidebarTrigger,
} from "@/components/ui/sidebar";
import { Skeleton } from "@/components/ui/skeleton";
import { startBridge } from "@/lib/bridge";
import { useQuery } from "@/lib/live";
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

/** The three pages of the sidebar, in this order. Home is the lockup, not one of them. */
export const PAGES = [
  { value: "models", name: "Models", href: "/models", icon: BoxIcon },
  { value: "guide", name: "Guide", href: "/guide", icon: BookOpenIcon },
  { value: "settings", name: "Settings", href: "/settings", icon: Settings2Icon },
] as const;

type PageName = (typeof PAGES)[number]["value"];

/** Which page an address is under, if any: Home, the rules and the rest are under none. */
export function pageOf(path: string): PageName | null {
  const first = path.split("/")[1] ?? "";
  return PAGES.find((each) => each.value === first)?.value ?? null;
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
  // Until it has moved, the shell is already theirs signed out and the page beneath is empty.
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

  if (standing === "loading") return <Loading />;

  const name = standing === "out" ? null : (me?.name ?? null);
  const waits = (models ?? []).some((each) => each.stands.needsYou);
  // The page comes in with a short fade; the shell stays as it is.
  const page = <ViewTransition name="page">{leaving ? null : children}</ViewTransition>;

  return (
    <Shared.Provider value={{ standing, name, models }}>
      {standing === "in" ? (
        <InShell path={path} name={name} waits={waits}>
          {page}
        </InShell>
      ) : (
        <OutShell path={path} name={name} out={standing === "out"}>
          {page}
        </OutShell>
      )}
    </Shared.Provider>
  );
}

/** The home link's own words: the lockup's name, and where it leads. */
const HOME_LABEL = `${NAME}, home`;

/**
 * The sidebar of a person who is in, as `sidebar-07` composes it, with the page beside it.
 * Exported for its test.
 */
export function InShell({
  path,
  name,
  waits,
  children,
}: {
  path: string;
  name: string | null;
  /** Whether something of the person's models waits for their answer. */
  waits: boolean;
  children: ReactNode;
}) {
  const current = pageOf(path);
  return (
    <SidebarProvider>
      <Sidebar collapsible="icon">
        <SidebarHeader>
          <SidebarMenu>
            <SidebarMenuItem>
              <SidebarMenuButton
                size="lg"
                isActive={path === "/"}
                className="[&_svg]:size-7"
                render={
                  <Button
                    variant="ghost"
                    className="justify-start"
                    aria-label={HOME_LABEL}
                    aria-current={path === "/" ? "page" : undefined}
                    render={<Link href="/" />}
                  />
                }
              >
                <Lockup />
              </SidebarMenuButton>
            </SidebarMenuItem>
          </SidebarMenu>
        </SidebarHeader>
        <SidebarContent>
          <SidebarGroup>
            <SidebarMenu aria-label="Pages">
              {PAGES.map((each) => (
                <SidebarMenuItem key={each.value}>
                  <SidebarMenuButton
                    isActive={current === each.value}
                    tooltip={each.name}
                    render={
                      <Button
                        variant="ghost"
                        className="justify-start font-normal"
                        aria-current={current === each.value ? "page" : undefined}
                        render={<Link href={each.href} />}
                      />
                    }
                  >
                    <each.icon aria-hidden="true" />
                    <span>{each.name}</span>
                    {each.value === "models" && waits ? (
                      <>
                        <span
                          className="ml-auto size-2 shrink-0 rounded-full bg-info motion-safe:animate-pulse"
                          aria-hidden="true"
                        />
                        <span className="sr-only">, something waits for you</span>
                      </>
                    ) : null}
                  </SidebarMenuButton>
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </SidebarGroup>
        </SidebarContent>
        {name ? (
          <SidebarFooter>
            <div className="flex items-center gap-2 overflow-hidden p-2 text-sm group-data-[collapsible=icon]:p-0">
              <Avatar>
                {/* The name stands beside it: the initial is not read out a second time. */}
                <AvatarFallback aria-hidden="true">{name.slice(0, 1).toUpperCase()}</AvatarFallback>
              </Avatar>
              <span className="min-w-0 truncate font-medium">{name}</span>
            </div>
          </SidebarFooter>
        ) : null}
        <SidebarRail />
      </Sidebar>
      <SidebarInset>
        <header className="flex h-16 shrink-0 items-center gap-2 transition-[width,height] ease-linear group-has-data-[collapsible=icon]/sidebar-wrapper:h-12">
          <div className="flex items-center gap-2 px-4">
            <SidebarTrigger className="-ml-1" />
          </div>
        </header>
        {children}
      </SidebarInset>
    </SidebarProvider>
  );
}

/**
 * The shell of whoever has not signed in, or has not agreed to the rules of use: a plain header
 * and the page under it. Exported for its test.
 */
export function OutShell({
  path,
  name,
  out,
  children,
}: {
  path: string;
  name: string | null;
  /** Whether they have not signed in: then the guide's link stands in the header. */
  out: boolean;
  children: ReactNode;
}) {
  return (
    <div className="flex min-h-svh flex-col bg-background">
      <header className="sticky top-0 z-10 border-b bg-background">
        <div className="mx-auto flex h-16 w-full max-w-[1400px] items-center gap-6 px-6">
          <Button
            variant="ghost"
            className="h-auto p-0 hover:bg-transparent aria-expanded:bg-transparent dark:hover:bg-transparent"
            aria-label={HOME_LABEL}
            aria-current={path === "/" ? "page" : undefined}
            render={<Link href="/" />}
          >
            <Mark className="size-5" />
          </Button>
          {out ? (
            <nav aria-label="Pages">
              <Button
                variant="ghost"
                className="h-auto p-0 font-normal text-muted-foreground hover:bg-transparent hover:text-foreground aria-[current=page]:text-foreground dark:hover:bg-transparent"
                aria-current={pageOf(path) === "guide" ? "page" : undefined}
                render={<Link href="/guide" />}
              >
                Guide
              </Button>
            </nav>
          ) : null}
          <div className="ml-auto flex items-center gap-2 text-sm text-muted-foreground">
            {name ? (
              <>
                <span className="font-medium text-foreground">{name}</span>
                <Avatar size="sm">
                  <AvatarFallback aria-hidden="true">
                    {name.slice(0, 1).toUpperCase()}
                  </AvatarFallback>
                </Avatar>
              </>
            ) : null}
          </div>
        </div>
      </header>
      <main className="flex flex-1 flex-col">{children}</main>
    </div>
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

/** The whole screen while the window finds out who is there: the lockup, and a line under it. */
export function Loading() {
  return (
    <main className="flex min-h-svh items-center justify-center bg-background" aria-busy="true">
      <title>{NAME}</title>
      <div className="flex w-56 flex-col items-center gap-6">
        <Lockup large />
        <Progress value={null} aria-label="Loading" className="w-full" />
      </div>
    </main>
  );
}

/**
 * A part of a page that waits for the records: it holds the room its page will take, with the
 * page's heading kept empty and a hairline where each of its first rows will stand, so that
 * what arrives takes their place and nothing moves. It is still: the only mark that moves while
 * the window waits is the loading screen's.
 */
export function Waiting() {
  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-8 px-6 py-10" aria-busy="true">
      <span className="sr-only" role="status">
        Loading
      </span>
      <Skeleton className="h-9 w-64 animate-none" aria-hidden="true" />
      <div className="flex flex-col divide-y border-y" aria-hidden="true">
        <div className="h-14" />
        <div className="h-14" />
        <div className="h-14" />
      </div>
    </div>
  );
}
