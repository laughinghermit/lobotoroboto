// What every page of the window is made of, beside the sidebar: one column on the content width
// (up to 1,200, with 24 at each side; 1,400 on an outside page, as its header), its one heading at its head and everything under it at
// the same edge. The page scrolls as one; nothing inside it scrolls by itself.

import Link from "next/link";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/**
 * A page of the window: its head, and its parts under it. A page of words (`reads`) is held
 * to the reading measure.
 */
export function Page({
  children,
  reads,
  outside,
}: {
  children: ReactNode;
  reads?: boolean;
  /** An outside page (the guide): on the outside pages' width, 1,400, as its header. */
  outside?: boolean;
}) {
  return (
    <div
      className={cn(
        "mx-auto flex w-full flex-col gap-8 px-6 py-10",
        reads ? "max-w-[68ch]" : outside ? "max-w-[1400px]" : "max-w-[1200px]",
      )}
    >
      {children}
    </div>
  );
}

/** The head of a page: its one heading, and what is said under it or at its far end. */
export function Head({
  title,
  whole,
  mono,
  aside,
  children,
  part,
}: {
  title: string;
  /** The name in full, where the title is its short form. */
  whole?: string;
  /** Whether the title is a name a machine reads (a model's): then it is set in the mono. */
  mono?: boolean;
  /** What stands at the far end of the heading's line: a model's counts. */
  aside?: ReactNode;
  /** What is said under the heading. */
  children?: ReactNode;
  /** A model's head: its name at a part's size, with one rule beneath. */
  part?: boolean;
}) {
  return (
    <header className={cn("flex flex-col gap-2", part && "border-b pb-4")}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
        <h1
          className={cn(
            "min-w-0 truncate font-(--font-weight-title) text-foreground",
            part ? "text-xl/[1.625rem] tracking-heading" : "text-[2rem]/[2.5rem] tracking-title",
            (mono || part) && "font-mono",
          )}
          title={whole}
        >
          {title}
        </h1>
        {aside}
      </div>
      {children ? <div className="text-muted-foreground">{children}</div> : null}
    </header>
  );
}

/**
 * A link inside a sentence, drawn by the Button as a link so that the UI SDK's bridge can follow
 * it (lib/bridge.ts). An address outside the window (`outside`) is a plain `<a>`.
 */
export function InText({
  href,
  outside,
  children,
}: {
  href: string;
  outside?: boolean;
  children: ReactNode;
}) {
  return (
    <Button
      variant="link"
      className="inline h-auto p-0 align-baseline text-[length:inherit] whitespace-normal font-normal underline decoration-muted-foreground underline-offset-[3px] hover:decoration-foreground"
      // biome-ignore lint/a11y/useAnchorContent: the Button puts its children in the link.
      render={outside || href.startsWith("#") ? <a href={href} /> : <Link href={href} />}
    >
      {children}
    </Button>
  );
}
