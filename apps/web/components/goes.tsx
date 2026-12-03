"use client";

// A link the browser's agent can follow. The UI SDK's bridge lists only its own parts: a plain
// link is none, and a NavigationMenu's link is not pressed by it. Its docs say a link an agent
// should follow is rendered through a Button, which keeps the link's element, address and
// semantics (and opens in a new tab as a link does), so the bridge lists it with `press`;
// lib/bridge.ts lets a press through only where the button is such a link. It draws nothing:
// the class given is the whole look, as before.

import { Button } from "@ui-sdk/react/button";
import Link from "next/link";
import type { ReactNode } from "react";

/** A link to a page of the window (or a place on this one, with `#`), which an agent can follow. */
export function Goes({
  href,
  className,
  title,
  current,
  children,
}: {
  href: string;
  className?: string | undefined;
  title?: string | undefined;
  /** Where it is the place being read: `aria-current`. */
  current?: "location" | "page" | undefined;
  children: ReactNode;
}) {
  const inPage = href.startsWith("#");
  return (
    <Button
      className={className}
      title={title}
      aria-current={current}
      // biome-ignore lint/a11y/useAnchorContent: the Button puts its children in the link.
      render={inPage ? <a href={href} /> : <Link href={href} />}
    >
      {children}
    </Button>
  );
}
