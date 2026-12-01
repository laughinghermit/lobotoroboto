"use client";

// A screen of the window that stands without the list of models beside it: signing in, the
// rules and the guide for whoever is not signed in, letting an agent in, a change report, and
// an address that leads nowhere. It keeps the window's frame (the same first line, with the
// small mark beside the name once, the same left gutter and rhythm, and the same status line
// at its foot), so that every screen reads as one terminal.

import Link from "next/link";
import type { ReactNode } from "react";
import * as L from "@/components/looks";
import { Mark } from "@/components/mark";
import { Scroll } from "@/components/scroll";
import { Status } from "@/components/status";

export function Bare({
  says,
  aside,
  children,
}: {
  /** The status line: what the screen is, once. */
  says: string;
  /** What the first line says of the screen, at its far end: its own name, small. */
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className={L.bare}>
      <header className={L.firstLine}>
        {/* The name leads home, as it does in the window. */}
        <Link href="/" className={L.brandLink}>
          <Mark small size="1.5em" className={L.markBrand} />
          LobotoRoboto
        </Link>
        {aside ? <span className={L.headSays}>{aside}</span> : null}
      </header>
      <Scroll as={<main />} className={L.main} view={L.mainView}>
        {children}
      </Scroll>
      <Status says={says} />
    </div>
  );
}
