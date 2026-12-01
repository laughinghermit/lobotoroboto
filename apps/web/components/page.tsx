// What every page of the window is made of, under the bar: one column that begins at the
// page's left gutter, its one heading at its head and everything under it at the same edge.
// The page scrolls as one; nothing inside it scrolls by itself.

import type { ReactNode } from "react";
import * as L from "@/components/looks";

/**
 * A page of the window: its head, and its parts under it. A page of words (`reads`) is held
 * to the reading measure.
 */
export function Page({ children, reads }: { children: ReactNode; reads?: boolean }) {
  return <div className={reads ? L.pageReads : L.page}>{children}</div>;
}

/** The head of a page: its one heading, and what is said under it or at its far end. */
export function Head({
  title,
  whole,
  mono,
  aside,
  children,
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
}) {
  return (
    <header className={L.head}>
      <div className={L.headLine}>
        <h1 className={mono ? L.headTitleMono : L.headTitle} title={whole}>
          {title}
        </h1>
        {aside}
      </div>
      {children}
    </header>
  );
}
