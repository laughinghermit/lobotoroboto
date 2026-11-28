"use client";

// A pane that moves by itself when it holds a lot: the UI SDK's scroll area, with a thin
// bar of its own that shows whenever there is more than fits. So a person sees that a
// pane can be moved, and every pane says it the same way.

import {
  ScrollArea,
  ScrollAreaContent,
  ScrollAreaScrollbar,
  ScrollAreaThumb,
  ScrollAreaViewport,
} from "@ui-sdk/react/scroll-area";
import type { ReactElement, ReactNode } from "react";
import * as L from "@/components/looks";

export function Scroll({
  className,
  view = L.view,
  held = "held",
  as,
  label,
  toEnd,
  underHead,
  children,
}: {
  className: string;
  /** What its view and its content look like, where it is more than the plain pane. */
  view?: string;
  held?: string;
  /** What the pane is, where it is more than a part of the page: its `main`, or an `aside`. */
  as?: ReactElement;
  /** What the pane is called, for whoever listens to the page. */
  label?: string;
  /** Whether it opens at its foot and keeps to it while it fills in, as the history of a chat does. */
  toEnd?: boolean;
  /** Whether the pane's first line is a head that stays: its bar then begins under it. */
  underHead?: boolean;
  children: ReactNode;
}) {
  return (
    <ScrollArea className={className} render={as} aria-label={label} type="auto" stickToEnd={toEnd}>
      <ScrollAreaViewport className={view}>
        <ScrollAreaContent className={held}>{children}</ScrollAreaContent>
      </ScrollAreaViewport>
      <ScrollAreaScrollbar className={underHead ? L.railUnder : L.rail}>
        <ScrollAreaThumb className={L.thumb} />
      </ScrollAreaScrollbar>
    </ScrollArea>
  );
}
