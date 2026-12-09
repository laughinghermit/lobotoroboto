// LobotoRoboto's mark: a plain square with sharp corners, nothing drawn in it (decided
// 2026-12-07, sharp since 2026-12-08). It is drawn as shadcn's sidebar blocks draw a brand mark,
// a square span, with no rounding, filled with the foreground: black on a light ground, white on
// a dark one.

import { cn } from "@/lib/utils";

/** The mark. Its size is given by `className` (size-6 in the bar, size-10 on the loading screen). */
export function Mark({ className }: { className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={cn("aspect-square shrink-0 rounded-none bg-foreground", className)}
    />
  );
}
