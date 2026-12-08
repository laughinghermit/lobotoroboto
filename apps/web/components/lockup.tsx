// The lockup: the logo and the name together, as one. It is the window's brand wherever the
// brand shows (the sidebar's head, where it is Home; the loading screen; the error screens),
// drawn from the one mark (components/mark.tsx). The name is written LobotoRoboto.

import { cn } from "@/lib/utils";
import { Mark } from "./mark";

/** The name, as a person reads it. */
export const NAME = "LobotoRoboto";

/** The logo and the name. `large`: the size of the loading screen, where it stands alone. */
export function Lockup({ large = false }: { large?: boolean }) {
  return (
    <span
      className={cn(
        "inline-flex items-center font-semibold tracking-tight text-foreground",
        large ? "gap-3 text-2xl" : "gap-2 text-sm",
      )}
    >
      <Mark className={large ? "size-10" : "size-6"} />
      {NAME}
    </span>
  );
}
