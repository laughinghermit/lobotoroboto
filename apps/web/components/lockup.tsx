// The lockup: the logo and the name together, as one. It is the window's brand wherever the
// brand shows (the bar, where it is Home; the loading screen; the error screens), drawn from
// the one mark (components/mark.tsx), whose drawing is final. The name is written
// LobotoRoboto.

import * as L from "./looks";
import { Mark } from "./mark";

/** The name, as a person reads it. */
export const NAME = "LobotoRoboto";

/**
 * The logo and the name. `large`: the size of the loading screen, where it stands alone, its
 * eyes blinking once in a while.
 */
export function Lockup({ large = false }: { large?: boolean }) {
  return (
    <span className={large ? L.lockupLarge : L.lockup}>
      <Mark small size={large ? "2.5rem" : "1.75rem"} className={large ? "blinks" : undefined} />
      {NAME}
    </span>
  );
}
