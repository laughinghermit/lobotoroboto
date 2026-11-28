// The door's metadata in the sub-path form of RFC 9728, the one the door's challenge names.
// The same document as at the root form.

import { GET as atTheRoot, OPTIONS as preflight } from "../../route";

export const dynamic = "force-dynamic";

export const GET = atTheRoot;
export const OPTIONS = preflight;
