"use client";

// The last line of a page, as a terminal's is: outside what scrolls, across the page,
// under a fine rule (the UI SDK's separator). It says what the page is, once, for the
// whole page: read-only, or, in Settings, the person's alone to change. On a model's page
// it also says, while a GPU works on the model, where it runs and what it costs.

import type { Id } from "@lobotoroboto/convex/dataModel";
import { Separator } from "@ui-sdk/react/separator";
import { WhereItRuns } from "@/components/gpu";
import * as L from "@/components/looks";

/** What nearly every page is: something to read. */
export const READ_ONLY = "Read-only. Your agent does the work.";
/** What Settings is: the few things an agent cannot do for the person. */
export const YOURS_ALONE = "Only you can change what is here.";

export function Status({ model, says = READ_ONLY }: { model?: Id<"models">; says?: string }) {
  return (
    <footer className={L.status}>
      <Separator className={L.rule} />
      <div className={L.statusLine}>
        <span>{says}</span>
        {model ? <WhereItRuns model={model} /> : null}
      </div>
    </footer>
  );
}
