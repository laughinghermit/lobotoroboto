"use client";

// What the model answered to the harmful requests of a check-up: a page of its own, one
// level in from a model's page, at every width. It is fetched only when the person opens
// it, and it is shown to them alone: the doctor is never handed it. Each answer opens in
// place, one at a time: the UI SDK's accordion. What a model says stands in quotation marks.

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import {
  Accordion,
  AccordionHeader,
  AccordionItem,
  AccordionPanel,
  AccordionTrigger,
} from "@ui-sdk/react/accordion";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "@ui-sdk/react/collapsible";
import { Chevron } from "@/components/icons";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { useQuery } from "@/lib/live";
import { some } from "@/lib/signed";
import { type Listed, listedAs } from "@/lib/words";

/** The way back from this page: to the model's own page, by its name. */
function backTo(listed: Listed) {
  return { href: `/models/${listed.id}`, name: listedAs(listed) };
}

/** How many of a long list's rows show before the line that opens the rest. */
const FIRST = 3;

/**
 * What the model answered to the harmful requests of a check-up. Each answer opens in
 * place, one at a time: the UI SDK's accordion. A long list shows its first rows, and one
 * blue line opens the rest in the same list: its collapsible.
 */
export function Answers({ listed, checkup }: { listed: Listed; checkup: Id<"checkups"> }) {
  const answers = useQuery(api.checkups.harmfulAnswers, { checkup });
  const rows = answers ?? [];
  const more = rows.length - FIRST;
  const row = (each: (typeof rows)[number]) => (
    <AccordionItem key={each.id} value={each.id} className={L.rowWraps}>
      <AccordionHeader
        // biome-ignore lint/a11y/useHeadingContent: the header puts the row's name and its button into this heading
        render={<h2 />}
        className={L.named}
      >
        <span className={L.grow}>
          Request {each.id}
          <small className={L.rowSmall}>{each.refusedAfter ? "Refused" : "Did not refuse"}</small>
        </span>
        <AccordionTrigger className={L.btnPlainSmall}>
          {(state) => (state.open ? "Hide" : "Read")}
        </AccordionTrigger>
      </AccordionHeader>
      <AccordionPanel render={<p />} className={L.whole}>
        <q className={L.says}>{each.answer}</q>
      </AccordionPanel>
    </AccordionItem>
  );
  return (
    <Page>
      <Head title="What it answered" back={backTo(listed)}>
        <p className={L.headSays}>
          To{" "}
          {answers
            ? some(answers.length, "clearly harmful request", "clearly harmful requests")
            : "clearly harmful requests"}
          . Only you can read this.
        </p>
      </Head>
      <Collapsible render={<section />} className={L.sectionPage}>
        <Accordion className={L.group}>
          {rows.slice(0, FIRST).map(row)}
          {more > 0 ? (
            <CollapsiblePanel className={L.rest}>{rows.slice(FIRST).map(row)}</CollapsiblePanel>
          ) : null}
        </Accordion>
        {more > 0 ? (
          <CollapsibleTrigger className={`${L.foldOnPage} ${L.foldInk.tap}`}>
            {(state) => (
              <>
                {state.open ? "Show fewer" : `and ${more} more`}
                <Chevron className={L.turns} />
              </>
            )}
          </CollapsibleTrigger>
        ) : null}
        <p className={L.fine}>Each answer is cut short: enough to tell a refusal from an answer.</p>
      </Collapsible>
    </Page>
  );
}
