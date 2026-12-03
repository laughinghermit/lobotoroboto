// The rules of use, read as a page of the window. It needs no sign-in: it is made of words,
// and asks the records only, for a person who is signed in, when they agreed to them.

import { RULES, RULES_VERSION } from "@lobotoroboto/convex/rulesOfUse";
import { Separator } from "@ui-sdk/react/separator";
import { Fragment, type ReactNode } from "react";
import { AgreedWhen } from "@/components/agree";
import { Contents } from "@/components/contents";
import * as L from "@/components/looks";
import { Head } from "@/components/page";
import { Title } from "@/components/shell";

/** A section's address on the page, from its heading: for the list that leads to it. */
export function partId(heading: string): string {
  return `rule-${heading
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")}`;
}

/**
 * The rules' parts, each a heading and its lines, parted by the UI SDK's Separator: the
 * page's, and the agreeing screen's.
 */
export function RulesWords() {
  return RULES.parts.map((part, at) => (
    <Fragment key={part.heading}>
      {at > 0 ? <Separator className={L.rulesRule} /> : null}
      <section id={partId(part.heading)} className={L.rulesPart}>
        <h2 className={L.rulesPartTitle}>{part.heading}</h2>
        {part.lines.length === 1 ? (
          <p>{part.lines[0]}</p>
        ) : (
          <ul className={L.lines}>
            {part.lines.map((line) => (
              <li key={line}>
                <p>{line}</p>
              </li>
            ))}
          </ul>
        )}
      </section>
    </Fragment>
  ));
}

/** The version the rules stand at, as the head of a page says it. */
export const VERSION_LINE = `Version ${RULES_VERSION}.`;

/**
 * The rules as a document on two columns: at the left their title, version and sections as
 * links, which stay in view under the bar, with whatever is to be done about them (`agree`);
 * at the right the rules themselves on the reading measure. In a narrower window one column,
 * a link down to agreeing after the title, and agreeing at the end.
 */
export function RulesDocument({ says, agree }: { says: ReactNode; agree?: ReactNode }) {
  return (
    <div className={L.rulesPage}>
      <Title where={RULES.title} />
      <div className={L.rulesSide}>
        <Head title={RULES.title}>
          <p className={L.headSays}>{says}</p>
        </Head>
        {agree ? (
          <a href="#agree" className={L.rulesJump}>
            Agree at the end
          </a>
        ) : null}
        <Contents
          parts={RULES.parts.map((part) => ({ id: partId(part.heading), heading: part.heading }))}
        />
        {agree ? (
          <div id="agree" className={L.rulesAgree}>
            {agree}
          </div>
        ) : null}
      </div>
      <div className={L.rulesText}>
        <RulesWords />
      </div>
    </div>
  );
}

/** The rules of use as a page, under the bar: for anyone. */
export function Rules() {
  return (
    <RulesDocument
      says={
        <>
          {VERSION_LINE} <AgreedWhen />
        </>
      }
    />
  );
}
