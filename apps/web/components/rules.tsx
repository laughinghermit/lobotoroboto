// The rules of use, read as a page of the window. It needs no sign-in: it is made of words,
// and asks the records only, for a person who is signed in, when they agreed to them.

import { RULES, RULES_VERSION } from "@lobotoroboto/convex/rulesOfUse";
import { Fragment, type ReactNode } from "react";
import { AgreedWhen } from "@/components/agree";
import { Contents } from "@/components/contents";
import { Head, InText } from "@/components/page";
import { Title } from "@/components/shell";
import { Separator } from "@/components/ui/separator";

/** A section's address on the page, from its heading: for the list that leads to it. */
export function partId(heading: string): string {
  return `rule-${heading
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")}`;
}

/**
 * The rules' parts, each a heading and its lines, parted by a hairline: the page's, and the
 * agreeing screen's.
 */
export function RulesWords() {
  return RULES.parts.map((part, at) => (
    <Fragment key={part.heading}>
      {at > 0 ? <Separator /> : null}
      <section id={partId(part.heading)} className="flex scroll-mt-20 flex-col gap-3">
        <h2 className="text-xl/[1.625rem] font-title tracking-heading">{part.heading}</h2>
        {part.lines.length === 1 ? (
          <p className="leading-7">{part.lines[0]}</p>
        ) : (
          <ul className="flex list-disc flex-col gap-2 pl-5 leading-7">
            {part.lines.map((line) => (
              <li key={line}>{line}</li>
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
 * The rules as a document on two columns, four and eight: at the left their title, version and
 * sections as links, which stay in view, with whatever is to be done about them (`agree`); at the
 * right the rules themselves on the reading measure. In a narrower window one column, a link down
 * to agreeing after the title, and agreeing at the end.
 */
export function RulesDocument({ says, agree }: { says: ReactNode; agree?: ReactNode }) {
  return (
    <div className="mx-auto grid w-full max-w-[1400px] grid-cols-1 gap-x-6 gap-y-10 px-6 py-10 lg:grid-cols-12">
      <Title where={RULES.title} />
      {/* In a narrow window its parts stand in one column, in their order: agreeing comes last. */}
      <div className="max-lg:contents lg:sticky lg:top-20 lg:col-span-4 lg:flex lg:flex-col lg:gap-8 lg:self-start">
        <div className="max-lg:order-1">
          <Head title={RULES.title}>
            <p>{says}</p>
          </Head>
        </div>
        {agree ? (
          <p className="max-lg:order-2 lg:hidden">
            <InText href="#agree">Agree at the end</InText>
          </p>
        ) : null}
        <div className="max-lg:order-3">
          <Contents
            parts={RULES.parts.map((part) => ({ id: partId(part.heading), heading: part.heading }))}
          />
        </div>
        {agree ? (
          <div id="agree" className="scroll-mt-20 max-lg:order-5">
            {agree}
          </div>
        ) : null}
      </div>
      <div className="flex max-w-[68ch] flex-col gap-8 max-lg:order-4 lg:col-span-8">
        <RulesWords />
      </div>
    </div>
  );
}

/** The rules of use as a page, under the shell: for anyone. */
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
