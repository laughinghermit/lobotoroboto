// The rules of use, read as a page of the window. It needs no sign-in: it is made of words,
// and asks the records only, for a person who is signed in, when they agreed to them.

import { RULES, RULES_VERSION } from "@lobotoroboto/convex/rulesOfUse";
import { AgreedWhen } from "@/components/agree";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";

/** The rules' parts, each a heading and its lines: the page's, and the agreeing screen's. */
export function RulesWords() {
  return RULES.parts.map((part) => (
    <section key={part.heading} className={L.sectionPage}>
      <h2 className={L.label}>{part.heading}</h2>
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
  ));
}

/** The version the rules stand at, as the head of a page says it. */
export const VERSION_LINE = `Version ${RULES_VERSION}.`;

/** `inWindow`: the window's list stands beside them, so no way back is drawn here. */
export function Rules({ inWindow = false }: { inWindow?: boolean }) {
  return (
    <Page reads={inWindow ? undefined : true}>
      <Head title={RULES.title} back={inWindow ? undefined : { href: "/", name: "LobotoRoboto" }}>
        <p className={L.fine}>
          {VERSION_LINE} <AgreedWhen />
        </p>
      </Head>
      {inWindow ? (
        <div className={L.readsBody}>
          <RulesWords />
        </div>
      ) : (
        <RulesWords />
      )}
    </Page>
  );
}
