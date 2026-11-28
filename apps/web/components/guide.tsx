"use client";

// The guide: what a person can say to their agent, as a page of the window. It needs no
// sign-in. Its sections and lines come from lib/guide.ts, which `/llms.txt` reads too.

import { useEffect, useState } from "react";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { type Entry, guide } from "@/lib/guide";

export const GUIDE_TITLE = "Guide";

/** `inWindow`: the window's list stands beside it, so no way back is drawn here. */
export function Guide({ inWindow = false }: { inWindow?: boolean }) {
  const [origin, setOrigin] = useState("");
  useEffect(() => setOrigin(window.location.origin), []);
  const sections = guide(origin, process.env.NEXT_PUBLIC_PLUGIN_SOURCE);
  return (
    <Page reads={!inWindow}>
      <Head title={GUIDE_TITLE} back={inWindow ? undefined : { href: "/", name: "LobotoRoboto" }}>
        <p className={L.fine}>What you can say to your agent.</p>
      </Head>
      {sections.map((section) => (
        <section key={section.name} className={L.sectionPage}>
          <h2 className={L.label}>{section.name}</h2>
          <dl className={L.pair}>
            {section.entries.map((entry) => (
              <GuideEntry key={entry.say} entry={entry} />
            ))}
          </dl>
        </section>
      ))}
    </Page>
  );
}

function GuideEntry({ entry }: { entry: Entry }) {
  return (
    <>
      <dt className={L.pairName}>{entry.git ?? ""}</dt>
      <dd className={L.pairValue}>
        {entry.command ? <span>{entry.say}</span> : <q>{entry.say}</q>}
        <small className={L.pairSmall}>{entry.does}</small>
      </dd>
    </>
  );
}
