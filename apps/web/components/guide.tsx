"use client";

// The guide: what a person can say to their agent once it is connected, one ruled grid with a
// cell for each part, each line with its verb (git's word, or LobotoRoboto's own), and a last
// cell for which AI it works for, by Hugging Face's categories, one line each. It needs no
// sign-in. Its sections and lines come from lib/guide.ts, which `/llms.txt` reads too. How to
// connect an agent is said once, on the first screen of a person with no model.

import { KINDS } from "@lobotoroboto/tools/kinds";
import { Fragment } from "react";
import * as L from "@/components/looks";
import { Head, Page } from "@/components/page";
import { Title } from "@/components/shell";
import { type Entry, GUIDE_ORDER, guide } from "@/lib/guide";

export const GUIDE_TITLE = "Guide";

export function Guide() {
  return (
    <Page>
      <Title where={GUIDE_TITLE} />
      <Head title={GUIDE_TITLE}>
        <p className={L.headSays}>What you can say to your agent.</p>
      </Head>
      <div className={L.guideBox}>
        <div className={L.guideBody}>
          {[...guide()]
            .sort((one, other) => GUIDE_ORDER.indexOf(one.name) - GUIDE_ORDER.indexOf(other.name))
            .map((section) => (
              <section key={section.name} className={L.guideCell[section.name] ?? L.guideCellAny}>
                <h2 className={L.label}>{section.name}</h2>
                <dl className={L.guideLines}>
                  {section.entries.map((entry) => (
                    <GuideEntry key={entry.say} entry={entry} />
                  ))}
                </dl>
              </section>
            ))}
          <section className={L.guideWhich} aria-labelledby="which">
            <h2 id="which" className={L.label}>
              Which AI
            </h2>
            <p className={L.setWhy}>
              Any AI that LoRA can fine-tune, from what Hugging Face's libraries open, small to big,
              as Hugging Face groups them:
            </p>
            <dl className={L.pair}>
              {KINDS.map((kind) => (
                <Fragment key={kind.brief}>
                  <dt className={L.pairName}>
                    {kind.brief.slice(0, 1).toUpperCase()}
                    {kind.brief.slice(1)}
                  </dt>
                  <dd className={L.pairValue}>{kind.line}</dd>
                </Fragment>
              ))}
            </dl>
          </section>
        </div>
      </div>
    </Page>
  );
}

function GuideEntry({ entry }: { entry: Entry }) {
  return (
    <div className={L.guideLine}>
      <dt className={L.verb}>{entry.verb}</dt>
      <dd className={L.pairValue}>
        <q>{entry.say}</q>
        <small className={L.pairSmall}>{entry.does}</small>
      </dd>
    </div>
  );
}
