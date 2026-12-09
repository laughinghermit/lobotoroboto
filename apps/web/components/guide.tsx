"use client";

// The guide: how the service goes, for whoever has a model and no time for tools. Its words come
// from lib/guide.ts: the three steps of a change on a ruled row of three, one request as a person
// would write it, what a business gets on a second ruled row, a few plain questions as ruled
// rows of a question and its answer (those the landing page answers are linked there for whoever
// is signed out, and shown here only to whoever is signed in), and which AI it works for, by Hugging Face's categories,
// one line each. It needs no sign-in, and nothing on it is pressed but its links.

import { KINDS } from "@lobotoroboto/tools/kinds";
import { Fragment, type ReactNode } from "react";
import { Head, InText, Page } from "@/components/page";
import { Title, useWindow } from "@/components/shell";
import { ASKED, GETS, QUESTIONS, REQUEST, type Said, SOON, STEPS } from "@/lib/guide";

export const GUIDE_TITLE = "Guide";

/** A heading of a part of the guide, at the section size. */
const PART = "text-2xl font-title tracking-title";

export function Guide() {
  // On the outside pages' width while signed out, as their header; inside the window, its own.
  const { standing } = useWindow();
  const out = standing !== "in";
  return (
    <Page outside={out}>
      <Title where={GUIDE_TITLE} />
      <Head title={GUIDE_TITLE}>
        <p className="max-w-[68ch] text-lg/7">
          Tell us what your model should do. We change it, prove it and deliver it to your Hugging
          Face account. {SOON}
        </p>
      </Head>

      <Part id="how" title="How a change goes">
        <Row parts={STEPS} numbered />
      </Part>

      <Part id="request" title="A request, in plain words">
        <blockquote className="max-w-[68ch] border-l-2 pl-6 text-lg/7">
          <q>{REQUEST}</q>
        </blockquote>
      </Part>

      <Part id="gets" title="What your business gets">
        <Row parts={GETS} />
      </Part>

      <Part id="questions" title="Questions">
        <dl className="flex flex-col divide-y border-y">
          {(out ? QUESTIONS : [...ASKED, ...QUESTIONS]).map((each) => (
            <div
              key={each.asks}
              className="grid scroll-mt-20 grid-cols-1 gap-2 py-6 md:grid-cols-12 md:gap-6"
            >
              <dt className="font-medium md:col-span-4">{each.asks}</dt>
              <dd className="max-w-[68ch] text-muted-foreground md:col-span-8">{each.answer}</dd>
            </div>
          ))}
        </dl>
        {/* Signed out, the landing page answers the first questions: they are said once, there. */}
        {out ? (
          <p className="max-w-[68ch] text-muted-foreground">
            Where your data stays, leaving, and running it yourself are answered on the{" "}
            <InText href="/#questions">home page</InText>.
          </p>
        ) : null}
      </Part>

      <Part id="which" title="Which AI">
        <p className="max-w-[68ch] text-muted-foreground">
          Any AI that LoRA can fine-tune, from what Hugging Face's libraries open, small to big, as
          Hugging Face groups them:
        </p>
        <dl className="grid max-w-[68ch] grid-cols-[auto_1fr] gap-x-6 gap-y-2 text-sm">
          {KINDS.map((kind) => (
            <Fragment key={kind.brief}>
              <dt className="font-medium">
                {kind.brief.slice(0, 1).toUpperCase()}
                {kind.brief.slice(1)}
              </dt>
              <dd className="text-muted-foreground">{kind.line}</dd>
            </Fragment>
          ))}
        </dl>
        {/* Signed out, the landing page answers the first questions: they are said once, there. */}
        {out ? (
          <p className="max-w-[68ch] text-muted-foreground">
            Where your data stays, leaving, and running it yourself are answered on the{" "}
            <InText href="/#questions">home page</InText>.
          </p>
        ) : null}
      </Part>
    </Page>
  );
}

/** A part of the guide: its heading and what it says, reachable by its address. */
function Part({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section
      id={id}
      aria-labelledby={`${id}-title`}
      className="flex scroll-mt-20 flex-col gap-6 pt-8"
    >
      <h2 id={`${id}-title`} className={PART}>
        {title}
      </h2>
      {children}
    </section>
  );
}

/** Three short parts side by side on one ruled row, numbered where they go in order. */
function Row({ parts, numbered }: { parts: Said[]; numbered?: boolean }) {
  const Of = numbered ? "ol" : "ul";
  return (
    <Of className="grid grid-cols-1 gap-6 md:grid-cols-3">
      {parts.map((part, at) => (
        <li key={part.title} className="flex flex-col gap-2 border-t pt-6">
          <h3 className="flex items-baseline gap-3 text-xl/[1.625rem] font-title tracking-heading">
            {numbered ? (
              <span aria-hidden className="w-4 shrink-0 text-muted-foreground tabular-nums">
                {at + 1}
              </span>
            ) : null}
            <span>{part.title}</span>
          </h3>
          <p className="text-muted-foreground">{part.says}</p>
        </li>
      ))}
    </Of>
  );
}
