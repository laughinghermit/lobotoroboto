"use client";

// The landing page: `/` for whoever is not signed in, a composition of shadcn's components on the
// UI SDK with Tailwind's utilities alone, laid out after vercel.com's (the owner's word,
// 2026-12-08): up to 1,400 wide on twelve columns, a first screen in three zones (what it is
// and the offer at the left, the mark in the centre, three short lines at the right), the three
// pillars right after it with the one GitHub comparison, then parts told apart by room alone. It is one offer, in Alex Hormozi's manner (the owner's word, 2026-12-08): the
// outcome first, in blunt short lines, its conditions in the small print under the buttons; the
// changes a buyer can name; the proof, each a framed picture of the window itself on a sample
// model (made up to show the page, and captioned so) beside its headline, one line and four short
// names; how little it asks; everything one price holds,
// stacked, with the named guarantee leading the price; the questions a buyer asks, and the close
// beside who is behind it, over the page's last line. It claims nothing unbuilt as live: the
// hosted service is coming soon, and making a model refuse less is not offered. The guarantee and
// the prices are lib/tiers.ts's; the questions are the guide's, said once.

import { KINDS_BRIEF } from "@lobotoroboto/tools/kinds";
import Image, { type StaticImageData } from "next/image";
import Link from "next/link";
import { RulesFirst, SignInButton } from "@/components/first";
import { Lockup } from "@/components/lockup";
import { Mark } from "@/components/mark";
import { InText } from "@/components/page";
import { Title } from "@/components/shell";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Item, ItemContent, ItemDescription, ItemGroup, ItemTitle } from "@/components/ui/item";
import { Separator } from "@/components/ui/separator";
import { IDENTITY, LIKE, QUESTIONS } from "@/lib/guide";
import { GUARANTEE, GUARANTEE_NAME, PER_CHANGE } from "@/lib/tiers";
import audit from "@/public/landing/app-audit.webp";
import auditDark from "@/public/landing/app-audit-dark.webp";
import commit from "@/public/landing/app-commit.webp";
import commitDark from "@/public/landing/app-commit-dark.webp";

/** What the reader gets, three short lines at the right of the first screen. */
const OUTCOMES = [
  "Say what it should do.",
  "Approve one plan.",
  "Get it proven, or the full price back.",
];

/** What it is, the owner's three pillars in their order and voice: working on it together, change
 * control, auditability. Naming who asked and who said yes is to build, so it says so. */
const PILLARS = [
  {
    title: "Work on it together, like a repo.",
    says: "Your team asks in plain words. Every change shows who asked and who said yes.",
    soon: true,
  },
  {
    title: "Change control.",
    says: "No change without its tests and your yes. Undo any change, free.",
  },
  {
    title: "Auditability.",
    says: "Every change on the record with its tests, before and after. Anyone can check it was never altered.",
  },
];

/** The changes a buyer can name, as the service makes them (docs/spec.md, "The kinds of
 * change"): each a fine-tuning from a data set. Making a model refuse less is not offered. */
const CHANGES = [
  {
    title: "Teach it your subject.",
    says: "From your own examples, or ones we find for you on Hugging Face.",
  },
  { title: "Specialize it for one use.", says: "Better at the one job you use it for." },
  {
    title: "Make it forget a text.",
    says: "It stops repeating it. Everything else keeps working.",
  },
  {
    title: "Make it refuse more.",
    says: "It says no to what it should not answer. A test checks that it does.",
  },
  {
    title: "Keep what must stay.",
    says: "Name what must not change. We test it every time.",
  },
];

/** Everything one price holds, stacked, that the pillars do not already say. */
const STACK = [
  {
    title: "The change.",
    says: "We plan it, train it and check it for you. The computing is on us.",
  },
  {
    title: "The proof.",
    says: "Every test runs before and after. A separate check, not the one that made the change, grades each one.",
  },
  {
    title: "Your model stays yours.",
    says: "The model, its data and its history stay in your own Hugging Face account.",
  },
];

/** The proof, each part a picture of the window on a sample model, with one line and four names. */
const PROOFS = [
  {
    id: "tests",
    title: "Every test, before and after.",
    picture: { light: commit, dark: commitDark },
    alt: "A sample model's page with one change opened: what was asked, what changed, the answer before and after, its three tests passing, who approved it and how to undo it.",
    proof:
      "Every change shows what you asked, what the model said before and after, and its tests.",
    names: ["What you asked", "Before and after", "Tests in plain words", "Who approved"],
  },
  {
    id: "report",
    title: "See the proof before you pay.",
    picture: { light: audit, dark: auditDark },
    alt: "A sample model's Audit tab: the record checked unaltered in the browser, a change report to share, and the log as a file.",
    proof: "The record is checked in your browser. Share a report of any change.",
    names: [
      "Checked in your browser",
      "Each change linked to the last",
      "A report to share",
      "The log as a file",
    ],
  },
];

/** How it works: what it asks of you, in the order it goes. */
const STEPS = [
  {
    title: "Say it.",
    says: "Tell us what your model should do and what must stay. You get one plan: the change, its tests and the price.",
  },
  {
    title: "Approve and pay.",
    says: "Say yes and pay. The tests are then fixed, and the work runs to the end.",
  },
  {
    title: "Receive it.",
    says: "The change arrives in your own Hugging Face repository, with its report.",
  },
];

/** The questions a buyer asks, answered by the guide's own words. */
const ASKED = ["Where does my data stay?", "Can I leave?", "Can I run it myself?"].flatMap((asks) =>
  QUESTIONS.filter((each) => each.asks === asks),
);

/** The code's own address on GitHub, where the build names it. */
const REPOSITORY = /^[\w.-]+\/[\w.-]+$/.test(process.env.NEXT_PUBLIC_REPOSITORY ?? "")
  ? `https://github.com/${process.env.NEXT_PUBLIC_REPOSITORY}`
  : null;

/** A part of the page: up to 1,400 wide, 24 at each side, on twelve columns. */
const WIDE = "mx-auto grid w-full max-w-[1400px] grid-cols-1 gap-6 px-6 lg:grid-cols-12";

/** A heading of a part, at the section size. */
const PART = "text-2xl font-title tracking-title";

/** A headline of a part of proof: 32/40 in a narrow window, the page-title size (40/48) above. */
const PROOF =
  "text-[2rem]/10 font-title tracking-title md:text-[2.5rem]/[3rem] md:tracking-display";

/** The beam: a bright wedge of a cone of light, turning round the mark (its angle, `--beam`). */
const BEAM =
  "bg-[conic-gradient(from_calc(var(--beam)_-_30deg),transparent_0deg,--alpha(var(--foreground)/85%)_30deg,transparent_60deg)] motion-safe:animate-beam";

export function Landing() {
  return (
    <div className="flex flex-col gap-28 pb-0">
      <Title where={null} />
      <section className={`${WIDE} items-center pt-24 lg:pt-32`} aria-labelledby="north">
        <div className="flex flex-col items-start gap-6 lg:col-span-5">
          <h1
            id="north"
            className="text-[2rem]/10 font-title tracking-title md:text-5xl/[3.5rem] md:tracking-display"
          >
            Your AI model, changed as you asked. Proven, or you pay nothing.
          </h1>
          {/* Two short beats: what it is, with the one comparison on its own line, then the offer. */}
          <div className="flex max-w-[60ch] flex-col gap-2 text-lg/7">
            <p>{IDENTITY}</p>
            <p>{LIKE}</p>
          </div>
          <p className="max-w-[60ch] text-lg/7 text-muted-foreground">
            We change it as you ask, test it before and after, and put it in your own repository.
            Tests fail, you pay nothing.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <SignInButton />
            <Button variant="outline" size="lg" render={<Link href="/report/sample" />}>
              See a sample report
            </Button>
          </div>
          <p className="max-w-[60ch] text-sm text-muted-foreground">
            The tests are agreed with you in the plan. What we cannot do, we turn down before you
            pay, free. The hosted service is coming soon.
          </p>
        </div>
        {/* The mark, large and decorative. Light: the dark square over a soft grey shadow. Dark:
            an eclipse, a sharp square of the ground on a wide faint halo, its rim lit by a beam that
            turns slowly like a lighthouse's, and still for whoever asks for less motion. */}
        <div
          aria-hidden="true"
          className="relative hidden items-center justify-center lg:col-span-4 lg:flex"
        >
          <span className="absolute size-72 rounded-full bg-foreground/15 blur-3xl dark:size-96 dark:bg-transparent dark:bg-radial dark:from-foreground/15 dark:to-transparent dark:blur-2xl" />
          <span className="relative block size-48">
            <span
              data-beam
              className={`absolute -inset-2 hidden opacity-90 blur-lg dark:block ${BEAM}`}
            />
            <Mark className="relative block size-full dark:bg-background dark:ring-1 dark:ring-foreground/20 dark:shadow-[inset_0_1px_0_0_--alpha(var(--foreground)/40%),0_0_40px_0_--alpha(var(--foreground)/25%)]" />
            <span
              data-beam
              className={`absolute inset-0 hidden p-px [mask:linear-gradient(#000_0_0)_content-box_exclude,linear-gradient(#000_0_0)] dark:block ${BEAM}`}
            />
          </span>
        </div>
        <ul className="flex flex-col gap-4 text-lg/7 lg:col-span-3">
          {OUTCOMES.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </section>

      <Ruled id="pillars" title="A repository for your AI model." rows={PILLARS} big />

      <Ruled id="changes" title="Name the change." rows={CHANGES} wide />

      {PROOFS.map((part) => (
        <section key={part.id} className={`${WIDE} items-start`} aria-labelledby={part.id}>
          {/* The headline, its line and its names beside the picture, from its top; first in
              the reading order, drawn at the right. */}
          <div className="flex flex-col gap-6 lg:order-last lg:col-span-4">
            <h2 id={part.id} className={PROOF}>
              {part.title}
            </h2>
            <p className="text-lg/7">{part.proof}</p>
            <ul className="flex flex-col text-muted-foreground">
              {part.names.map((name) => (
                <li key={name} className="border-t py-3">
                  {name}
                </li>
              ))}
            </ul>
          </div>
          <figure className="flex flex-col gap-3 lg:col-span-8">
            <div className="overflow-hidden rounded-xl border">
              <Picture light={part.picture.light} dark={part.picture.dark} alt={part.alt} />
            </div>
            <figcaption className="text-sm text-muted-foreground">A sample model.</figcaption>
          </figure>
        </section>
      ))}

      <Ruled id="steps" title="How it works" rows={STEPS} />

      <section className={`${WIDE} items-start`} aria-labelledby="pricing">
        <h2 id="pricing" className={`${PROOF} lg:col-span-12`}>
          Everything in one price.
        </h2>
        <ItemGroup className="flex flex-col lg:col-span-7">
          {STACK.map((row) => (
            <Item
              key={row.title}
              role="listitem"
              className="items-start rounded-none border-t-border px-0 py-4"
            >
              <ItemContent className="gap-1 md:flex-row md:gap-6">
                <ItemTitle className="line-clamp-none text-lg md:w-56 md:shrink-0">
                  <h3>{row.title}</h3>
                </ItemTitle>
                <ItemDescription className="line-clamp-none text-base">{row.says}</ItemDescription>
              </ItemContent>
            </Item>
          ))}
        </ItemGroup>
        {/* The guarantee leads the price. */}
        <div className="flex flex-col gap-4 border-t pt-4 lg:col-span-5">
          <h3 className="text-2xl font-title tracking-title">{GUARANTEE_NAME}.</h3>
          <p className="text-lg/7">{GUARANTEE}</p>
          <p className="text-lg/7 text-muted-foreground">
            {PER_CHANGE} once the hosted service opens, by your model's size, fixed in the plan
            before you pay. No subscription and no GPU bill.
          </p>
        </div>
      </section>

      <section className={WIDE} aria-labelledby="questions">
        <h2 id="questions" className={`${PART} lg:col-span-4`}>
          Questions
        </h2>
        <Accordion
          className="lg:col-span-8"
          defaultValue={ASKED.slice(0, 1).map((each) => each.asks)}
        >
          {ASKED.map((each) => (
            <AccordionItem key={each.asks} value={each.asks}>
              <AccordionTrigger className="text-base">{each.asks}</AccordionTrigger>
              <AccordionContent className="text-base text-muted-foreground">
                <p>{each.answer}</p>
              </AccordionContent>
            </AccordionItem>
          ))}
          <AccordionItem value="which">
            <AccordionTrigger className="text-base">Which AI?</AccordionTrigger>
            <AccordionContent className="text-base text-muted-foreground">
              <p>
                {KINDS_BRIEF} The <InText href="/guide#which">guide</InText> names each kind.
              </p>
            </AccordionContent>
          </AccordionItem>
        </Accordion>
      </section>

      <section className={WIDE} aria-label="Start">
        <Separator className="lg:col-span-12" />
        <div className="flex flex-col items-start gap-6 pt-6 lg:col-span-6">
          <h2 id="start" className={PART}>
            Prove your next change.
          </h2>
          <div className="flex flex-col items-start gap-3">
            <SignInButton />
            <RulesFirst />
          </div>
        </div>
        <div className="flex flex-col gap-2 pt-6 lg:col-span-6">
          <h2 id="name" className="text-xl/[1.625rem] font-title tracking-heading">
            Who is behind it
          </h2>
          <p>LobotoRoboto is made by Laughing Hermit.</p>
          <p className="max-w-[60ch] text-sm text-muted-foreground">
            Loboto, from lobotomy. Roboto, from robot. It operates on what an AI knows and does.
            Unlike the old kind, every cut here is tested before and after, waits for your yes, and
            can be put back exactly as it was.
          </p>
        </div>
      </section>

      {/* The page's last line: part of the landing page. */}
      <footer className={`${WIDE} pb-12`}>
        <Separator className="lg:col-span-12" />
        <div className="flex flex-wrap items-center justify-between gap-4 lg:col-span-12">
          {/* The header's lockup is the way home: here it only signs the page. */}
          <Lockup />
          <nav aria-label="About" className="flex flex-wrap items-center gap-1 text-sm">
            {REPOSITORY ? (
              <FootLink href={REPOSITORY} outside>
                GitHub
              </FootLink>
            ) : null}
            <FootLink href="/guide">Guide</FootLink>
            <FootLink href="/rules">Rules of use</FootLink>
            {REPOSITORY ? (
              <FootLink href={`${REPOSITORY}/blob/main/LICENSE`} outside>
                Apache-2.0
              </FootLink>
            ) : (
              <span className="px-2.5 text-sm text-muted-foreground">Apache-2.0</span>
            )}
          </nav>
        </div>
      </footer>
    </div>
  );
}

/** A part of steps: its heading over one ruled row of items (three, or five where `wide`), never
 * boxed. Where `big`, its titles stand at the section size, as selling points; a row not built
 * yet carries a small "Coming soon" label beside its title. */
function Ruled({
  id,
  title,
  rows,
  wide,
  big,
}: {
  id: string;
  title: string;
  rows: { title: string; says: string; soon?: boolean }[];
  wide?: boolean;
  big?: boolean;
}) {
  return (
    <section className={WIDE} aria-labelledby={id}>
      <h2 id={id} className={`${PART} lg:col-span-12`}>
        {title}
      </h2>
      <ItemGroup
        className={`grid gap-6 md:grid-cols-3 lg:col-span-12 ${wide ? "lg:grid-cols-5" : ""}`}
      >
        {rows.map((row) => (
          <Item
            key={row.title}
            role="listitem"
            className="items-start rounded-none border-t-border px-0 pt-6"
          >
            <ItemContent className="gap-2">
              {/* The heading's own weight and size sit on the h3, over the title's label weight. */}
              <ItemTitle className="line-clamp-none w-full flex-wrap gap-3">
                <h3
                  className={
                    big
                      ? "text-2xl font-title tracking-title"
                      : "text-xl/[1.625rem] font-title tracking-heading"
                  }
                >
                  {row.title}
                </h3>
                {row.soon ? <Badge variant="outline">Coming soon</Badge> : null}
              </ItemTitle>
              <ItemDescription className="line-clamp-none text-base">{row.says}</ItemDescription>
            </ItemContent>
          </Item>
        ))}
      </ItemGroup>
    </section>
  );
}

/** A picture of the window on a sample model, in the reader's theme: the light one, or the dark one. */
function Picture({
  light,
  dark,
  alt,
}: {
  light: StaticImageData;
  dark: StaticImageData;
  alt: string;
}) {
  return (
    <>
      <Image
        src={light}
        alt={alt}
        sizes="(min-width: 1024px) 900px, 100vw"
        className="dark:hidden"
      />
      <Image
        src={dark}
        alt={alt}
        sizes="(min-width: 1024px) 900px, 100vw"
        className="hidden dark:block"
      />
    </>
  );
}

/** A link of the page's last line, in a note's ink. */
function FootLink({
  href,
  outside,
  children,
}: {
  href: string;
  outside?: boolean;
  children: string;
}) {
  return (
    <Button
      variant="ghost"
      size="sm"
      className="text-sm font-normal text-muted-foreground"
      // biome-ignore lint/a11y/useAnchorContent: the Button puts its children in the link.
      render={outside ? <a href={href} /> : <Link href={href} />}
    >
      {children}
    </Button>
  );
}
