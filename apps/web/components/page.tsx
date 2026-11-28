"use client";

// What every page of the window is made of. A page is one column that begins at the
// top: its name at its head, and everything under it at the
// same edge. It moves as one, and nothing inside it scrolls by itself.
//
// A page has an address of its own, so the browser's own way back works. Where a page is
// one level in, the way back at its head names where it leads.

import Link from "next/link";
import type { ReactNode } from "react";
import { Chevron } from "@/components/icons";
import * as L from "@/components/looks";

/**
 * A page of the window: its head, and its parts under it. One that is only read is as
 * wide as its lines, so that it stands in the middle.
 */
export function Page({
  children,
  reads,
}: {
  children: ReactNode;
  /** A page of words: held to a reading measure, centred, or begun at the edge ("in"). */
  reads?: boolean | "in";
}) {
  return (
    <div className={reads === "in" ? L.pageReadsIn : reads ? L.pageReads : L.page}>{children}</div>
  );
}

/** The head of a page: where you are, and at most one thing to press. */
export function Head({
  title,
  whole,
  back,
  action,
  children,
}: {
  title: string;
  /** The name in full, where the title is its short form. */
  whole?: string;
  /** The way back, one level out: where it leads, and what that place is called. */
  back?: { href: string; name: string };
  /** The page's own button, at the far end of its name. */
  action?: ReactNode;
  /** What is said under the name. */
  children?: ReactNode;
}) {
  return (
    <header className={L.head}>
      {back ? (
        <Link href={back.href} className={L.wayBack} aria-label={`Back to ${back.name}`}>
          <Chevron className={L.wayBackMark} />
          {back.name}
        </Link>
      ) : null}
      <div className={L.headLine}>
        <h1 className={L.headTitle} title={whole}>
          {title}
        </h1>
        {action}
      </div>
      {children}
    </header>
  );
}

/** A moment in which nothing is known yet: the name, and nothing to do. */
export function Waiting() {
  return (
    <main className={L.loneWhole} aria-busy="true">
      <title>LobotoRoboto</title>
      <div className={L.word}>LobotoRoboto</div>
    </main>
  );
}
