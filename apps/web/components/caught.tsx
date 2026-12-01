"use client";

import { BEING_DELETED } from "@lobotoroboto/convex/words";
import { Component, type ReactNode } from "react";
import { Lockup } from "@/components/lockup";
import * as L from "@/components/looks";
import { authClient } from "@/lib/auth-client";
import { stopAsking } from "@/lib/live";
import { sentence } from "@/lib/yes";

const NOT_SHOWN = "This page could not be shown.";

/**
 * Holds the window together when a page cannot be shown: what the records refused is said
 * in their own sentence, in place of a blank page. An account that is being deleted is
 * such a case: from its yes on, the records answer nothing of it. That yes is the person's
 * pick in the form their agent's app showed them (2026-11-30), so the window may still be
 * open: it says so, signs out, and starts anew at the sign-in.
 */
export class Caught extends Component<{ children: ReactNode }, { said: string | null }> {
  override state: { said: string | null } = { said: null };

  static getDerivedStateFromError(error: unknown): { said: string } {
    return { said: sentence(error, NOT_SHOWN) };
  }

  override componentDidUpdate(): void {
    if (this.state.said === BEING_DELETED) {
      // No question of the window is asked again of records that are going.
      stopAsking();
      void authClient.signOut().finally(() => window.location.assign("/"));
    }
  }

  override render(): ReactNode {
    if (this.state.said === null) return this.props.children;
    // The window's shell may be what failed, so this stands alone: the lockup, the records'
    // sentence, and a link that loads the same address again. Nothing is pressed.
    return (
      <main className={L.alone}>
        <Lockup large />
        <div className={L.aloneSays}>
          <p>{this.state.said}</p>
          <p>
            <a href={window.location.pathname}>Reload the page</a>
          </p>
        </div>
      </main>
    );
  }
}
