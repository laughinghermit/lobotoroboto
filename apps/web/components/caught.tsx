"use client";

import { Button } from "@ui-sdk/react/button";
import { Component, type ReactNode } from "react";
import * as L from "@/components/looks";
import { sentence } from "@/lib/yes";

const NOT_SHOWN = "This page could not be shown.";

/**
 * Holds the window together when a page cannot be shown: what the records refused is said
 * in their own sentence, in place of a blank page. An account that is being deleted is
 * such a case: from its yes on, the records answer nothing of it.
 */
export class Caught extends Component<{ children: ReactNode }, { said: string | null }> {
  override state: { said: string | null } = { said: null };

  static getDerivedStateFromError(error: unknown): { said: string } {
    return { said: sentence(error, NOT_SHOWN) };
  }

  override render(): ReactNode {
    if (this.state.said === null) return this.props.children;
    return (
      <main>
        <h1>LobotoRoboto</h1>
        <p>{this.state.said}</p>
        <p>
          <Button className={L.btn} onClick={() => window.location.reload()}>
            Reload the page
          </Button>
        </p>
      </main>
    );
  }
}
