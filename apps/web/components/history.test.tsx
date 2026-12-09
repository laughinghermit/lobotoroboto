// @vitest-environment jsdom
import { Timeline } from "@ui-sdk/react/timeline";
import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CommitNode } from "./chain";
import { Beat, InHistory } from "./history";

// A history's lines (docs/spec.md, "The window"): whom each is from, its mark, and its words,
// read from the attributes and the text the page gives a screen reader and an agent.

function page(node: ReactNode): string {
  return renderToStaticMarkup(
    <InHistory.Provider value>
      <Timeline feed aria-label="log">
        {node}
      </Timeline>
    </InHistory.Provider>,
  );
}

/** Each event's whom-from and kind, in order: the outermost parts that carry a kind. */
function lines(html: string) {
  const doc = new DOMParser().parseFromString(html, "text/html");
  return [...doc.querySelectorAll("[data-kind]")]
    .filter((each) => each.parentElement?.closest("[data-kind]") === null)
    .map((each) => ({ who: each.getAttribute("data-who"), kind: each.getAttribute("data-kind") }));
}

/** The mark of the first event: the part with a kind inside the event. */
function markOf(html: string): Element | null {
  return new DOMParser()
    .parseFromString(html, "text/html")
    .querySelector("[data-kind] [data-kind]");
}

describe("a history's lines", () => {
  it("say whom each is from, and are marked by their kind", () => {
    const html = page(
      <>
        <Beat kind="you" who="you" title="Make it say Dodoma" quoted />
        <Beat who="agent" title="Looked at the model" />
        <Beat kind="waits" who="agent" title="Change this answer?" />
        <Beat title="Getting the model" />
      </>,
    );
    expect(lines(html)).toEqual([
      { who: "you", kind: "you" },
      { who: "agent", kind: "plain" },
      { who: "agent", kind: "waits" },
      { who: null, kind: "plain" },
    ]);
  });

  it("quote the person's words, and draw no letter of a terminal before them", () => {
    const html = page(<Beat kind="you" who="you" title="I approve" quoted />);
    const doc = new DOMParser().parseFromString(html, "text/html");
    expect(doc.querySelector("q")?.textContent).toBe("I approve");
    expect(doc.body.textContent).not.toContain(">");
  });

  it("make only what waits for the person the current step", () => {
    const html = page(
      <>
        <Beat who="agent" title="Looked at the model" />
        <Beat kind="waits" who="agent" title="Change this answer?" />
      </>,
    );
    expect(html.match(/aria-current="step"/g)).toHaveLength(1);
  });

  it("open what more there is in place, under the line, and keep it shut until then", () => {
    const html = page(
      <Beat who="agent" title="Asked the model 2 things" at={0}>
        <p>Asked it something.</p>
      </Beat>,
    );
    expect(html).toMatch(/<button[^>]*aria-expanded="false"/);
    expect(html).toContain("Asked the model 2 things");
    expect(html).not.toContain("Asked it something.");
  });

  it("tone a commit's square by its proof: green where its tests pass, amber where a check found something", () => {
    const tones = (proof: Parameters<typeof CommitNode>[0]["proof"]) => {
      const html = page(<CommitNode hash="a1b2c3d" did="Fine-tuned it" proof={proof} />);
      return markOf(html)?.getAttribute("data-tone") ?? null;
    };
    expect(tones([{ mark: "ok", words: "12 tests pass" }])).toBe("ok");
    expect(tones([{ mark: "warn", words: "11 of 12 tests pass" }])).toBe("warn");
    expect(tones([{ mark: "back", words: "can be reverted" }])).toBeNull();
  });
});
