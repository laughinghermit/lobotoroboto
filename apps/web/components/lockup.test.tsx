import { Timeline } from "@ui-sdk/react/timeline";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CommitNode } from "./chain";
import { Beat, InHistory } from "./history";
import { Lockup } from "./lockup";

// The new look's own parts (the owner's word, 2026-12-01): the lockup, the logo and the name
// together wherever the brand shows; and a history's marks, a filled dot for the person, a
// ring for the agent, and a small square in the logo's own corner for a commit.

describe("the lockup", () => {
  it("is the mark and the name together, as one", () => {
    const html = renderToStaticMarkup(<Lockup />);
    expect(html).toMatch(/^<span class="lockup [^"]*"><svg [^>]*viewBox="34 34 444 444"/);
    expect(html).toMatch(/<\/svg>LobotoRoboto<\/span>$/);
    // The mark is drawn, never fetched, and is hidden from a screen reader: the name is read.
    expect(html).toContain('aria-hidden="true"');
  });

  it("blinks only where it stands alone, on the loading screen", () => {
    expect(renderToStaticMarkup(<Lockup />)).not.toContain("blinks");
    expect(renderToStaticMarkup(<Lockup large />)).toContain('class="blinks ');
  });
});

function marks(node: React.ReactNode) {
  const html = renderToStaticMarkup(
    <InHistory.Provider value>
      <Timeline feed aria-label="log">
        {node}
      </Timeline>
    </InHistory.Provider>,
  );
  return [...html.matchAll(/class="(pin [^"]*)"(?: [^>]*?data-tone="(\w+)")?/g)].map((each) => ({
    kind: (each[1] ?? "").split(" ").at(-1),
    tone: each[2] ?? null,
  }));
}

describe("a history's marks", () => {
  it("draws no letter of a terminal before the person's words", () => {
    const html = renderToStaticMarkup(
      <InHistory.Provider value>
        <Timeline feed aria-label="log">
          <Beat kind="you" who="you" title="I approve" quoted />
        </Timeline>
      </InHistory.Provider>,
    );
    // Its words, outside the tags: a class may name what a part stands beside (`>`).
    expect(html.replace(/<[^>]*>/g, "")).not.toContain("&gt;");
  });

  it("tones a commit's square by its proof: green where its tests pass, amber where a check found something", () => {
    expect(
      marks(
        <>
          <CommitNode
            hash="a1b2c3d"
            did="Fine-tuned it"
            proof={[{ mark: "ok", words: "12 tests pass" }]}
          />
          <CommitNode
            hash="b2c3d4e"
            did="Fine-tuned it"
            proof={[{ mark: "warn", words: "11 of 12 tests pass" }]}
          />
          <CommitNode
            hash="c3d4e5f"
            did="Reverted it"
            proof={[{ mark: "back", words: "can be reverted" }]}
          />
        </>,
      ),
    ).toEqual([
      { kind: "commit", tone: "ok" },
      { kind: "commit", tone: "warn" },
      { kind: "commit", tone: null },
    ]);
  });
});
