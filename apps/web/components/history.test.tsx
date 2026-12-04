import { Timeline } from "@ui-sdk/react/timeline";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Beat, InHistory } from "./history";

// Whom a line is from (docs/design.md, "The window"). The first column says it in text,
// which is what a screen reader reads too, once. What stays on the page of a run of the
// agent's lines is the stylesheet's, held by look.test.ts: here are the words and the order.

function drawn(...lines: Parameters<typeof Beat>[0][]) {
  const html = renderToStaticMarkup(
    <InHistory.Provider value>
      <Timeline feed aria-label="log">
        {lines.map((line, index) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: a fixed list
          <Beat key={index} {...line} />
        ))}
      </Timeline>
    </InHistory.Provider>,
  );
  // Each event opens with its attribute, and the word is the first thing inside it.
  return [
    ...html.matchAll(
      /<div (?:data-who="(\w+)" )?class="moment[^"]*"[^>]*>(?:<span class="by [^"]*">([^<]*)<\/span>)?/g,
    ),
  ].map((each) => ({ who: each[1] ?? null, word: each[2] ?? null }));
}

describe("whom a line is from", () => {
  it("says You before the person's lines and Agent before the agent's", () => {
    expect(
      drawn(
        { kind: "you", who: "you", title: "Make it say Dodoma", quoted: true },
        { who: "agent", title: "Looked at the model" },
        { kind: "you", who: "you", title: "I approve", quoted: true },
        { kind: "ok", who: "agent", title: "Committed" },
      ),
    ).toEqual([
      { who: "you", word: "You" },
      { who: "agent", word: "Agent" },
      { who: "you", word: "You" },
      { who: "agent", word: "Agent" },
    ]);
  });

  it("says nothing before a line that is neither's, and keeps the column", () => {
    expect(drawn({ title: "Getting the model" }, { title: "A branch of another model" })).toEqual([
      { who: null, word: null },
      { who: null, word: null },
    ]);
  });

  it("gives every line of a run of the agent's its word, so that a screen reader has it", () => {
    // The page shows it on the first only (the stylesheet), and the text is on each line.
    const run = drawn(
      { who: "agent", title: "one" },
      { who: "agent", title: "two" },
      { who: "you", title: "three" },
      { who: "agent", title: "four" },
    );
    expect(run.map((line) => line.word)).toEqual(["Agent", "Agent", "You", "Agent"]);
    // Said once for each line: a line holds its word one time, and no second hidden copy.
    const html = renderToStaticMarkup(
      <InHistory.Provider value>
        <Timeline feed aria-label="log">
          <Beat who="you" title="asked" />
        </Timeline>
      </InHistory.Provider>,
    );
    expect(html.match(/You/g)).toHaveLength(1);
    expect(html).not.toContain('aria-label="You"');
  });
});
