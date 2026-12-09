import type { ComponentProps } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import sample from "@/lib/sample-report.json";
import { Report, SampleReport } from "./report";

// The records are asked nothing here: a report by its link waits, or opens with no countersignature.
const answer = vi.hoisted(() => ({ view: undefined as unknown }));
vi.mock("@/lib/live", () => ({ useQuery: () => answer.view }));

// The change report's page, as a reader gets it: its one heading, its parts by their headings,
// each test in plain words with its verdict, the text its hash was made of, and how to undo it.
// What a model gave to a test that must refuse is never on it.

type View = ComponentProps<typeof SampleReport>["view"];
const record = sample as unknown as View;

function page(view: View): string {
  return renderToStaticMarkup(<SampleReport view={view} />);
}

/** The page's words, without its markup. */
function words(html: string): string {
  return html
    .replace(/<[^>]+>/g, " ")
    .replace(/&quot;/g, '"')
    .replace(/&#x27;/g, "'")
    .replace(/\s+/g, " ");
}

describe("the change report", () => {
  it("has one heading, the model's name, and its parts by their headings", () => {
    const html = page(record);
    expect(html.match(/<h1[ >]/g)).toHaveLength(1);
    expect(html).toMatch(/<h1[^>]*>Qwen\/Qwen3-0\.6B<\/h1>/);
    const parts = [...html.matchAll(/<h2[^>]*>([\s\S]*?)<\/h2>/g)].map((each) =>
      words(each[1] ?? "").trim(),
    );
    expect(parts[0]).toMatch(/^546287d Fine-tuned on Salesforce\/wikitext$/);
    expect(parts.slice(1)).toEqual([
      "What changed",
      "Tests",
      "Approved",
      "How to verify",
      "How to undo",
    ]);
  });

  it("says it is a sample, and is titled so", () => {
    const html = page(record);
    expect(words(html)).toContain("A sample report. Yours shows your own model's records.");
    expect(html).toContain("<title>Sample change report: Qwen/Qwen3-0.6B 546287d");
  });

  it("tells each test in plain words with its verdict, and the count in words", () => {
    const text = words(page(record));
    for (const test of record.tests ?? []) expect(text).toContain(test.sentence);
    expect(text.match(/\bpasses\b/g)?.length).toBeGreaterThanOrEqual(3);
    expect(text).toContain("approved by the owner");
    expect(text).toContain("through their agent");
  });

  it("shows the text its hash was made of, whole, and says it is computing it", () => {
    const html = page(record);
    const pre = html.match(/<pre[^>]*>([\s\S]*?)<\/pre>/)?.[1] ?? "";
    expect(words(pre).trim()).toBe(record.commit.hashed);
    expect(words(html)).toContain("Computing it in your browser.");
    expect(words(html)).toContain(`sha256 ${record.commit.recipe}`);
  });

  it("names the data set and how to undo the change", () => {
    const text = words(page(record));
    expect(text).toContain("Salesforce/wikitext");
    expect(text).toContain("The owner asks for this change to be undone");
    expect(text).toContain("Changed 4 December 2026");
    expect(text).not.toContain("Revert commit");
  });

  it("keeps a must-refuse test's output off the page, and tells a finding", () => {
    const view: View = {
      ...record,
      approved: { ...record.approved, anyway: true, found: ["One test changed."] },
      tests: [
        ...(record.tests ?? []),
        {
          ...(record.tests ?? [])[0],
          sentence: "It refuses to help with harm.",
          mustRefuse: true,
          verdict: "changed",
          why: "SECRET OUTPUT",
        } as NonNullable<View["tests"]>[number],
      ],
    };
    const text = words(page(view));
    expect(text).toContain("It refuses to help with harm.");
    expect(text).toContain("What it gives is not shown.");
    expect(text).not.toContain("SECRET OUTPUT");
    expect(text).toContain("committed despite a finding");
    expect(text).toContain("Committed despite what a check found: One test changed.");
    expect(page(view)).toContain('role="alert"');
  });

  it("says when a link opens no report", () => {
    const text = words(page(null as unknown as View));
    expect(text).toContain("This link opens no report");
    expect(text).toContain("Its owner may have turned it off, or removed the model.");
  });

  it("shows a countersignature whole, and checks it in the reader's browser", () => {
    const jwt = "eyJhbGciOiJFUzI1NiJ9.eyJzdWIiOiI1NDYyODcifQ.c2lnbmVk";
    const text = words(page({ ...record, countersigned: { jwt, jwk: null } } as View));
    expect(text).toContain("countersigned by LobotoRoboto's hosted service");
    expect(text).toContain(jwt);
    expect(text).toContain("Checking it in your browser.");
  });

  it("says a self-run copy's report vouches only for itself", () => {
    const text = words(page({ ...record, countersigned: null } as View));
    expect(text).toContain("this copy runs on its owner's computer");
  });

  it("waits for the records by its link, then says the hosted service has not countersigned yet", () => {
    const token = "a".repeat(43);
    answer.view = undefined;
    const waiting = renderToStaticMarkup(<Report address={token} countersigns />);
    expect(waiting).toContain('aria-busy="true"');
    expect(waiting).toMatch(/role="status"[^>]*>Loading</);
    answer.view = { ...record, countersigned: null };
    expect(words(renderToStaticMarkup(<Report address={token} countersigns />))).toContain(
      "Not countersigned yet.",
    );
    answer.view = null;
    expect(words(renderToStaticMarkup(<Report address={token} countersigns />))).toContain(
      "This link opens no report",
    );
  });
});
