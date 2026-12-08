import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Lockup } from "./lockup";

// The lockup: the logo and the name together, wherever the brand shows.

describe("the lockup", () => {
  it("is the mark and the name together, as one", () => {
    const html = renderToStaticMarkup(<Lockup />);
    expect(html).toMatch(/^<span [^>]*><span [^>]*><\/span>LobotoRoboto<\/span>$/);
    // The mark is drawn, never fetched, and is hidden from a screen reader: the name is read.
    expect(html).toContain('aria-hidden="true"');
    expect(html).not.toContain("<img");
  });

  it("is a plain square with sharp corners, in the ink, so it follows the computer's scheme", () => {
    const html = renderToStaticMarkup(<Lockup />);
    expect(html).toContain("aspect-square");
    expect(html).toContain("rounded-none");
    expect(html).not.toContain("rounded-lg");
    expect(html).toContain("bg-foreground");
    expect(html).toContain("size-6");
    expect(html).not.toContain("<svg");
    expect(renderToStaticMarkup(<Lockup large />)).toContain("size-10");
  });
});
