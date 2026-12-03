import { describe, expect, it } from "vitest";
import { allow } from "./bridge";

const step = (component: string, action: string, confirm?: string, args: unknown[] = []) => ({
  component,
  action,
  confirm,
  args,
});

describe("what an agent in the browser may do in the window", () => {
  it("moves between the bar's tabs and opens or closes what opens in place", () => {
    expect(allow(step("tabs", "setValue"))).toBe(true);
    expect(allow(step("collapsible", "setOpen"))).toBe(true);
    expect(allow(step("collapsible", "toggle"))).toBe(true);
    expect(allow(step("accordion", "open"))).toBe(true);
    expect(allow(step("accordion", "closeAll"))).toBe(true);
  });

  it("opens and closes a tree's branches in place, and picks or ticks nothing in it", () => {
    expect(allow(step("tree", "setExpanded"))).toBe(true);
    expect(allow(step("tree", "expand"))).toBe(true);
    expect(allow(step("tree", "collapse"))).toBe(true);
    expect(allow(step("tree", "setValue"))).toBe(false);
    expect(allow(step("tree", "setChecked"))).toBe(false);
    expect(allow(step("tree", "expandAll"))).toBe(false);
  });

  it("looks at what a part holds, which changes nothing", () => {
    expect(allow(step("button", "expect"))).toBe(true);
  });

  it("presses nothing, ticks nothing and types nothing", () => {
    expect(allow(step("button", "press"))).toBe(false);
    expect(allow(step("checkbox", "setChecked"))).toBe(false);
    expect(allow(step("input", "setValue"))).toBe(false);
    expect(allow(step("navigation-menu", "setValue"))).toBe(false);
    expect(allow(step("navigation-menu", "press"))).toBe(false);
  });

  it("presses no button by its text through a part that holds it, such as a page's tabs", () => {
    expect(allow(step("tabs", "press", undefined, ["Agree"]))).toBe(false);
    expect(allow(step("tabs", "press"))).toBe(false);
    expect(allow(step("collapsible", "press", undefined, ["Sign out"]))).toBe(false);
    expect(allow(step("accordion", "press", undefined, ["Remove"]))).toBe(false);
    // A fold's own trigger, pressed with no text, only opens it in place.
    expect(allow(step("collapsible", "press"))).toBe(true);
  });

  it("refuses a button even where nothing marks it for the person, and whatever is not named", () => {
    expect(allow(step("button", "press"))).toBe(false);
    expect(allow(step("button", "press", undefined, ["Start"]))).toBe(false);
    expect(allow(step("menu", "press"))).toBe(false);
    expect(allow(step("tabs", "toggle"))).toBe(false);
    expect(allow(step("some-new-part", "setOpen"))).toBe(false);
  });

  it("follows a link of the window, drawn by a Button, and presses no other button", () => {
    const links = (label: string | undefined) => label === "Qwen3-0.6B";
    const link = { ...step("button", "press"), label: "Qwen3-0.6B" };
    expect(allow(link, links)).toBe(true);
    expect(allow({ ...step("button", "press"), label: "Sign out" }, links)).toBe(false);
    // Not with words of a button inside it, and never where the link is marked for the person.
    expect(
      allow({ ...step("button", "press", undefined, ["x"]), label: "Qwen3-0.6B" }, links),
    ).toBe(false);
    expect(allow({ ...step("button", "press", "Yours."), label: "Qwen3-0.6B" }, links)).toBe(false);
    // Outside a page, no button is a link.
    expect(allow(link)).toBe(false);
  });

  it("never answers for the person: a step on a part marked for them is refused", () => {
    expect(allow(step("button", "press", "Signs you out."))).toBe(false);
    expect(allow(step("collapsible", "setOpen", "Only you read this."))).toBe(false);
    expect(allow(step("tabs", "setValue", "Yours to press."))).toBe(false);
    expect(allow(step("button", "expect", "Yours to press."))).toBe(false);
  });
});
