import { describe, expect, it } from "vitest";
import { allow } from "./bridge";

const step = (component: string, action: string, confirm?: string) => ({
  component,
  action,
  confirm,
});

describe("what an agent in the browser may do in the window", () => {
  it("moves between the bar's tabs and opens or closes what opens in place", () => {
    expect(allow(step("tabs", "setValue"))).toBe(true);
    expect(allow(step("collapsible", "setOpen"))).toBe(true);
    expect(allow(step("collapsible", "toggle"))).toBe(true);
    expect(allow(step("accordion", "open"))).toBe(true);
    expect(allow(step("accordion", "closeAll"))).toBe(true);
    // A model in the list is a link: pressing it moves to its page.
    expect(allow(step("navigation-menu", "press"))).toBe(true);
  });

  it("looks at what a part holds, which changes nothing", () => {
    expect(allow(step("button", "expect"))).toBe(true);
  });

  it("presses nothing, ticks nothing and types nothing", () => {
    expect(allow(step("button", "press"))).toBe(false);
    expect(allow(step("checkbox", "setChecked"))).toBe(false);
    expect(allow(step("input", "setValue"))).toBe(false);
    expect(allow(step("navigation-menu", "setValue"))).toBe(false);
  });

  it("never answers for the person: a step on a part marked for them is refused", () => {
    expect(allow(step("button", "press", "Signs you out."))).toBe(false);
    expect(allow(step("collapsible", "setOpen", "Only you read this."))).toBe(false);
    expect(allow(step("tabs", "setValue", "Yours to press."))).toBe(false);
    expect(allow(step("button", "expect", "Yours to press."))).toBe(false);
  });
});
