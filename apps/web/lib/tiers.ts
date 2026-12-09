// What LobotoRoboto costs, in one place for the window (docs/spec.md, section 10): the landing
// page's Pricing, Settings and `/llms.txt` read it, so it is said once. The numbers themselves
// are the records' (packages/convex/convex/prices.ts), since the records price each plan from
// them; here they are only said. The hosted service is coming soon, paid by the change with
// the GPU inside the price, and nothing here has a button. That the code is open source is said once on the landing page,
// beside it, and not again here.

import { PRICES, pricedOf } from "@lobotoroboto/convex/prices";

export type Tier = {
  name: string;
  price: string;
  /** Whom it is for, in a few words. */
  for: string;
  /** One short line over its list, for the fullest only. */
  lead?: string;
  /**
   * What it gives: short phrases, not sentences, every tier answering the same things in the
   * same order (models, where it trains, who pays the GPU, the record, what is paid for).
   */
  gives: string[];
  /** Open today, or coming soon. */
  soon: boolean;
};

/** The promise every change is sold with, by its short name and as a checkable sentence. */
export const GUARANTEE_NAME = "The Pass-or-Refund Guarantee";
export const GUARANTEE =
  "If the tests we agreed with you in the plan do not pass, you get the full price back.";

/** The price of one change by the model's size, as a person reads it. */
export const PER_CHANGE = `${pricedOf(PRICES.small)}, ${pricedOf(PRICES.medium)} or ${pricedOf(PRICES.large)} a change`;

export const TIERS: Tier[] = [
  {
    name: "Your own copy",
    price: "Free",
    for: "One person, on your own computer or server.",
    gives: [
      "Any number of models",
      "Trains on that machine, its GPU or its processor",
      "No GPU to rent",
      "The record kept on that machine",
      "Report links served from that machine",
    ],
    soon: false,
  },
  {
    name: "The hosted service",
    price: PER_CHANGE,
    for: "Anyone with a model on Hugging Face, priced by its size.",
    lead: "You pay for a finished change, never for a tool.",
    gives: [
      "Any number of models",
      "Our doctor does the work, on our GPU",
      "No GPU to rent, no subscription",
      "The record held for you, each change countersigned",
      "Paid at your yes, the full price back if the agreed tests do not pass",
    ],
    soon: true,
  },
];

/** Said once beneath the tiers: what holds until the hosted service opens. */
export const UNTIL_THEN =
  "Until then, your own copy is free on your own machine. Once it opens, the hosted service is paid by the change, with the GPU inside the price.";

/** The hosted service, which is coming soon. */
export const HOSTED = TIERS.filter((each) => each.soon);
