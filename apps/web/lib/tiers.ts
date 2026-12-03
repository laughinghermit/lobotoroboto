// What LobotoRoboto costs, in one place (docs/design.md, section 10; the owner's word,
// 2026-12-02: "the team hosted pricing tier should be the best one that has the best features.
// There should be an individual hosted pricing tier ... And the free tier, which is the running
// locally lobotoroboto"). The landing page's Pricing, Settings and `/llms.txt` read it, so it is
// said once. The two hosted tiers are coming soon: what they will give is said only inside
// them, and nothing here has a button. That the code is open source is said once on the
// landing page, beside it, and not again here. Until they open the hosted service is free.

export type Tier = {
  name: string;
  price: string;
  /** Whom it is for, in a few words. */
  for: string;
  /** What it gives: short phrases, not sentences. */
  gives: string[];
  /** Open today, or coming soon. */
  soon: boolean;
};

export const TIERS: Tier[] = [
  {
    name: "Your own copy",
    price: "Free",
    for: "One person, on your own computer or server.",
    gives: [
      "Any number of models",
      "Tests, your yes, commits, revert and the log",
      "Trains on that machine",
    ],
    soon: false,
  },
  {
    name: "Individual",
    price: "$29 a month, 14 days free",
    for: "One person, with nothing to set up.",
    gives: [
      "Any number of models",
      "Trains on a GPU in your own Hugging Face account",
      "A record held for you",
      "Report links that open anywhere",
    ],
    soon: true,
  },
  {
    name: "Team",
    price: "$39 a seat a month, 14 days free",
    for: "For a Hugging Face organization of yours.",
    gives: [
      "Everything in Individual",
      "The organization's models under one plan",
      "One log and one audit sheet across the team",
      "Fine-tune side by side and merge",
      "Each member's changes seen live",
      "Review by pull request on Hugging Face",
      "GPU billed by Hugging Face to the organization",
    ],
    soon: true,
  },
];

/** Said once beneath the tiers on the landing page. */
export const UNTIL_THEN =
  "Until then, the hosted service is free. You pay Hugging Face for the GPU you use, by the minute.";

/** The hosted tiers, which are coming soon. */
export const HOSTED = TIERS.filter((each) => each.soon);
