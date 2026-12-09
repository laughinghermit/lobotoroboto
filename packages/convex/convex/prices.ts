// What a change costs on the hosted service (docs/spec.md, section 10), in one place: the
// records price a plan from it, and the window says it (apps/web/lib/tiers.ts reads it). It
// imports nothing, so that both can.
//
// One price for one change, by the model's size, paid in full at the yes and given back in
// full where the change fails the tests agreed with the plan or its job reaches its cap; never
// once a change that passed is delivered. No hold, deposit, subscription or free trial.

/** A model's size, as a change is priced. */
export type Band = "small" | "medium" | "large";

/** The price of one change, in cents, by the model's size. */
export const PRICES: Record<Band, number> = {
  small: 149_00,
  medium: 499_00,
  large: 1_499_00,
};

/**
 * PLACEHOLDERS, to be set from the first jobs (docs/spec.md, section 10: "The size bands, by
 * parameter count, are set from the first jobs"). A model of up to `small` parameters is
 * small, up to `medium` medium, and any larger large. Change them here and nowhere else.
 */
export const BANDS = {
  small: 4_000_000_000,
  medium: 30_000_000_000,
} as const;

/** The band of a model, by how many parameters it has. One that does not say is large. */
export function bandOf(parameters: number | null): Band {
  if (parameters === null || !Number.isFinite(parameters) || parameters < 0) return "large";
  if (parameters <= BANDS.small) return "small";
  if (parameters <= BANDS.medium) return "medium";
  return "large";
}

/** The price of one change to a model, in cents. */
export function changePriceOf(parameters: number | null): number {
  return PRICES[bandOf(parameters)];
}

/**
 * The most a job may cost us, in GPU and tokens, in cents: three tenths of its price
 * (docs/spec.md, section 9). Every attempt counts against this one cap.
 */
export function capOfPrice(price: number): number {
  return Math.floor((price * 3) / 10);
}

/** A price as a person reads it, from cents: "$1,499". */
export function pricedOf(cents: number): string {
  const dollars = cents / 100;
  return `$${dollars.toLocaleString("en-US", {
    minimumFractionDigits: Number.isInteger(dollars) ? 0 : 2,
    maximumFractionDigits: 2,
  })}`;
}
