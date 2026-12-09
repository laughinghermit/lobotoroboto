// The guide: how the service goes, in plain words, for whoever has a model and no time for
// tools (the owner's word, 2026-12-07: a short, really easy explainer of an AI-native service,
// no list of commands to say). Three steps, one request as a person would write it, what a
// business gets, and a few plain questions answered. One source: the window's page `/guide`
// reads it, and the site's `/llms.txt` links that page, so nothing is said twice. The prices
// are read from lib/tiers.ts, never written here.

import { GUARANTEE, GUARANTEE_NAME, HOSTED, PER_CHANGE } from "@/lib/tiers";

/** A part of the guide: a short title and one or two plain sentences. */
export type Said = { title: string; says: string };

/** A question a person asks, and its plain answer. */
export type Asked = { asks: string; answer: string };

/** What LobotoRoboto is, in one line: said first on the landing page. */
export const IDENTITY =
  "The repository for your AI model's weights: every change tested, approved and on the record.";

/** The one comparison that makes it click (the owner's word, 2026-12-08): plain words, no mark. */
export const LIKE = "Think GitHub, but for your AI model.";

/** How a change goes, in the order it goes. */
export const STEPS: Said[] = [
  {
    title: "Say what your model should do",
    says: "In plain words, as you would tell a colleague: what it should do better, and what must stay as it is.",
  },
  {
    title: "Approve one plan and pay",
    says: `One plan says what will change, its tests, what must stay and its fixed price: ${PER_CHANGE}. ${GUARANTEE_NAME}: ${GUARANTEE.charAt(0).toLowerCase()}${GUARANTEE.slice(1)}`,
  },
  {
    title: "Receive the change",
    says: "It arrives in your own Hugging Face repository with its proof: every test before and after, and a report we sign as a witness, so anyone can check it is genuine. Undoing it is free.",
  },
];

/** One request, as a person would write it. */
export const REQUEST =
  "Our support model should answer in our own friendly tone, from the replies in our-team/support-replies. It must keep our refund policy and product names exactly right.";

/** What a business gets. */
export const GETS: Said[] = [
  {
    title: "Proof",
    says: "Every change comes with its tests, the answer before and after, and a report your client can check for themselves.",
  },
  {
    title: "An audit trail",
    says: "Every commit gets a fingerprint sealed to the one before, so no step can be changed or removed unseen. Each keeps what was asked and the yes that approved it.",
  },
  {
    title: "Ownership",
    says: "The model, its data and its history stay in your Hugging Face account. The code is open source.",
  },
];

/** The questions a buyer asks first, answered on the landing page (and on the guide only for
 * whoever is signed in, who no longer sees the landing page). */
export const ASKED: Asked[] = [
  {
    asks: "Where does my data stay?",
    answer:
      "In your own private Hugging Face account. We read it with your permission and delete our copy when the work ends. It is never used for anyone else.",
  },
  {
    asks: "Can I leave?",
    answer:
      "Any time. Your model, its data and its history stay in your own Hugging Face account, and the code is open source under Apache-2.0.",
  },
  {
    asks: "Can I run it myself?",
    answer:
      "Yes, free, on your own computer or server. Your own AI agent does the work there. You do not get our signed report.",
  },
];

/** The guide's own questions, answered there. */
export const QUESTIONS: Asked[] = [
  {
    asks: "What does it cost?",
    answer: `${PER_CHANGE}, by the model's size, said in the plan before you approve. No subscription, no GPU bill and no price per seat.`,
  },
  {
    asks: "What if the tests fail?",
    answer: `${GUARANTEE_NAME}: nothing is delivered. ${GUARANTEE} A change that passed and was delivered is not refunded, and putting it back is free.`,
  },
];

/** Said under the guide's heading while the hosted service is not open yet. */
export const SOON: string | null = HOSTED.length > 0 ? "The hosted service is coming soon." : null;
