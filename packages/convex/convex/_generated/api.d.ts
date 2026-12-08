/* eslint-disable */
/**
 * Generated `api` utility.
 *
 * THIS CODE IS AUTOMATICALLY GENERATED.
 *
 * To regenerate, run `npx convex dev`.
 * @module
 */

import type * as agents from "../agents.js";
import type * as agreed from "../agreed.js";
import type * as agreements from "../agreements.js";
import type * as auth from "../auth.js";
import type * as callers from "../callers.js";
import type * as canonical from "../canonical.js";
import type * as cases from "../cases.js";
import type * as checkups from "../checkups.js";
import type * as cleanUp from "../cleanUp.js";
import type * as commits from "../commits.js";
import type * as copies from "../copies.js";
import type * as countersigned from "../countersigned.js";
import type * as crons from "../crons.js";
import type * as doors from "../doors.js";
import type * as engines from "../engines.js";
import type * as facts from "../facts.js";
import type * as graphs from "../graphs.js";
import type * as hashes from "../hashes.js";
import type * as hosted from "../hosted.js";
import type * as http from "../http.js";
import type * as hubAccess from "../hubAccess.js";
import type * as huggingFace from "../huggingFace.js";
import type * as knows from "../knows.js";
import type * as leaving from "../leaving.js";
import type * as looks from "../looks.js";
import type * as merges from "../merges.js";
import type * as methods from "../methods.js";
import type * as models from "../models.js";
import type * as payments from "../payments.js";
import type * as people from "../people.js";
import type * as place from "../place.js";
import type * as plans from "../plans.js";
import type * as prices from "../prices.js";
import type * as publications from "../publications.js";
import type * as removal from "../removal.js";
import type * as reports from "../reports.js";
import type * as requests from "../requests.js";
import type * as rulesOfUse from "../rulesOfUse.js";
import type * as shown from "../shown.js";
import type * as table from "../table.js";
import type * as tags from "../tags.js";
import type * as tests from "../tests.js";
import type * as trainings from "../trainings.js";
import type * as window from "../window.js";
import type * as words from "../words.js";
import type * as yes from "../yes.js";

import type {
  ApiFromModules,
  FilterApi,
  FunctionReference,
} from "convex/server";

declare const fullApi: ApiFromModules<{
  agents: typeof agents;
  agreed: typeof agreed;
  agreements: typeof agreements;
  auth: typeof auth;
  callers: typeof callers;
  canonical: typeof canonical;
  cases: typeof cases;
  checkups: typeof checkups;
  cleanUp: typeof cleanUp;
  commits: typeof commits;
  copies: typeof copies;
  countersigned: typeof countersigned;
  crons: typeof crons;
  doors: typeof doors;
  engines: typeof engines;
  facts: typeof facts;
  graphs: typeof graphs;
  hashes: typeof hashes;
  hosted: typeof hosted;
  http: typeof http;
  hubAccess: typeof hubAccess;
  huggingFace: typeof huggingFace;
  knows: typeof knows;
  leaving: typeof leaving;
  looks: typeof looks;
  merges: typeof merges;
  methods: typeof methods;
  models: typeof models;
  payments: typeof payments;
  people: typeof people;
  place: typeof place;
  plans: typeof plans;
  prices: typeof prices;
  publications: typeof publications;
  removal: typeof removal;
  reports: typeof reports;
  requests: typeof requests;
  rulesOfUse: typeof rulesOfUse;
  shown: typeof shown;
  table: typeof table;
  tags: typeof tags;
  tests: typeof tests;
  trainings: typeof trainings;
  window: typeof window;
  words: typeof words;
  yes: typeof yes;
}>;

/**
 * A utility for referencing Convex functions in your app's public API.
 *
 * Usage:
 * ```js
 * const myFunctionReference = api.myModule.myFunction;
 * ```
 */
export declare const api: FilterApi<
  typeof fullApi,
  FunctionReference<any, "public">
>;

/**
 * A utility for referencing Convex functions in your app's internal API.
 *
 * Usage:
 * ```js
 * const myFunctionReference = internal.myModule.myFunction;
 * ```
 */
export declare const internal: FilterApi<
  typeof fullApi,
  FunctionReference<any, "internal">
>;

export declare const components: {
  betterAuth: import("@convex-dev/better-auth/_generated/component.js").ComponentApi<"betterAuth">;
};
