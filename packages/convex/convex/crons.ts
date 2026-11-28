// What the deployment does by itself on a clock.
//
// Once a day the rows of who was let in that open nothing any more are taken away
// (agents.ts, `prune`), a batch at a time. Nothing else runs on a clock.

import { cronJobs } from "convex/server";
import { internal } from "./_generated/api";

const crons = cronJobs();

crons.daily("prune who was let in", { hourUTC: 4, minuteUTC: 0 }, internal.agents.prune, {});

export default crons;
