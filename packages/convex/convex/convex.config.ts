import betterAuth from "@convex-dev/better-auth/convex.config";
import { defineApp } from "convex/server";

// Signing in is Better Auth, run inside Convex as a component that keeps its own records
// (docs/design.md, "The parts, and why each lives where it does").
const app = defineApp();
app.use(betterAuth);

export default app;
