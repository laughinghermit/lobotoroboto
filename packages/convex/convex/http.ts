import { httpRouter } from "convex/server";
import { authComponent, createAuth } from "./auth";

// The only addresses this deployment answers over plain HTTP are Better Auth's own, for
// signing in. Everything else is a function, built with one of the two builders in
// callers.ts. A test holds this file to that (tests/rules.test.ts).
const http = httpRouter();
authComponent.registerRoutes(http, createAuth);

export default http;
