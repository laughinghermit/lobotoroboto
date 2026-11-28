import { getAuthConfigProvider } from "@convex-dev/better-auth/auth-config";
import type { AuthConfig } from "convex/server";

// Two kinds of caller hold a token that Convex accepts, and nobody else does
// (docs/design.md, "Consent"):
//
// - a person, signed in to the window. Better Auth issues that token;
// - the server's side: the doctor's tools and the jobs.
//
// On a laptop the server's side signs its token with a key of its own. In the cloud it
// shows the token Vercel gives it. Only the four values below change between the two.
function need(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is not set for this Convex deployment.`);
  return value;
}

function algorithm(): "ES256" | "RS256" {
  const value = need("SERVER_ALGORITHM");
  if (value !== "ES256" && value !== "RS256") {
    throw new Error("SERVER_ALGORITHM has to be ES256 or RS256.");
  }
  return value;
}

export default {
  providers: [
    getAuthConfigProvider(),
    {
      type: "customJwt",
      issuer: need("SERVER_ISSUER"),
      applicationID: need("SERVER_AUDIENCE"),
      algorithm: algorithm(),
      jwks: need("SERVER_JWKS"),
    },
  ],
} satisfies AuthConfig;
