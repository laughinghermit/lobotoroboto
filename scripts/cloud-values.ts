// Prints the settings that the cloud's records need, so that they take this Vercel project
// for LobotoRoboto's own side and know that the engine runs in each person's own Hugging
// Face account (docs/your-own-copy-in-the-cloud.md).
//
// It reads which Vercel project this folder is tied to (`.vercel/project.json`), asks
// Vercel for the team's short name and for how the project signs its functions' tokens,
// and prints six lines. They are pasted into the records' settings by whoever owns them,
// in Convex's own dashboard. Nothing here is a secret, and no secret is read.
//
//   pnpm run cloud:values

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

/** What Vercel answers, as the few fields that are read of it. */
type Team = { slug: string };
type Project = {
  name: string;
  oidcTokenConfig?: { enabled?: boolean; issuerMode?: string };
};

function asked<T>(path: string): T {
  return JSON.parse(execFileSync("vercel", ["api", path], { encoding: "utf8" })) as T;
}

let link: { orgId: string; projectId: string };
try {
  link = JSON.parse(
    readFileSync(new URL("../.vercel/project.json", import.meta.url), "utf8"),
  ) as typeof link;
} catch {
  console.error("This folder is not tied to a Vercel project yet. Run `vercel link` first.");
  process.exit(1);
}

const team = asked<Team>(`/v2/teams/${link.orgId}`);
const project = asked<Project>(`/v9/projects/${link.projectId}`);
if (!project.oidcTokenConfig?.enabled) {
  console.error("The Vercel project does not sign tokens for its functions. Turn on OIDC.");
  process.exit(1);
}

// A project signs under its team's own address, or under one address for all of Vercel.
const issuer =
  project.oidcTokenConfig.issuerMode === "global"
    ? "https://oidc.vercel.com"
    : `https://oidc.vercel.com/${team.slug}`;

console.log(
  [
    `SERVER_ISSUER=${issuer}`,
    `SERVER_AUDIENCE=https://vercel.com/${team.slug}`,
    "SERVER_ALGORITHM=RS256",
    `SERVER_JWKS=${issuer}/.well-known/jwks`,
    `SERVER_SUBJECT=owner:${team.slug}:project:${project.name}:environment:production`,
    "ENGINE_ON=huggingface",
  ].join("\n"),
);

// The one secret the app itself holds in the cloud: the key its door signs a form's state
// with. It is made and handed to Vercel in one pipe, so that it is never shown; this script
// only says how, on its error stream, apart from the six lines to paste.
console.error(
  [
    "",
    "The app on Vercel also needs FORM_STATE_KEY, the key its door signs a form with. Once, in this folder:",
    "  node -e \"process.stdout.write(require('node:crypto').randomBytes(32).toString('base64url'))\" | vercel env add FORM_STATE_KEY production --sensitive",
  ].join("\n"),
);
