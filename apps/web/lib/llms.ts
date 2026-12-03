// The text of `/llms.txt`, the site's page for language models (llmstxt.org): what
// LobotoRoboto is, and where its documents are. It links the guide (lib/guide.ts, shown at
// `/guide`) and does not repeat its lines.

import { existsSync } from "node:fs";
import { join } from "node:path";
import { KINDS_SAID } from "@lobotoroboto/tools/kinds";
import { setupStep } from "./agent";
import { TIERS, UNTIL_THEN } from "./tiers";

/** Documents of the public repository, with a line for each. */
const DOCS: [file: string, name: string, note: string][] = [
  ["design.md", "Design", "what LobotoRoboto is, and what it will not do"],
  ["how-it-works.md", "How it works", "the words used, what it can do, which models it opens"],
  [
    "connecting-your-agent.md",
    "Connecting your agent",
    "the MCP server, its skills and the sign-in",
  ],
  [
    "working-as-a-team.md",
    "Working as a team",
    "branch, pull request, review and merge on Hugging Face",
  ],
  ["the-audit-sheet.md", "The audit sheet", "what `log` hands over, and how to check its hashes"],
  ["measured.md", "Measured results", "what was measured on real models"],
  ["models.md", "Which models open", "the open models most used now, and why some are refused"],
];

/**
 * @param site the site's address (`NEXT_PUBLIC_SITE_URL`)
 * @param repository `owner/name` on GitHub (`NEXT_PUBLIC_REPOSITORY`), or nothing
 * @param has whether a file of `docs/` exists at build time
 */
export function llmsText(
  site: string,
  repository: string | undefined,
  has: (file: string) => boolean = (file) => existsSync(join(process.cwd(), "../../docs", file)),
): string {
  const base = new URL(site).origin;
  const repo = repository?.match(/^[\w.-]+\/[\w.-]+$/) ? `https://github.com/${repository}` : null;
  const lines: string[] = [
    "# LobotoRoboto",
    "",
    "> Work on AI models like a repo: a team fine-tunes a model's weights with LoRA the way it works on code (branch, commit, review, merge, revert), under change control, with a record anyone can audit. Your own AI agent teaches a model from a data set on the Hugging Face Hub by a recipe, or makes it forget one; every change is tested in plain words before and after, committed under your yes, hashed, and can be reverted.",
    "",
    `LobotoRoboto is one remote MCP server, at ${base}/api/mcp, used by your own agent (Claude Code first): it serves its tools and its skills, and signs in through the browser. It needs a Hugging Face account and a way to pay there for GPU time. It fine-tunes any AI that can be fine-tuned with LoRA, from what the Hugging Face libraries load from safetensors: ${KINDS_SAID}. The agent writes each recipe from Hugging Face's own material, and it runs only in the person's own GPU job. A copy the person runs themselves, on their own computer or server, is free and trains on that machine. It speaks git's words: clone, commit, revert, log, diff, branch, tag, merge, push, pull. A team is an organization on Hugging Face: each member branches and fine-tunes, sends a pull request with the log, and the team reviews and merges there.`,
    "",
    `Pricing: ${TIERS.map((tier) => `${tier.name}, ${tier.price}${tier.soon ? " (coming soon)" : ""}`).join("; ")}. ${UNTIL_THEN}`,
    "",
    "## Docs",
    "",
    `- [Guide](${base}/guide): what you can say to your agent, like git's commands`,
    `- [Rules of use](${base}/rules): what you agree to before you start`,
  ];
  if (repo) {
    for (const [file, name, note] of DOCS) {
      if (has(file)) lines.push(`- [${name}](${repo}/blob/main/docs/${file}): ${note}`);
    }
  }
  lines.push(
    "",
    "## For agents",
    "",
    `- [MCP server](${base}/api/mcp): the remote MCP server, signed in through the browser`,
    "- The window's pages: `/models` lists the person's models as repositories; `/models/<id>` is a model's page, a header with its About and its counts over three tabs, Commits (one row a commit, opening in place), Branches and Audit (`/models/<id>/branches`, `/models/<id>/audit`); `/models/<id>/commits/<hash>` opens one commit.",
    "- The window, in the person's browser, offers the UI SDK's agent bridge (`window.agent`, and its `snapshot`, `query` and `act` as WebMCP tools where the browser has them): an agent there may read the window and move through it, and changes nothing; what is the person's to press is refused with a sentence that says so.",
  );
  for (const line of setupStep(base).lines)
    lines.push(
      `- \`${line}\`: adds LobotoRoboto to Claude Code, its tools and its skills, typed in a terminal`,
    );
  if (repo) {
    lines.push(
      `- [Skills](${repo}/tree/main/skills): the same skills as Agent Skills folders, for an agent that does not load them from an MCP server`,
    );
  }
  if (repo) {
    lines.push("", "## Optional", "");
    lines.push(`- [License](${repo}/blob/main/LICENSE): Apache-2.0`);
    if (has("running-locally.md")) {
      lines.push(
        `- [Running your own copy](${repo}/blob/main/docs/running-locally.md): free, on your own computer or server, training there`,
      );
    }
    if (has("your-own-copy-in-the-cloud.md")) {
      lines.push(
        `- [Your own copy in the cloud](${repo}/blob/main/docs/your-own-copy-in-the-cloud.md): on Vercel and Convex`,
      );
    }
  }
  return `${lines.join("\n")}\n`;
}
