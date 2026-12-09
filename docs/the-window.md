# The window

What the read-only web page shows, how it is made, and what may be pressed in it.

The window shows the proof of every change to your models (change control for AI models):
your agent changes a model, and the window shows that the change was tested, approved and can
be taken back. It is a premium single-page app. *Decided, to build* (2026-12-07): it is rebuilt
on shadcn/ui over the UI SDK (`docs/spec.md`, "The window"), in shadcn's own shell, its sidebar
block: the lockup at its head is Home and leads to `/`, then Models, Guide and Settings (fewer
before you have signed in and agreed to the rules of use), and your name. Moving between pages
never reloads the page. Words are set in Geist Sans, and what a machine names or compares (a
model's name, a hash, a data set, a diff, a measure before and after) in Geist Mono. What each
screen holds, below, stays.

**The landing page** is `/` for whoever is not signed in, rebuilt from zero (the owner's word,
2026-12-07) and laid out after vercel.com's own (2026-12-08): a result-and-promise page that
scrolls as one, assembled from shadcn's components on the UI SDK (Button, Item, Accordion,
Separator) with Tailwind's utilities alone: up to 1,400 wide with 24 at each side, twelve
columns, parts told apart by room, and one main action in view. No command to say. It is one
offer, in Alex Hormozi's manner: what it is, outcome, the changes to name, proof, little
effort, then everything one price holds with the guarantee leading the price. Whoever reads its
first screen alone can say what LobotoRoboto is: a repository for their AI model, with change
control and an audit trail. Its first screen is about one
screen tall, in three zones on one row: at the left the headline "Your AI model, changed as you
asked. Proven, or you pay nothing.", then two short beats in at most two lines each: what it
is, in ink ("The repository for your AI model's weights: every change tested, approved and on
the record.", and on its own line "Think GitHub, but for your AI model.", with no GitHub logo or
mark), then the offer (we change it, test it before and after and put it in your own
repository; tests fail, you pay nothing), the one button and a link to the
sample report, and the conditions in small print under them; in
the centre our mark, large, its rim lit by a slow beam (see "Motion"), decorative; at the right
three short lines (say what it should do, approve one plan, get it proven or get your money
back). Right after it, the three pillars, "A repository for your AI model.", a ruled row of
three in the owner's order, its titles at the section size: "Work on it together, like a
repo." (the team asks in plain words, each change names who asked and who said yes; a small
"Coming soon" label beside its title), "Change control." (no change without its tests and your
yes; undo any change, free) and "Auditability." (every change on the record with its tests,
before and after; anyone can check it was never altered). Then: "Name the change.", a ruled row of five (teach, specialize, forget a text,
refuse more, keep what must stay; refusing less is not offered); then parts in Vercel's
pattern, each a framed picture of the window on a sample model (made up to show the page, and
captioned "A sample model.": a made-up person's model in the local test records, fine-tuned
for real through the tools, light and dark, taken by `e2e/landing-pictures.ts` into
`public/landing/`) on eight columns and, beside it on four, from its top, a headline, one plain
line of proof and four short names: "Every test, before and after." (a commit opened: what
changed, before and after, its tests and the yes) and "See the proof before you pay." (the
model's Audit tab: the record checked unaltered, a change report shared, the log as a file); how it works, three steps; "Everything in one price.",
a stack of three that the pillars do not already say (the change, the proof, the model
staying yours) beside the named guarantee and its narrow promise (`lib/tiers.ts`) leading the price per
change, no card and no button. No customer logos, counts or quotes: there are none, and none is
invented. Then "Questions", folds that open in place (where the
data stays, leaving, running it yourself: said here, and linked from the guide for whoever is
signed out), the first open, and which AI (`KINDS_BRIEF`). The page ends in two
halves sharing a top line: at the left the closing call with the same button and the rules of
use, at the right who is behind it (Laughing Hermit) and where the name comes from; and under
it the page's last line, a fine rule over the small lockup and plain links in a note's ink
(GitHub where the build names it, Guide, Rules of use, Apache-2.0). The sample report, at
`/report/sample`, is the report's own page with a real record of a made-up team, its one line
saying it is a sample. The page names prices only in its price part and claims nothing that is
not true today. Its sign-in buttons sign in at once, the fewest steps.

**Signing in** is Hugging Face's own: no password, no email and no code. The sign-in page, at
`/sign-in` and wherever a page needs a person signed in (Models, Settings, letting an agent in,
a report opened as its owner), holds one heading, one sentence, the button "Sign in with Hugging
Face", what Hugging Face will ask them to agree to, and the link to the rules of use; signing in
brings them back to the page they were on. Signing out, in Settings or before the rules,
brings them to the landing page at `/` without loading the page anew.

**Home** is what needs you now, from the top of the page, on two parts: at the left what waits
for your answer, in full, ending "Answer it in your agent.", or "Nothing waits for you." with
the one line to say to your agent next; at the right your latest changes across your models,
newest first, each with what came of it (its hash, the model, what was done, how its tests
went, your yes, whether it can be reverted) and leading to its model. With no model yet, it
says how to connect your agent, from the top of the page: the one next step in plain words (the
address to give the agent, with the words to type for Claude Code under "Details"), then three
things to ask it.

**Models.** Your models and branches, grouped by whose repository on Hugging Face each comes from, your own first,
then each organization's under its name: a team is an organization on Hugging Face, and
LobotoRoboto keeps no teams of its own. Each model has one mark: a green ✓ where its newest
commit's tests pass, an amber ! where a check found something, a blue ● where it waits for your
yes, and a ring while work runs. Words stand beside a name only where you are needed. Each model is one row across the page,
a repository: its name, where it comes from, its commits, how its tests stand and its last
change. A row leads to its page; nothing is picked by itself.

**A model's page** is a repository page, as on a code host: a header with its name and one
plain sentence of how its tests stand, led by what waits for the person when something does
("A check found something in a change that waits for you."; on another tab it leads to
Commits), then a main column and, at its right, an About column
(under the header in a narrow window) of labelled rows: the kind of AI, its parameters, its
size, its license, the model it came from at its revision, the data set it learned from, and
its tags. What waits and what runs stands first in the commit list as one tinted block, its marks at the top of their lines and its room that of an opened commit, a finding's word an amber pill. Three tabs head the main column, on the page itself, each with its count where it
has one: **Commits**, newest first, one row each (a small rounded mark, the short hash, what was done in one plain sentence, a tag where one names it, how
its tests went, "nothing to test" for a revert, or that it was reverted, then the time; the
status and the time stand in columns down the list), with what waits for you or works on a GPU
first and the clone from the Hub last, which says every hash chains back to it. A commit opens
in place, at its own address (`/models/<id>/commits/<hash>`), to labelled rows: "You asked",
"What changed", "Before and after" (what the model gave before and gives now, as plain text),
"Tests", "Approved" and "Revert"; one fold, "Details", holds the rest: the hash and its parent,
what it was trained on, how well it learned, where in the model (the strip of layers, in one
sentence), what it spent, the report, and how the change went, told as a chat. **Branches** lists its branches, each with
where it stands ("2 commits ahead, not merged"); its tags stand in the About column. **Audit** says whether the record
is unaltered (each hash checked against its parent in your browser), lists the reports your
agent shared, and says to ask your agent for the log as a file. The window never shows the
weights, numbers taken from them, or the names of their parts. A question waits as words
("Answer it in your agent."). While a GPU works, the page says where, at what price, and under
a yes with a cap, the cap and what was spent.

**A change report** is one commit's proof for a client or an auditor, at a link your agent
hands you once: read-only and made to be printed, it names the model and the commit, what
changed (data set, recipe hash, tensors), each test with your agent's verdict, who approved it
and when, the spend, the text its hash was made of (computed again in the reader's browser),
and how to revert it. It never shows what the model answered, and your words only if you ask
for them. Your agent turns it off.

**An agent in your browser** may read the window and move through it, by the UI SDK's bridge:
it sees the tabs, your models, a model's history with its commits and how their tests went,
and what waits for you, and it may move between them, follow the window's links and open what
opens in place. It presses nothing else: what is yours to press says so in a plain sentence it is handed ("Signs you out of
LobotoRoboto. Only you can sign out."), and what a model gave to a test that must refuse is
not shown to it at all. Your agent does the work through the MCP server, never here.

**Blue** is yours: at rest it is a link, a page's one main button, and what waits for you;
everything else that can be pressed turns blue only under the keyboard's ring. Moving around
the window answers nothing, so its navigation and the list of models are ink, the page you are
on marked as shadcn's sidebar marks it. Green is done and as it should be, amber is what a
check found, red cannot be taken back.

What is pressed in the window is little, and is only what is yours alone there: signing in and
out, agreeing to the rules of use, letting an agent in and removing one, and picking a paid plan.
What is yours alone to answer is answered in the form your agent's app shows, never in the window
and never by a typed yes: committing a change that refuses less, or after which what the model
gives to a test that must refuse moved, and deleting the account (ask your agent; Settings says
so). What the model gave to those tests is read on the model's page, in place, under one line
that opens it, by you alone. How to connect your agent is said once, on the first screen of a
person with no model; the guide is a short how-it-works, in plain words and with no command to say
(the owner's word, 2026-12-07; to build): say what your model should do, approve one plan and
pay with it, and receive the change in your own Hugging Face repository with its proof, or the
price back, in a ruled grid with one cell for each step: three columns on a wide screen, one in
a narrow window, the cells parted by fine rules and never boxed; and under the grid, parted by a fine rule, which AI it works for: any AI that LoRA can
fine-tune, as Hugging Face groups them, one plain line each. A person who has signed in never
sees the landing page, so this is where they recognise theirs.

**One layout.** Every page stands on one content width beside the sidebar: up to 1,200 with 24
at each side (`docs/design.md`). On it lies one grid of twelve columns with a gap of 24, six
columns from 600 to 1,000 wide and four below. Pages part in halves (six columns and six): the landing page's close,
each part of the landing page and of Settings (its heading and why at the left, its
lines at the right), the sign-in, and Home's two parts; the guide as one ruled grid; the rules of use on four columns and eight; Models' list across
all twelve; a model's page as a main column and its About column of 296, 24 apart. A rule between
columns stands in the middle of their gap. Lines of reading keep one measure, about 66
letters. Room comes from one scale, as the design system below says, with a rule in the middle
of the room it parts.

## Design system

*Decided, to build* (the owner's word, 2026-12-07). The look is Vercel's design.md, its values
copied onto shadcn's own CSS variables one to one; `docs/design.md` holds the values. The theme is
those variables and nothing else: no token of our own beside them, no class with a rule of its own.

| Vercel's role | shadcn variable | Light | Dark |
| --- | --- | --- | --- |
| surface-primary | `--background`, `--card` where a card is contained | `#ffffff` | `#000000` |
| surface-secondary | `--muted` | `#fafafa` | `oklch(0.027 0 0)` |
| text-primary | `--foreground` | gray-1000 (`#171717`) | gray-1000 (`#ededed`) |
| text-secondary | `--muted-foreground` | gray-900 (`#4d4d4d`) | gray-900 (`#a1a1a1`) |
| border-subtle, border-default | `--border`, `--input` | gray-alpha-300, gray-alpha-400 | the same, on white |
| focus | `--ring` | blue-700 | blue-900 |
| color-info | blue (ours: to press, or waits for you) | blue-900 (ours, for AA) | blue-900 (ours, for AA) |
| color-success | green (ours: done, as it should be) | green-900 | green-900 |
| color-warning | amber (ours: what a check found) | amber-900 | amber-900 |
| color-error | `--destructive`, red (ours: cannot be taken back) | red-900 (ours, for AA) | red-900 (ours, for AA) |
| radius | `--radius` (6), `--radius-xl` (8, a card's) | 6 controls, 8 surfaces, 4 inline code | |

The four status colours are variables of their own beside shadcn's, each with one meaning, as
`AGENTS.md` says. shadcn's other variables take the neutral steps of the same scale: `--primary`
gray-1000, `--secondary` and `--accent` gray-100, `--popover` the contrast ground in dark; the
sidebar's are the page's own (background, foreground, border, ring); the charts' are gray-1000,
900 and 800, as Vercel's are.

The rules that are ours, whatever the values:

- **Type.** Geist Sans and Geist Mono, from the package `geist`, nothing fetched from anyone.
  Sizes follow the person's own browser size, so a browser's zoom always works (WCAG 1.4.4);
  nothing is smaller than 13. Tabular figures for what is compared down a column.
- **Dark.** It follows the computer's setting (`next-themes`, `system`), with no switch and no
  flash.
- **Contrast.** Words at least 4.5 to 1 on their ground, large words, structural edges and the
  focus ring 3 to 1 (WCAG 1.4.3, 1.4.11): a target for the new values, to be measured when they
  are set.
- **States.** Under 300 ms nothing is shown; then a placeholder of the content's own shape. An
  empty place says what is so and the next step in one line. Times are relative while recent and
  a date after 30 days, the full date on the element.
- **Motion.** 120 ms for feedback, 200 ms for what opens, 300 ms for a page's fade, one easing
  (`cubic-bezier(0.2, 0, 0, 1)`), only opacity and transform; nothing under
  `prefers-reduced-motion`. One decorative exception moves by itself: the rim light of the
  landing page's large mark drifts round its edge like a lighthouse beam, about once in 14
  seconds, in CSS alone (a registered `--beam` angle in `globals.css`), still under
  `prefers-reduced-motion`.
- **Pricing.** Three panels of one height, every tier answering the same things in the same
  order; "Coming soon" where a button would be.

## How it is made

*Decided, to build:* shadcn/ui on the UI SDK, as `docs/spec.md`, "The window", says. The
stylesheet, `apps/web/app/globals.css`, is shadcn's own CSS and the theme's variables. It is
one Next.js layout (`apps/web/app/(window)/layout.tsx`), so the pages under it are swapped in
place.

Until then the window in the repository is the earlier one: the UI SDK's parts styled by hand in
Tailwind CSS, a theme of its own held by `apps/web/lib/look.test.ts`, one bar across the top.

The mark is the logo, a plain square with sharp corners, nothing drawn in it and no rounding
(decided 2026-12-07, sharp since 2026-12-08): in the window `apps/web/components/mark.tsx`, a square span the way
shadcn's sidebar blocks draw a brand mark, and elsewhere `apps/web/app/icon.svg`; black on a
light ground and white on a dark one.
Beside the name it is the lockup, at the sidebar's head and on the loading and error screens.
In the bar of whoever has not signed in the mark stands alone, a brand without a wordmark: the
name is the link's label and the tab's title. `apps/web/scripts/draw-marks.ts` draws the browser's icons,
the home screen's icon and the picture a shared link shows from it. The MCP server names the
same drawing as its icon. The name is written LobotoRoboto wherever a person reads it, and
`lobotoroboto` in what a machine reads.

Inside `apps/web`: `components/ui/` holds shadcn's components and blocks as the CLI brings them, and
`components/` the screens assembled from them (the shell, the landing page and the
sign-in, Home, the list of models, a model's repository page,
the chain and its proof, the questions that wait, the change report, and the pages for settings,
the guide and the rules of use); `lib/` holds what it reads and says, each part tested without
a browser; `app/api/` is the door and the few addresses the window needs; `app/oauth/` and
`app/connect/` are the sign-in of an agent; and `e2e/` are the checks that drive it all in a
real browser, `e2e/agent.ts` among them, a scripted agent that goes the whole way through the
tools.
