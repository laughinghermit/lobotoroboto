---
name: lobotoroboto-design
description: "Make anything LobotoRoboto shows a person look and read as LobotoRoboto made it: the
  window, the landing page and other outside pages, a change report, the picture a shared link
  shows, and the screens shown while the window loads or fails. Load it before building or
  restyling any of them."
metadata:
  version: "2.0.0"
---

# Designing for LobotoRoboto

*Decided, to build* (the owner's word, 2026-12-07). The look is Vercel's design.md (read in full
on 2026-12-07): its values, its composition rules and its structure, copied as closely as can be
onto shadcn/ui's CSS variables. Never Vercel's logo, wordmark or prose. A value marked
**(Vercel)** is copied from its page; one marked **(ours)** is LobotoRoboto's own. The window in
the repository keeps its earlier look until it is rebuilt (`docs/spec.md`, "The window").

Use it as LobotoRoboto's designer and editor would: decide what the piece is for, then shape its
words and its layout together. Restyling a pile of parts is not the job.

## Brand context

LobotoRoboto is a repository for your AI model. A team works on a model the way it works on code:
it branches, commits, reviews, merges and reverts the model's weights through its own agent. Every
change is tested before and after, waits for the person's yes, can be undone, and is hashed into a
log anyone can check. It is open source, made by Laughing Hermit.

The voice is a developer's tool. Plain words in short sentences. Git's own words wherever git has
one: clone, commit, staged, revert, log, diff, branch, tag, merge, push. Where git has none, a
plain word of our own: the yes, a test, a check-up, a finding, a fact. Say what the product does
with a verb and its object; no hype, no exclamation marks, no rhetorical questions, no em dashes.
The name is written LobotoRoboto wherever a person reads it, and `lobotoroboto` only where a
machine reads it.

Every piece shares one language: Geist, a monochrome palette, one grid, real records as the only
imagery, and restraint. What changes between the window, a report and a shared picture is scale
and density, never the language.

## Choose the artifact and its canvas

| Artifact | Where it is seen | What leads | Canvas section |
| --- | --- | --- | --- |
| The window (Home, Models, a model's page, Guide, Settings, sign-in) | At a desk, in a desktop browser, beside the person's agent | What waits for the person, then what changed | The window |
| Landing page, sample report page, rules of use | A visitor arrives cold and decides in seconds | What it does, the one action, real proof | Outside pages |
| A change report | Read alone, printed or handed to a client or an auditor | The commit, what changed, its tests, the yes | Documents |
| The picture a shared link shows | Small, in a feed or a chat | One statement and the lockup | Fixed graphics |
| Loading and error screens | For a moment, while the window starts or fails | The lockup and one plain line | The window |

Take the shared system below, then the one canvas section that fits. Never carry one canvas's
habits to another: a report is not a landing page, and the window is not a campaign.

## Priority order

When rules pull apart, keep them in this order:

1. `AGENTS.md`, "The window" and "Everywhere": what the window may hold and do (the few buttons,
   one meaning per colour, no facts listed, desktop first, dark by the system, reduced motion,
   zoom).
2. The facts of the record: hashes, counts, verdicts, prices, dates. Never round, soften or invent.
3. shadcn/ui's own components and blocks, as its CLI brings them: where its intended way and a
   look in this file disagree, shadcn's wins, and this file sets only the variables' values.
4. This file, for the look of every artifact.
5. `docs/the-window.md` and `docs/spec.md`, section 7, for what each screen holds and does.

## Work with the project

The window is Next.js, shadcn/ui on the UI SDK (`AGENTS.md`, "Tools"). Its components and blocks
sit unedited in `apps/web/components/ui/`; a screen is assembly, with props only. The look lives
in one place: the values of shadcn's CSS variables in `apps/web/app/globals.css`, set from
"Foundation values" below (the map is in `docs/the-window.md`, "Design system"), with the few
type tokens Tailwind's theme holds beside them: Geist's features, the heading weight
(`font-title`, 450) and tracking by size (`tracking-display`, `tracking-title`,
`tracking-heading`). Add no font
service, icon kit, chart library or stock picture: the faces come in the `geist` package, the
icons with shadcn.

## Work in passes

### Frame the job

Before drawing, settle in private: who looks at this, where, and what must they decide or do;
what is the strongest true answer; which record proves it; what limit changes how it reads. Keep
the decision path in plain words a person good with AI but not technical can repeat. Keep the
exact terms (hash, recipe, data set name) in the parts meant for checking.

Every part must answer a new question. A thing is said once, in one place (`AGENTS.md`,
"Everywhere"). A count is said once, in words.

### Choose the composition

The first screen is the argument. On a model's page that is what waits and what runs; on the
landing page it is the result it promises, the one button and the link to a real sample
report. Give each view one focal object, one main action and at most one second **(Vercel)**;
keep the rest quieter. Pick geometry before parts: rows for peers, a before beside an after for a
change, a sequence for a history, a table for exact lookup. Squint: the lead should still be
plain.

### Apply the visual system

#### The lockup and the mark

The mark is a plain square with sharp corners, nothing drawn in it and no rounding, as Vercel's
triangle is sharp **(ours**, decided 2026-12-07, sharp since 2026-12-08, drawn in
`apps/web/app/icon.svg` and, in the window, as shadcn's sidebar blocks draw a brand mark: a
square span, `rounded-none`, filled with the foreground; buttons and the rest keep shadcn's
rounding): black on a light ground and white on a dark one, following the
computer's setting. Beside it the name, in 14 semibold with tight tracking. Its discipline
is Vercel's for its own mark **(Vercel)**: draw it only from that file, never recolour, reshape
or redraw it, never put it in a tile, and let the ground choose its light or dark form. The mark
and the name stand together as one lockup wherever the brand shows, once in a view, with one
exception: in the bar across the top of a page (the header of whoever has not signed in) the
mark stands alone, at 20, as a brand without a wordmark does in its bar **(Vercel's style, not
its mark)**: no name beside it and no plate around it, the navigation 24 to its right. There the
name is the link's label (read by a screen reader and the agent's bridge) and the tab's title.

#### Grid and alignment

**(Vercel)** Content up to 1,200 wide (1,400 on outside pages), with 24 at each side. Twelve
columns with a gap of 24; six from 600 to 1,000 wide; four below 600. Reading text holds 60 to
68 letters; tables, diffs and histories may take all twelve columns. Every object sits on a
shared edge, grid line or first baseline. A large empty area left by a half-filled row is a
fault: rebalance or stack.

#### Type and rhythm

Two faces. Geist Sans for every word. Geist Mono only for what a machine names or compares: a
model's name, a hash, a data set's name, a diff, a measure before and after, a code to type
**(ours)**. Set the name in mono, not its whole sentence. Figures compared down a column are
tabular **(Vercel)**.

Sizes come only from the scale below **(Vercel)**. Body weight is 400, headings 450, labels and
emphasis 500, 600 rarely. Geist is set with its features `"rlig" 1, "calt" 0, "ss11" 1`, as
Vercel's stylesheet sets them **(Vercel)**. Headings are sentence case and state the point; no capitals for labels,
no eyebrows, no decorative numbers; one `h1` a page. Nothing is smaller than 13 **(ours)**.

Room is the first sign of structure. Every distance is a step of the spacing scale. Pick one
distance per relationship (inside a unit, between items, between groups, between sections) and
hold it everywhere: 8 to 16 inside a group, 24 to 32 between groups, 32 to 48 between sections,
and 64 only for a true chapter break **(Vercel)**. A heading has at least twice as much room
above it as below it. A caption sits
nearer its object than anything else.

#### Colour, surfaces and edges

Design in black, white and grey; colour carries meaning or nothing, and always comes with a word
or a mark **(Vercel)**. Each colour means one thing **(ours,** `AGENTS.md`**)**: blue is the
person's to press or waits for them; green is done and as it should be; amber is what a check
found; red cannot be taken back. Moving around answers nothing, so navigation and the list of
models are ink.

**(Vercel)** Earn each surface: no card around every item, no nested panels. Edges are 1 pixel
hairlines. No gradients, glows, blobs, textures, grid backgrounds, glass or ornamental shadows.
One exception, the owner's word (2026-12-07): the landing page's large mark stands on one soft
glow, as vercel.com's mark does, with a rim light that drifts round it (see "Motion").
A shadow or a dimmed backdrop appears only where a shadcn overlay brings it.

#### Evidence

A change reads as behaviour: what the model gave before and gives now, in plain text. Never
numbers taken from the weights, never the names of their parts, and never the word "tensor" in
the window (`AGENTS.md`). Tests are told as counts ("12 tests, 11 pass, 1 changed"), never as a
list of their words; facts are never listed in the window.

Tables use a real `<table>`, cells padded 10 by 12, rows parted by subtle hairlines, heads at
weight 500 in the secondary text, numbers right-aligned **(Vercel)**. Use a chart only when it is
faster than a table: monochrome, its marks square **(Vercel)**. Never invent a state, a number, a
hash or a date: show a real record or nothing.

#### Corners

**(Vercel)** 6 for controls, 8 for surfaces (a block of code among them), 4 for inline code
(Vercel's stylesheet). A status mark (a dot, a status pill
with its word) is round **(ours)**: it tells a state, never metadata; Vercel's rule of no badge
pills for metadata holds for everything else.

#### Icons and media

Icons only where they earn it, each beside its word, one size and one stroke, hidden from a
screen reader; no icon tiles, no decorative icons **(Vercel)**. Pictures are the real window or a
real record, never stock art or invented screens.

#### Motion

**(ours)** Default to stillness. Motion answers what the person did: 120 ms for a press, 200 ms
for what opens, 300 ms for a page's fade, on one easing (`cubic-bezier(0.2, 0, 0, 1)`), only
opacity and transform. Nothing moves by itself but the dot of what waits for the person, the dot
of a job at work, the loading screen, and one decorative exception (the owner's word,
2026-12-08): the rim light on the landing page's large mark drifts slowly round its edge like a
lighthouse beam, about once in 14 seconds, drawn in CSS alone. Under `prefers-reduced-motion`
nothing moves, and the beam stands still.

#### Light and dark

The window and every page follow the computer's setting (`next-themes`, `system`), with no
switch **(Vercel** and ours**)**. Both themes hold the same hierarchy. A fixed graphic cannot
follow its viewer: it keeps the light.

### Apply the canvas

#### The window

A premium, minimal single-page app for a desktop browser. Nothing is designed for a phone, but a
narrow window still reflows without clipping.

- **Shell.** shadcn's own sidebar block, from the registry: the lockup at its head (it is Home),
  Models, Guide and Settings, the person's name. Moving between pages never reloads the page.
- **Surfaces.** The page and the shell share the primary background; the secondary background
  is a head row, a chip, the "before" of a diff. A card is contained only where it earns it:
  1 hairline, corner 8, padding 24 **(Vercel)**.
- **Controls.** shadcn's button, 36 high, corner 6, padding 7 by 16 **(Vercel)**. It begins with
  its verb. A page's main button is blue **(ours)**; one that only asks is plain with a hairline;
  red is the yes to what cannot be taken back. The window holds only the buttons `AGENTS.md`
  names.
- **Overlays.** What shadcn's components and blocks bring (a dropdown menu, a tooltip, a sheet,
  a dialog) is allowed where they bring it; nothing is added to them.
- **States.** A part that waits keeps its room and shape; under 300 ms nothing is shown. An empty
  place says what is so and the next step in one line. What is missing is said in a note's ink,
  never red.
- **Loading and error screens.** The lockup and one plain line, centred on the primary
  background.

#### Outside pages: the landing page, the sample report, the rules of use

A visitor decides in seconds. Show what LobotoRoboto does, prove it with a real change, make the
next step plain. Energy comes from scale and plain words, never adjectives or effects.

- **Header (Vercel).** 64 high: the mark alone at the left (it is Home, named LobotoRoboto by
  its label), the links 24 to its right in the muted ink, at most five, one main action at the
  right.
- **First screen.** About one screen tall, in three zones on one row: at the left the headline,
  one short line and the one button with a link to a real sample report; in the centre the large
  mark; at the right three short lines of what the reader gets. All of it visible without
  scrolling at 1,440 by 900. The headline says what changes for the reader, in about ten words.
- **Proof.** Beneath it, parts in Vercel's pattern: a headline, a framed picture of the real
  window on a sample model, captioned so (1 hairline, corner 8, light and dark), one plain line of proof and four short
  names of what it holds. No customer logos, counts or quotes: there are no customers yet, and
  none is invented.
- **Scale (Vercel).** The first screen's headline 64 on a desktop and 40 in a narrow window, at
  line-height 1 and tracking -0.06em; section headings 48 to 56 on a desktop and 32 narrow. The
  first screen's line 18 to 20 in secondary text. Body 16/24.
- **Layout (Vercel).** Content up to 1,400 with 24 at each side on outside pages (the landing
  page, the guide, the rules of use, the sign-in screen), the header with it; 1,200 inside.
  Twelve columns, gaps of 24. Sections 96 to 120 apart on a desktop, 64 in a narrow window.
  Sections parted by room or one hairline, never by bands of colour; peers in a ruled grid, not
  in cards. The tiers of a price are the one place with cards, because a tier is picked.
- **Foot (Vercel).** Twelve columns: the small lockup and plain links.

#### Documents: the change report

Read alone and checked. It names the model and the commit, what changed, each test with its
verdict, who approved it and when, the spend, the text its hash was made of, and how to revert it
(`docs/the-window.md`). It never shows what the model answered.

- Lockup at the left of its head; at most two true fields at the right (the model, the date).
- Reading text near 60 to 68 letters; tables at full width. No call to action. It prints cleanly,
  and on screen it follows the reader's theme.

#### Fixed graphics: the shared-link picture

- 1,200 by 630, one solid ground (background-100 or 200) with type in its primary text colour.
  It keeps the light.
- A margin of about 64. The lockup at the top left; one headline beneath it, at most three lines,
  tracking -0.06em. Nothing under 24. It must still read at a third of its size.
- No photograph, gradient, accent colour or invented screen.

### Inspect and revise

Look at the real result at its real size: pages at 1,920 and 1,440 wide and in a narrow window,
in light and dark; the picture at full and a third size. Check: is the lockup plain and the lead
obvious; can a non-technical person repeat the point; is there one focal object per view; does
the evidence prove the claim; can any edge, pill, icon, colour or paragraph go without losing
meaning. Fix the largest fault, look again, repeat.

## Reject these reflexes

- A component or block edited by hand, or a part drawn where shadcn brings one.
- Cards around every part, cards inside cards, or borders that patch weak hierarchy.
- A new button in the window, or a form with blanks to fill in.
- Facts listed in the window, tests listed by their words, or a fact shortened.
- The word "tensor", weights, layer names or numbers from weights in the window.
- Phone layouts, bottom bars, or anything sized for a thumb first.
- A theme switch.
- Colour without one meaning; red for something missing; navigation or model names in blue.
- Capital-letter eyebrows, decorative numbers, em dashes, hype words.
- Gradients, glows, glass, textures, ornamental shadows.
- Icon tiles, decorative icons, an icon without its word.
- Tiny grey text to fit more in; sizes off the scale.
- Invented screens, numbers, hashes or dates.
- Vercel's logo, wordmark or sentences.
- The same thing said twice, in two places.

## Foundation values

Sizes are in pixels at a browser size of 16, written in rem in code, so a person's own size and
zoom move them. Only a hairline is written in pixels. Each value goes into the shadcn variable
`docs/the-window.md`, "Design system", names.

| Part (Vercel) | Light | Dark | Role |
| --- | --- | --- | --- |
| background-100 | `#ffffff` | `#000000` | the page, the shell |
| background-200 | `oklch(0.984 0 0)` | `oklch(0.027 0 0)` | head rows, chips, the "before" of a diff |
| text-primary (gray-1000) | `oklch(0.205 0 0)` | `oklch(0.946 0 0)` | words |
| text-secondary (gray-900) | `oklch(0.42 0 0)` | `oklch(0.706 0 0)` | what is said beside |
| border-subtle (gray-alpha-300) | black at 0.1 | white at 0.13 | hairlines, row rules |
| border-default (gray-alpha-400) | black at 0.08 | white at 0.14 | a control's edge, an input |
| border-strong (gray-alpha-700) | black at 0.44 | white at 0.54 | an input under the pointer |
| contrast ground | `oklch(0.205 0 0)`, text `oklch(0.946 0 0)` | the same | one inverted band, rarely |

Grays, lightness only (light / dark): 100 .961/.218; 200 .94/.239; 300 .925/.281; 400 .937/.301;
500 .836/.39; 600 .732/.623; 700 .65/.65; 800 .59/.59; 900 .42/.706; 1000 .205/.946.

Status colours: Vercel's hues, our one meaning each. Each is its ink on its pale step (100), with
a word beside it.

| Status (ours) | Vercel's role and step | Light ink | Dark ink | Pale, light / dark |
| --- | --- | --- | --- | --- |
| Blue: to press, or waits for the person; also the focus ring | info, blue-900 for its words (ours, for AA; Vercel's info is blue-700); focus 700 / 900 | `oklch(53.18% 0.2399 256.99)`; focus `oklch(57.61% 0.2508 258.23)` | `oklch(71.7% 0.1648 250.794)`, also the focus | `oklch(97.32% 0.0141 251.56)` / `oklch(22.17% 0.069 259.89)` |
| Green: done, as it should be | success, green-900 | `oklch(51.75% 0.1453 147.65)` | `oklch(73.1% 0.2158 148.29)` | `oklch(97.59% 0.0289 145.42)` / `oklch(23.09% 0.0716 149.68)` |
| Amber: what a check found | warning, amber-900 | `oklch(52.79% 0.1496 54.65)` | `oklch(77.21% 0.1991 64.28)` | `oklch(97.48% 0.0331 85.79)` / `oklch(22.46% 0.0538 76.04)` |
| Red: cannot be taken back | error, red-900 for its words (ours, for AA; Vercel's error is red-700) | `oklch(54.99% 0.232 25.29)` | `oklch(69.96% 0.2136 22.03)` | (none) |

| Scale | Values |
| --- | --- |
| Headings, size/leading (Vercel) | 72/72, 64/64, 56/56, 48/56 (display), 40/48 (page title): -0.06em; 32/40 (title), 24/32 (section): -0.04em; 20/26 (subsection), 16/24: -0.02em |
| Text, size/leading (Vercel) | 20/36 and 18/28 for a first screen's line and a lede; body 16/24; compact 14/20; label 13/18 |
| Controls and code (Vercel) | controls 14/20 at 500; inline code 0.875em; a block of code 13 on 1.55 |
| Weights (Vercel) | 400 body, 450 headings, 500 labels and emphasis, 600 rarely |
| Spacing (Vercel) | 4, 8, 12, 16, 20, 24, 32, 40, 48, 64; 96 and 120 for an outside page's sections |
| Corners (Vercel) | 6 controls, 8 surfaces and blocks of code, 4 inline code; round for a state (ours) |
| Lines (Vercel) | 1 for hairlines; focus ring 2, set 3 off |
| Heights (Vercel) | header 64; controls 36 (44 under a finger) |
| Width (Vercel) | content up to 1,200 (1,400 on outside pages), 24 at each side; reading 68 letters |
| Grid (Vercel) | 12 columns, gap 24; 6 from 600 to 1,000; 4 below 600 |
| Motion (ours) | 120, 200, 300 ms; `cubic-bezier(0.2, 0, 0, 1)` |

## Accessibility and responsive behaviour

- Landmarks, one `h1`, headings in order, real controls and tables, names for everything that
  can be pressed, text for every chart. Reading order is source order.
- WCAG AA **(Vercel)**, in WCAG's own measures: words at least 4.5 to 1 on their ground; large
  words, structural edges and the focus ring 3 to 1. Measured when a value is set.
- Focus is a visible ring on `:focus-visible`. Colour is never the only cue. Under forced colours,
  edges take `CanvasText` **(Vercel)**.
- Zoom always works: sizes follow the person's own browser size, never the window's width alone.
- `prefers-reduced-motion`: nothing moves.
- A table, diff or code block that is too wide scrolls inside its own box; the page never clips
  it.
- An agent in the person's browser reads the window but presses only what `AGENTS.md` allows;
  what is the person's alone is marked for them (`data-agent-confirm`), and what a model gave to
  a test that must refuse is hidden from it (`data-agent-hidden`).
