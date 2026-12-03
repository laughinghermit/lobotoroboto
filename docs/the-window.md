# The window

What the read-only web page shows, how it is made, and what may be pressed in it.

The window shows the proof of every change to your models (change control for AI models):
your agent changes a model, and the window shows that the change was tested, approved and can
be taken back. It is a premium single-page app with a code host's look, and nothing opens on
top of it: a faintly tinted ground under white panels with a soft edge, in the logo's navy ink,
and one bar across the top of every screen. At the bar's left the logo and the name stand together; they are Home, and lead
to `/`. Then come at most three tabs, Models, Guide and Settings (fewer before you have signed
in and agreed to the rules of use), and your name at the right. Moving between them never
reloads the page and never redraws the bar. One unit sizes its letters, its room and its buttons alike: the person's own browser size (16 where
they set none) up to 1,280 wide, growing gently after that to about 17 at 1,920, and no more. Words are set in Geist Sans, and what a
machine names or compares (a model's name, a hash, a data set, a diff, a measure before and
after) in Geist Mono.

**The landing page** is `/` for whoever is not signed in: one page that scrolls as one under
the bar, in the window's own look, its parts told apart by room, a heading and a fine rule.
Its top is the first screen, and it carries the page's three values in their order (the owner's
word, 2026-12-02: "this allows collaborative work by fine-tuning with LoRA AI models the same
[way] people work on repos collaboratively ... And this also provides the change control also
... and the auditability"), in Alex Hormozi's manner (the owner's word, 2026-12-02), true and
blunt: a small line naming the north, "Change control for AI models.", over the headline "Work
on AI models like a repo."; the lead, the pain and then the outcome: "You fine-tune a model and
something else breaks. Nobody knows what changed. You can't undo it, and you can't show your
client what you did. Now your team branches, commits, reviews, merges and reverts a model's
weights like code. Every change is tested before and after, waits for your yes and can be
undone. Every commit is hashed into a log anyone can check."; the one button to sign in with
the word for whoever moves off OpenAI beside it, and, beside them, one change to
`Qwen/Qwen3-0.6B` as its history tells it: the request, the plan, the yes, the commit with its
proof and one answer before and after, and then the hand-over, "Share a report of this change
with my client." and the agent's line that it shared a change report of that commit. That
first screen is the page's one telling of a change; nothing beneath says it again. Right
beneath it, two reasons side by side, each heading what it answers: "You just say it to your
agent" (add one server, describe the change in plain words; no training scripts, no machine
learning setup) and "It works with any kind of AI" (the kinds; the guide names
each). Then one row of four close-ups of the real window, the same size, each one thing large enough to
read at a glance, with a caption: the person's yes and the commit it made ("Nothing changes
without your yes."), two tests and their verdicts ("Tested before and after, in plain
words."), the revert ("Undo any change, byte for byte."), and the head of a change report
("Hand your client the proof.", with the link "Open a sample report"). Four across from 1,400
wide, two by two below that, one above the other in a narrow window; each with a fine edge,
and nothing opens on top of them. Then the offer, "Start free. Leave with everything.", with
one line that it is yours: open source, $0 on your own machine, in your own Hugging Face
account, and your model and its log leave with you any time: the three tiers as three panels, the page's one place with cards, because a tier is
picked: the same height on the grid, four columns each, a fine edge and the medium corner,
the same room inside, no ground and no shadow. Your own copy (free), Individual and Team, the
fullest, its edge in the ink and one short line over its list, each with its price, whom it
is for and a short list, the two hosted ones saying "Coming soon" in a note's ink and holding
no button; under them, on the content's edge: "Until then, the hosted service is free. You pay
Hugging Face for the GPU you use, by the minute." The page ends in one part of two halves
sharing a top line: at the left the closing call ("Prove your next change.", the same button,
the rules of use), at the right where the name comes from, its small heading over its lines;
and under it the page's last line, a fine rule over the small lockup and plain links in a
note's ink (GitHub where the build names it, Guide, Rules of use, Apache-2.0). The sample report, at `/report/sample`, is the report's own page with a real record of
a made-up team, its one line saying it is a sample. The page
names prices only in Pricing, and claims nothing that is not true today: what a tier that is
coming soon will give is said only inside that tier. Its sign-in
buttons sign in at once, the fewest steps.

**Signing in** is Hugging Face's own: no password, no email and no code. The sign-in page, at
`/sign-in` and wherever a page needs a person signed in (Models, Settings, letting an agent in,
a report opened as its owner), holds one heading, one sentence, the button "Sign in with Hugging
Face", what Hugging Face will ask them to agree to, and the link to the rules of use; signing in
brings them back to the page they were on. Signing out, in Settings or before the rules,
brings them to the landing page at `/`, address and bar together, without loading the page anew.

**Home** is what needs you now, from the top of the page, on two parts: at the left what waits
for your answer, in full, ending "Answer it in your agent.", or "Nothing waits for you." with
the one line to say to your agent next; at the right your latest changes across your models,
newest first, each with what came of it (its hash, the model, what was done, how its tests
went, your yes, whether it can be reverted) and leading to its model. With no model yet, it
says how to connect your agent, on the same two parts.

**Models.** Your models and branches, grouped by whose repository on Hugging Face each comes from, your own first,
then each organization's under its name: a team is an organization on Hugging Face, and
LobotoRoboto keeps no teams of its own. Each model has one mark: a green ✓ where its newest
commit's tests pass, an amber ! where a check found something, a blue ● where it waits for your
yes, and a ring while work runs. Words stand beside a name only where you are needed. Each model is one row across the page,
a repository: its name, where it comes from, its commits, how its tests stand and its last
change. A row leads to its page; nothing is picked by itself.

**A model's page** is a repository page, as on a code host: its name, one About line (the kind
of AI, its size, the model it came from at its revision, its license) and one line of counts
(commits, branches, tags, the tests that stand). Three tabs beneath, on the page itself:
**Commits**, newest first, one row each (the small rounded square drawn from the logo's face,
the short hash, what was done in one plain sentence, a tag where one names it, how its tests
went or that it was reverted, the time), with what waits for you or works on a GPU first and
the clone from the Hub last, which says every hash chains back to it. A commit opens in place,
at its own address (`/models/<id>/commits/<hash>`), to what you asked, before and after (what
the model gave before and gives now), how its tests went, your yes, and whether it can be
reverted; one fold, "Details", holds the rest: the hash and its parent, what it was trained on,
how well it learned, where in the model (the strip of layers, in one sentence), what it spent,
the report, and how the change went, told as a chat. **Branches** lists its branches, each with
where it stands ("2 commits ahead, not merged"), and its tags. **Audit** says whether the record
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
the window answers nothing, so the tabs and the list of models are ink: the tab you are on is
underlined in ink, and the model you picked has a soft ground. Green is done and as it should be, amber is what a
check found, red cannot be taken back.

What is pressed in the window is little, and is only what is yours alone there: signing in and
out, agreeing to the rules of use, letting an agent in and removing one, and picking a paid plan.
What is yours alone to answer is answered in the form your agent's app shows, never in the window
and never by a typed yes: committing a change that refuses less, or after which what the model
gives to a test that must refuse moved, and deleting the account (ask your agent; Settings says
so). What the model gave to those tests is read on the model's page, in place, under one line
that opens it, by you alone. How to connect your agent is said once, on the first screen of a
person with no model; the guide lists what you can say to it once it is connected, in a ruled
grid with one cell for each part (prove, undo, work as a team, change, start): three columns on a
wide screen, two on a laptop's, one in a narrow window, the cells parted by fine rules and never
boxed; and under the grid, parted by a fine rule, which AI it works for: any AI that LoRA can
fine-tune, as Hugging Face groups them, one plain line each. A person who has signed in never
sees the landing page, so this is where they recognise theirs.

**One layout.** Every page stands on one content width, the bar's too: the window less a
gutter at each side, at most 90 units, so the lockup and the name at the bar's ends are the
edges of every page beneath. On it lies one grid of twelve columns with a gap of 2 units,
from 1,100 wide. Pages part in halves (six columns and six): the first screen's words and its
sample, each part of the landing page and of Settings (its heading and why at the left, its
lines at the right), the sign-in, and Home's two parts; the guide as one ruled grid; the rules of use on four columns and eight; Models' list and a
model's commits across all twelve. A rule between
columns stands in the middle of their gap. Lines of reading keep one measure, about 66
letters. Room comes from one scale, as the design system below says, with a rule in the middle
of the room it parts.

## Design system

One system that every page follows (the owner's word, 2026-12-02: "a good design system based
on data online ... everything needs to be coherent and make sense"). Its measures stand at the
top of `apps/web/app/globals.css` and `apps/web/lib/look.test.ts` holds them.

- **Type.** The unit is never sized by the window alone, so a browser's zoom always works
  (WCAG 1.4.4, failure F94): it is the person's own size (16) up to 1,280 wide and grows to at
  most 17 at 1,920. Five sizes, size on line: 13 on 20 (notes, times), 16 on 26 (body), 20 on 28
  (part headings), 28 on 34 (page titles), 48 on 52 (the landing's headline only); the mono a
  step smaller than the words beside it, as Geist pairs them (USWDS, Baymard, Vercel's Geist).
  A line of reading is about 66 letters and never over 75.
- **Room and layout.** One scale: 4, 8, 12, 16, 24, 32, 48, 64, 96 (Carbon's, on Primer's grid
  of 4). Within a part 8 to 16; a heading to its content 16; blocks of a part 32; parts 64; a
  page's top room under the bar 48; the landing's bands 96. One content width, at most 1,280,
  centred, with 40 at each side at 1,280 and at least 64 beyond; twelve columns with gaps of 32.
  Every page uses its columns: no right half left empty at 1,920, nothing centred down the page
  (WCAG reflow). Corners 4 for marks and chips, 8 for buttons and panels, 12 for pictures, and
  round for pills; lines 1.
- **Surfaces** (the owner's word, 2026-12-03: "it looks too like a white paper ... kind of
  like a pseudo GitLab, pseudo GitHub"). A faintly tinted canvas under white panels with a soft
  edge of 1 and a corner of 8, and no shadow anywhere: the panel is told by its ground and its
  edge alone (Primer's colour and size primitives: canvas, default and inset grounds, a muted
  border, corners of 6 to 12). A list, and what belongs together, sits in a panel whose first
  row is a tinted header (a list's name, its counts, how it stands at the right); its rows are
  divided by the soft edge and take a ground when pointed at; what is opened in place is a
  tinted inset. The soft edge is for what is decorative; what is pressed, and the focus ring,
  keep the edge of 3 to 1 (WCAG 1.4.11). Flat pages with weak cues cost people time on dense
  screens, and what looks better is judged as working better (Nielsen Norman Group, "Flat UI
  elements attract less attention and cause uncertainty", and on the aesthetic-usability
  effect).
- **Pills, chips and counters.** A status is a pill: its word in its colour's ink on that
  colour's pale ground, the meaning unchanged (green done, amber found, blue yours, grey a plain
  state such as reverted or merged); a tag is a small outlined pill; a hash, a revision and a
  machine's name are mono chips on a neutral ground; a tab's count is a counter (Primer's Label
  and CounterLabel; Pajamas' badge rule, "match the variant to the meaning"). Icons stand
  beside labels, in the line's own colour, hidden from a reader of the page, one family
  (Lucide), never alone where a word is needed.
- **Dark.** The window follows the computer's setting (`prefers-color-scheme`), with no switch:
  light by default, dark where it is asked for, with no flash and with form controls and
  scrollbars following (Nielsen Norman Group, "Dark mode vs. light mode"). Every colour has its
  dark value, from Radix Colors' twelve steps (each step has one job: grounds 1 and 2, the
  grounds of parts 3 to 5, edges 6 to 8, solid 9 and 10, words 11 and 12), copied as data and
  tuned to the navy ink; the pairs below hold in both.
- **Colour and contrast.** Words at least 4.5 to 1 on their ground, the note's ink included;
  large words 3 to 1; edges that carry structure and the focus ring 3 to 1; focus is a ring of 2
  set 2 off, on `:focus-visible` (WCAG 1.4.3, 1.4.11, 2.4.13). Whatever is pressed is at least
  32 high. Each colour keeps its one meaning.
- **States.** Under 300 ms nothing is shown; then a placeholder of the content's own shape, held
  at least 300 ms; a small moving mark only for one small part; work that can pass 10 s says how
  far along it is; layout shifts under 0.1 (NN/g response times, web.dev CLS). An empty place
  says what is so, what would fill it, and the next step in one line. Times are relative while
  recent and a date after 30 days, the full date on the element.
- **Pricing.** Three panels of one height: the price, whom it is for, then five to seven short
  rows, every tier answering the same things in the same order (models, where it trains, who
  pays the GPU, the record, sharing); "Coming soon" where a button would be; Team told by its
  edge and one line (NN/g comparison tables).
- **The landing page.** People look most at the first screen and read about a quarter of the
  words: one headline of about ten words, the three values, one main button and the real window
  in the first screen at 1,920 by 1,080; headings that begin with what they say; the page as
  short as its story (NN/g on scrolling, the F-pattern and how little people read).
- **Long reading.** The rules of use have a contents column that stays in view, "On this page",
  with the section being read marked (NN/g on tables of contents).
- **Motion.** 120 ms for feedback, 200 ms for what opens in place, 300 ms for a page's fade, one
  easing (`cubic-bezier(0.2, 0, 0, 1)`), only opacity and transform; for whoever asks for less
  motion, a fade of at most 100 ms or nothing (NN/g, MDN, Vercel's guidelines).

## How it is made

The window is made of the UI SDK's parts wherever it brings them: its tabs for the bar (each
a link, the selection following the address), its navigation menu for the list of models, its
timeline for a history, its collapsibles for what opens in place, its separators, its avatar,
its progress for the loading line, its buttons and its one checkbox. Its two faces are Geist
Sans and Geist Mono, whose files come inside the package `geist`, so nothing is fetched from
anyone. It is one Next.js layout (`apps/web/app/(window)/layout.tsx`) that holds the bar, so the
pages under it are swapped in place. Its look is written in Tailwind CSS: the measures (the
unit that follows the window, the two faces in five sizes, the room, the three corners, the
colours and what each means, and the motion) are its theme, declared once at the top of
`apps/web/app/globals.css` (Tailwind's own scales are switched off, so a class outside the
design does not exist); the components carry utilities made from it, the shared ones written
once in `apps/web/components/looks.ts`; and the few rules that depend on what stands beside a
part are a short set of classes in the same stylesheet. `apps/web/lib/look.test.ts` holds the
theme, the stylesheet and every class the components use to the rules written at the top of
`globals.css`, and lists what may be blue at rest.

The mark is one drawing (`apps/web/app/icon.svg`); `apps/web/scripts/draw-marks.ts` draws its
browser icons and the home screen's icon from it, each cropped to the mark's own outline, and
the picture a shared link shows: the logo and the name together, as the bar has them. The MCP server names the same drawing as its icon. The name is written
LobotoRoboto wherever a person reads it, and `lobotoroboto` in what a machine reads.

Inside `apps/web`: `components/` is the window (its shell and bar, the landing page and the
sign-in, Home, the list of models, a model's repository page,
the chain and its proof, the questions that wait, the change report, and the pages for settings,
the guide and the rules of use); `lib/` holds what it reads and says, each part tested without
a browser; `app/api/` is the door and the few addresses the window needs; `app/oauth/` and
`app/connect/` are the sign-in of an agent; and `e2e/` are the checks that drive it all in a
real browser, `e2e/agent.ts` among them, a scripted agent that goes the whole way through the
tools.
