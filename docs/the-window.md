# The window

What the read-only web page shows, how it is made, and what may be pressed in it.

The window shows the proof of every change to your models (change control for AI models):
your agent changes a model, and the window shows that the change was tested, approved and can
be taken back. It is a premium, minimal single-page app, and nothing opens on top of it: one
white surface in the logo's navy ink, fine rules and much room, and one bar across the top of
every screen. At the bar's left the logo and the name stand together; they are Home, and lead
to `/`. Then come at most three tabs, Models, Guide and Settings (fewer before you have signed
in and agreed to the rules of use), and your name at the right. Moving between them never
reloads the page and never redraws the bar. One unit, a hundredth of the window's width,
sizes its letters, its room and its buttons alike. Words are set in Geist Sans, and what a
machine names or compares (a model's name, a hash, a data set, a diff, a measure before and
after) in Geist Mono.

**The landing page** is `/` for whoever is not signed in: one page that scrolls as one under
the bar, in the window's own look, its parts told apart by room, a heading and a fine rule.
Its top is the first screen, and it carries the page's three values in their order (the owner's
word, 2026-12-02: "this allows collaborative work by fine-tuning with LoRA AI models the same
[way] people work on repos collaboratively ... And this also provides the change control also
... and the auditability"): a small line naming the north, "Change control for AI models.",
over the headline "Work on AI models like a repo."; the lead "Your team fine-tunes a model's
weights the way it works on code: branch, commit, review, merge, revert. Every change is
tested, approved by you and can be undone, and leaves a record anyone can audit."; the one button to sign in
with the word for whoever moves off OpenAI beside it, and, beside them, one change as its
history tells it: the request, the plan, the yes, the commit with its proof and one answer
before and after, and then the hand-over, "Share a report of this change with my client." and
the agent's line that it shared a change report of that commit. That first screen is the
page's one telling of a change; nothing beneath says it again. Beneath it, one row of four
close-ups of the real window, the same size, each one thing large enough to read at a glance,
with a caption: the person's yes and the commit it made ("Nothing changes without your yes."),
a test and its verdict ("Tested before and after."), the revert ("Any change can be undone."),
and the head of a change report ("A report your client can open.", with the link "Open a
sample report"). Four across from 1,400 wide, two by two below that, one above the other in a
narrow window; each with a fine edge, and nothing opens on top of them. Then three short parts
side by side from 1,100 wide: who it is for (a team whose members branch, fine-tune side by
side, review by pull request on Hugging Face and merge), which AI, and that it is yours and
open (the guide names each kind). Then Pricing, three columns parted by fine rules as the
Guide's cells, no cards: Your own copy (free), Individual and Team, the fullest, each with its
price, whom it is for and a short list, the two hosted ones saying "Coming soon" in a note's
ink and holding no button, and one line beneath them: "Until then, the hosted service is free.
You pay Hugging Face for the GPU you use, by the minute." Then where the name comes from, its
heading at the left; and the closing line with the same button. The sample report, at `/report/sample`, is the report's own page with a real record of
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

**Home** is what needs you now: what waits for your answer, in full, ending "Answer it in
your agent.", and the latest change across your models, with its hash, how its tests went and
one answer before and after. With no model yet, it says how to connect your agent.

**Models.** Your models and branches, grouped by whose repository on Hugging Face each comes from, your own first,
then each organization's under its name: a team is an organization on Hugging Face, and
LobotoRoboto keeps no teams of its own. Each model has one mark: a green ✓ where its newest
commit's tests pass, an amber ! where a check found something, a blue ● where it waits for your
yes, and a ring while work runs. Words stand beside a name only where you are needed. The model you pick opens its history
beneath the list, on the same page.

**A model's history** is one transcript, oldest first. Its head names the model and says its
counts once: the tests that stand by their last verdict, what waits for you, and its commits.
The history begins where the model was cloned, at its revision on the Hub, and that line
says that every commit's hash chains back to it, so anyone can check the log. Your requests are
lines in your own words, "You" before them and "Agent" before your agent's; each commit is a
small rounded square on the thread, drawn from the logo's face, with its short hash, what it did,
and one line of proof: how its tests went, that you approved it, what its GPUs spent, and
whether it can be reverted (or was). Under the newest commit its folds stand open to be read:
how it changed (what it learned from, its answers or pictures before and after on rows it never
trained on, how well it fits), its tests, how it was trained (its recipe and settings), and
where in the model. An earlier commit opens the same under its line. A question waits as words
("Answer it in your agent."). While a GPU works, the model's page says where, at what price,
and under a yes with a cap, the cap and what was spent, beside its history. A change report your agent shared is a
line of the history, with a way to it in blue.

**A change report** is one commit's proof for a client or an auditor, at a link your agent
hands you once: read-only and made to be printed, it names the model and the commit, what
changed (data set, recipe hash, tensors), each test with your agent's verdict, who approved it
and when, the spend, the text its hash was made of (computed again in the reader's browser),
and how to revert it. It never shows what the model answered, and your words only if you ask
for them. Your agent turns it off.

**An agent in your browser** may read the window and move through it, by the UI SDK's bridge:
it sees the tabs, your models, a model's history with its commits and how their tests went,
and what waits for you, and it may move between them and open what opens in place. It presses
nothing: what is yours to press says so in a plain sentence it is handed ("Signs you out of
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
lines at the right), the sign-in, and Home's two parts; the guide in thirds (halves on a
laptop); a model's history on eight columns and what runs beside it on four. A rule between
columns stands in the middle of their gap. Lines of reading keep one measure, 38 units. The
room between things comes in four steps: half a unit (a title and the line under it), one
(the parts of one thing), two (rows, cells, a page's head and what follows), four (sections,
and a page's top and bottom), with a rule in the middle of the room it parts.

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
sign-in, Home, the list of models, a model's history as one transcript,
the chain and its proof, the questions that wait, the change report, and the pages for settings,
the guide and the rules of use); `lib/` holds what it reads and says, each part tested without
a browser; `app/api/` is the door and the few addresses the window needs; `app/oauth/` and
`app/connect/` are the sign-in of an agent; and `e2e/` are the checks that drive it all in a
real browser, `e2e/agent.ts` among them, a scripted agent that goes the whole way through the
tools.
