# The window

What the read-only web page shows, how it is made, and what may be pressed in it.

The window shows the proof of every change to your models (change control for AI models):
your agent changes a model, and the window shows that the change was tested, approved and can
be taken back. It is one screen, and nothing opens on top of it: a read-only terminal, with
one face of one letter width, one flat surface, a first line and a status line across it on
every screen, and two panes, your models on the left and one page beside them. One unit, a
hundredth of the window's width, sizes its letters, its room and its buttons alike. You make
the list wider by dragging the edge between the two, and shut it there with a double-click.

**Your models.** Grouped by whose repository on Hugging Face each comes from, your own first,
then each organization's under its name: a team is an organization on Hugging Face, and
LobotoRoboto keeps no teams of its own. Each model has one mark: a green ✓ where its newest
commit's tests pass, an amber ! where a check found something, a blue ● where it waits for your
yes, and a ring while work runs. Words stand under a name only where you are needed.

**A model's page** is one transcript, oldest first. Its head names the model and says its
counts once: the tests that stand by their last verdict, what waits for you, and its commits.
The history begins where the model was cloned, at its revision on the Hub. Your requests are
lines in your own words; each commit is a node on the thread with its short hash, what it did,
and one line of proof: how its tests went, that you approved it, what its GPUs spent, and
whether it can be reverted (or was). Under the newest commit its folds stand open to be read:
how it changed (what it learned from, its answers or pictures before and after on rows it never
trained on, how well it fits), its tests, how it was trained (its recipe and settings), and
where in the model. An earlier commit opens the same under its line. A question waits as words
("Answer it in your agent."). While a GPU works, the status line says where, at what price,
and under a yes with a cap, the cap and what was spent. A change report your agent shared is a
line of the history, with a way to it in blue.

**A change report** is one commit's proof for a client or an auditor, at a link your agent
hands you once: read-only and made to be printed, it names the model and the commit, what
changed (data set, recipe hash, tensors), each test with your agent's verdict, who approved it
and when, the spend, the text its hash was made of (computed again in the reader's browser),
and how to revert it. It never shows what the model answered, and your words only if you ask
for them. Your agent turns it off.

**Blue** is yours: at rest it is a link, a page's one main button, a fold's mark, what waits for
you, and the rule of the model that is chosen; everything else that can be pressed turns blue
only under the pointer or the keyboard. Green is done and as it should be, amber is what a
check found, red cannot be taken back.

What is pressed in the window is little, and is only what is yours alone there: signing in and
out, agreeing to the rules of use, letting an agent in and removing one, and picking a paid plan.
What is yours alone to answer is answered in the form your agent's app shows, never in the window
and never by a typed yes: committing a change that refuses less, or after which what the model
gives to a test that must refuse moved, and deleting the account (ask your agent; Settings says
so). What the model gave to those tests is read on the model's page, in place, under one line
that opens it, by you alone. How to connect your agent is said once, on the first screen of a
person with no model; the guide lists what you can say to it once it is connected.

## How it is made

The window is made of the UI SDK's parts wherever it brings them. Its typeface is Geist
Mono, whose files come inside the package `geist`, so nothing is fetched from anyone. Its
look is written in Tailwind CSS: the measures (the unit that follows the window, the four
sizes, the room, the corners, the colours and what each means) are its theme, declared once
at the top of `apps/web/app/globals.css` (Tailwind's own scales are switched off, so a
class outside the design does not exist); the components carry utilities made from it, the
shared ones written once in `apps/web/components/looks.ts`; and the few rules that depend
on what stands beside a part are a short set of classes in the same stylesheet.
`apps/web/lib/look.test.ts` holds the theme, the stylesheet and every class the components
use to the rules written at the top of `globals.css`, and lists what may be blue at rest.

The mark is one drawing (`apps/web/app/icon.svg`); `apps/web/scripts/draw-marks.ts` draws its
browser icons, the home screen's icon and the picture a shared link shows from it, each cropped
to the mark's own outline. The MCP server names the same drawing as its icon. The name is written
LobotoRoboto wherever a person reads it, and `lobotoroboto` in what a machine reads.

Inside `apps/web`: `components/` is the window (its frame, a model's page as one transcript,
the chain and its proof, the questions that wait, the change report, and the pages for settings,
the guide and the rules of use); `lib/` holds what it reads and says, each part tested without
a browser; `app/api/` is the door and the few addresses the window needs; `app/oauth/` and
`app/connect/` are the sign-in of an agent; and `e2e/` are the checks that drive it all in a
real browser, `e2e/agent.ts` among them, a scripted agent that goes the whole way through the
tools.
