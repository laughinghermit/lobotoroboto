# The window

What the read-only web page shows, how it is made, and what may be pressed in it.

The window is one screen, and nothing opens on top of it. It is a read-only terminal: one
face with letters of one width, one flat surface, a first line and a last line across it
on every screen, and two panes, your models on the left and one page beside them. One unit,
a hundredth of the window's width, sizes its letters, its room and its buttons alike, so
the same screen fills a small laptop and a wide monitor. You make the list wider by
dragging the edge between the two, and shut it there with a double-click. You work in your
own agent, and come to the window to read what was done. A model's page is one transcript:
each thing you asked for and each thing your agent did is one line with a mark before it,
oldest first, and what more there is to a line is folded under it. Your own words are
lines of it, your yes and your no among them. A change shows what the model answered
before and after, and how its tests went in one line; a teaching of an image model shows,
under "How its pictures changed", the pictures it made of a few held-back captions before
and after from one seed, and says where its own safety filter withheld one. A question
waits there as words, and is answered in your agent. The foot of the page says that the window is read-only and,
while a GPU works on the model, where it runs and what it costs.

What is pressed in the window is little, and is only what your own rules keep with you:
signing in and out, letting an agent in and removing one, picking a paid plan, a GPU above
$1 an hour, committing a change after a model stopped refusing
a harmful request, and deleting the account.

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
use to the rules written at the top of `globals.css`. The name is written LobotoRoboto
wherever a person reads it, and `lobotoroboto` in what a machine reads.

Inside `apps/web`: `components/` is the window (its frame, a model's page as one
transcript, the questions that wait, and the pages for settings and the rules of use);
`lib/` holds what it reads and says, each part tested without a browser; `app/api/` is
the door and the few addresses the window needs; `app/oauth/` and `app/connect/` are the
sign-in of an agent; and `e2e/` are the checks that drive it all in a real browser.
