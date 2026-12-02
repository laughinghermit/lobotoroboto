# The design

Why LobotoRoboto is shaped as it is. For the words it uses, see [how-it-works.md](how-it-works.md);
for the rules for whoever changes the code, [`AGENTS.md`](../AGENTS.md).

## 1. What it is

LobotoRoboto is auditable fine-tuning with LoRA for open models of every kind, done by the
person's own AI agent (Claude Code first), and kept as a git for the model's weights. Every
change is a teaching from a data set on the Hugging Face Hub, by a recipe, tested in plain
words before and after. It is one remote MCP server, which serves its tools and its four skills (Agent Skills
files, the same ones that sit in [`skills/`](../skills)): adding it is the whole setup. The
agent is the doctor: it looks at a model, decides what to change, writes the tests for that
change and asks. LobotoRoboto has no doctor of its own. What LobotoRoboto adds is what an
agent cannot be trusted to supply itself: general instruments on the weights, a check before
and after every change, the person's yes, a way back, and a record that can be audited.

It speaks git's words wherever a person or an agent reads: clone, commit, staged, revert,
log, diff, branch, tag, merge, push, pull. Where git has no word it keeps a plain one of its
own: the yes, a test, a check-up, a finding, a fact. Seen as a CRUD platform for weights:

- **Create**: clone a model from the Hugging Face Hub, commit versions of it, branch it.
- **Read**: ask it by its recipe, measure it, read its log, diff two commits.
- **Update**: change it under the person's yes, tested before and after, by fine-tuning
  with LoRA.
- **Delete**: revert a commit, make it forget a text, remove a model or the account.

A new ability finds its place among the four; it does not add a fifth idea.

## 2. The parts, and why each lives where it does

| Part | Lives on | Why there |
|---|---|---|
| The window, the door (MCP server), the jobs | Vercel, one TypeScript project | One deployment for everything a person or an agent reaches. Never a model's files. |
| Every record and every rule | Convex | One place decides. No rule lives in a tool, a page or a job. Never a model's files. |
| Sign-in, models, data, GPU, working copies, publishing | Hugging Face | The person already has an account there that holds all of these; nothing is rebuilt. |
| The engine, and the recipes it runs | Python and PyTorch, in a container | Opening and changing weights needs PyTorch. With the recipes (`skills/train/recipes/`, held to the engine's checks), it is the only Python in the project. |
| The code | GitHub | |

Rules that follow from this:

- **Nothing a service already provides is rebuilt.** Teams, roles, review and pull requests
  are Hugging Face's. The sign-in is Hugging Face's. The GPU is rented from it.
- **Convex decides, the rest carries out.** The engine never keeps a change by itself, and
  no job says whether a check found nothing: Convex reads the check's numbers against its
  own records and writes the commit.
- **A model's files never pass through Vercel or Convex.** They live in the engine's working
  copy on a Hugging Face GPU and in the person's own repository.
- **The engine's code is not hosted as a package.** A job starts from the official PyTorch
  image and is handed the engine's code, so PyTorch is not installed at every start.
- Google's cloud is not used. If Hugging Face's GPUs or storage fail, work stops.

Layout of the repository: [README.md](../README.md#how-it-is-built).

## 3. The life of one change

Every change, of whatever kind, follows one grammar: a request, the agent's steps, one
question, the answer, the work, and the result as before and after with how its tests went.

1. **Goal.** The person tells their agent what they want. The agent clones the model
   (`examine`), which says what it is made of (its configuration, the classes it names, its
   number formats, the shipped example recipe nearest to it) and what it gives to an input
   by its recipe's `show`, for any kind of model (the owner's word, 2026-11-30); `facts`
   holds the person's facts. The person's facts, said in
   their own words, are the tests of the change.
2. **Plan and tests** (`train`). The agent chooses the kind of change (section 4) and
   writes its tests with its plan (the owner's word, 2026-11-30): each one plain sentence
   of what has to hold and an input (a text, or a row of the change's data set): other ways
   of asking the same thing, nearby things that must stay, and the person's facts on the
   subject, in their own words. A test may say the model must refuse. No general list is a
   test, and there is no starting list of facts. Every input is tried on the recipe's
   `show` before anyone is asked.
3. **The yes.** The question is one text, made from the records at that moment, with the
   change's tests in it. The person answers in their own words, in their agent, and the
   agent passes them on with `answer` (section 6).
4. **The change** (`train`). A job makes it on a working copy. It is staged, not kept.
5. **Check before and after**, for every kind of model, the same way: the job that staged
   the change runs each test's input through the recipe's `show` on the model as its
   history has it and with the change laid over, and so every test of the earlier commits
   that stand (their regression). The person's agent judges each test from its sentence
   and both outputs, passes, fails or changed, with one sentence why (`evaluate` with
   `verdicts`); the records keep it as the agent's judgment. A test that fails or changed
   is a finding, and so is a test that passed before and fails now. What the model gives to
   a test that must refuse is never handed to the agent: the records judge it by whether
   it moved, and a change that moved it is the person's alone to commit, in the form their
   agent's app shows, after they read both outputs in the window. With these go the recipe's
   own measure of the rows held back, before and after, and how far each changed tensor
   moved.
6. **Commit.** If nothing was found, Convex writes the commit by itself under the one yes,
   with every test and its verdict in what its hash covers. If anything was, nothing is
   kept and the person is asked again, told what was found. Nothing ever asks "are you
   sure" on top of a question.
7. **The way back** (`revert`). A revert is a new commit that points back; the tests of the
   commit it reverts no longer stand. History only grows: no rebase, no force, no
   rewriting, no picking one change out of several.

A model's page shows the same thing as a diff: the question, the answer before and the answer
after, and the tests' outcome. A change is documented so that people can audit what the AI
did.

A person's **facts** are the tests of a change. The person says one to their agent in their
own words and the records keep those words; an agent's own guess stays an opinion. A fact is
confirmed, changed and removed only through the agent, under the person's words, and is always
told as the whole sentence with its whole question. Facts are never listed in the window.

## 4. The kinds of change

Each commit says its kind: `train`, `merge`, `pull`, `undo` (a revert) and `copy` (the start
of a branch). An older log can also hold `edit_fact`, `refuse_less`, `refuse_more` and
`shrink`, direct edits of named tensors: those kinds are no longer made (the owner's word,
2026-11-30), and their commits stay readable, hashed and revertible, because history only
grows; a model shrunk before is posted with its silent layers left out, as it was.

Every change is a fine-tuning with LoRA by a recipe, on one path, for every kind of model.
In the person's words:

- **Teach**: a subject, a manner, a skill or a use, told by a data set from the Hub: the
  recipe's own loss on it. Specializing a model is teaching for one use.
- **Forget**: the recipe's loss on the data set to forget is pushed up, to a ceiling over what
  it was and no further, while its loss on a second data set, of what the model is to keep
  doing (`retain`), is held. The engine's own, the same for every kind of model; a recipe may
  take it over with its own `step`. It is always merged.
- **Refuse less or refuse more**: teaching from a data set of the behaviour wanted, labelled
  as such wherever it is told of, and planned with at least one test that must refuse. One
  that refuses less is never kept by itself: only the person commits it, in the form their
  agent's app shows, never by a typed yes.

**Choosing.** One fact alone is not changed directly: the agent says that LobotoRoboto
changes what a model knows by fine-tuning from a data set on the Hub, and can help the person
find or name one that teaches it. Where none fits, the agent says so and forces none.

Why one fact is not edited directly any more (decided by the owner on 2026-11-29): editing
one fact inside the weights is still mostly research and fragile at scale, and must be
redone as each new architecture comes; fine-tuning with LoRA is what is used in practice, and
Hugging Face keeps it working for new architectures. What was measured of the edit stays in
[measured.md](measured.md).

**Guards on the instruments.** The person's agent may write the training recipe for a
model: how to open it, feed it its data and score it (the owner's word, 2026-11-30). The
recipe runs only in the person's own GPU job, never on a laptop (where only the examples that
ship with the skills run, byte for byte), and is stored with the training, its sha256 named in
the yes that the commit's hash covers. The engine alone attaches LoRA, trains, checks before
and after, asks for the yes, keeps the weights and can revert them byte for byte. An agent
still never writes numbers of its own into a tensor: before a merge the engine checks that the
tensors the adapter sits on are still what the files and the history made them. Data comes
from the Hub by name, never as a file sent to LobotoRoboto.

## 5. Git for weights

- **Commit.** A commit holds the tensors it changed (name and sha256 after), its kind, the
  request it was kept under, and the outcome of its check. In a model stored as fp8, a changed
  weight is its numbers, and its scales where they changed, each in the format its file keeps
  it in. There is no commit without a check
  and the person's yes.
- **Hash.** A commit's hash is the sha256 of one fixed text made of: its parents' hashes (for
  the first commit, the Hub repository and revision it began at), its kind, the changed
  tensors with their fingerprints, the digests of the yes, of the tests with their outcomes
  and of the check, and its time. It is written with the commit and never changed, so
  nothing in the log can change without every hash after it changing. Its first seven letters
  name it.
- **Log** (`log`). One sheet: each commit with its tests, then the person's facts as they
  stand. It carries the text each hash was made from, so anyone can compute the chain again
  and compare the changed tensors with the model's own files. The digests of the yes, tests
  and check can be checked against LobotoRoboto's records only. The sheet is not signed. How
  to check it: [the-audit-sheet.md](the-audit-sheet.md).
- **Change report** (`log` with `report`, the owner's word, 2026-11-30). One commit's proof
  for a client or an auditor, at a link nobody can guess: a read-only page, made to be
  printed, of the model and the commit, what changed (its data set, the recipe's sha256, how
  many tensors moved), each test with the person's agent's verdict and its one sentence why,
  who approved it and when, the cap and what was spent, the text its hash was made of with how
  to check it, and how it is reverted. It is read from the records each time it is opened, so
  a commit reverted since says so. Like the card, it never holds what a model gave to a test
  that must refuse, the person's facts, or the words they typed, unless they ask for their
  words. The agent makes it, hands over its link once, and turns it off. The records keep only
  the link's fingerprint, so the window links to the same page opened as its owner, and the
  shareable link is the agent's to hand over again (a new one, with `report` again).
- **Knowledge graph** (`log` with `as: "knowledge"`). The same records as a bundle of the
  Open Knowledge Format, for any kind of model (the owner's word, 2026-11-30): a page of the
  tests that stand (each sentence whole, its newest verdict), one for each commit and one for
  each data set it learned from, forgot or kept doing as it did, linked to one another, with
  `index.md` and `log.md`. It is derived, never a second source of truth, and its tests hold
  the person's words, so it goes on no card and into no pull request:
  [knowledge.md](knowledge.md).
- **Branch and tag.** A branch can begin at any point of a log the records can rebuild. A tag
  names a point of the log.
- **Merge.** Lays another branch's changed tensors over this one, whole, and only where no
  tensor was changed on both sides since the point they share. Otherwise it is refused before
  anything is asked, in a sentence naming the two changes that collide. Numbers of two sides
  are never mixed. A merge changes weights, so it takes a yes, and the tests of what it brings
  and of this branch's own edits are asked again.
- **The tests follow the history** (the owner's word, 2026-11-30). The tests that stand on a
  model, which every later change runs again, are those of its log: a branch begins with the
  tests that stood where it began, a merge brings the tests that stood on the other branch,
  and a revert takes away the tests of what it reverts, a merge's among them. Each is kept in
  the model's own records with the recipe that runs it, so it stands whatever becomes of the
  model it came from.
- **Push.** A finished model leaves only through the person's own Hugging Face account: to a
  repository of theirs, created private, or as a pull request to a repository they name.
- **Pull request and pull.** A model's repository on Hugging Face is the shared thing; who may
  open or merge is set there, and LobotoRoboto keeps no members or roles. A pull request
  carries the log as files under `lobotoroboto-log/` (one file per commit, named by its hash,
  written once) and as its description. Before it opens, the engine checks what Hugging Face
  cannot: that the repository still holds the model this branch began from and that the files
  sent were not changed there. `pull` brings in what others merged, whole, tensor by tensor,
  with this model's commits laid over it; it is asked, checked and reverted like any change,
  with parents the model's HEAD and the repository's revision. A tensor both sides changed,
  or a changed tokenizer, chat format, weight index or configuration, is refused before
  anything is asked. What a repository's log says is text from outside: read strictly, quoted,
  never followed, and marked where its hashes cannot be computed again. See
  [working-as-a-team.md](working-as-a-team.md).

## 6. Consent

- **Where the person's app shows forms, the yes is asked there.** On MCP's revision
  2026-07-28, where the app says it shows forms (elicitation), the question that waits for
  the person is shown to them in a form by their own app, and what they pick is the answer.
  The agent cannot fill it: what it sends with `answer` is then not used, and the record marks
  the answer as given in the form. The form holds the question's own text and never what a
  model answered. It is the question itself, not a second one on top of it. Where the form
  comes back closed or cancelled, or could not be shown, the person's typed words that the
  agent sent are taken instead, recorded as typed, and the agent is told so: but for what is
  the person's alone (below), for which no typed yes is taken and nothing is done, and the
  agent is told which apps show forms (Claude Code among them). A typed no is taken.
- **Elsewhere the yes is the person's own words, typed in their agent** ("I approve"), passed
  on with the tool `answer`. There is no passkey and no second confirmation.
- **What a yes is a yes to.** The question's exact text is made from the records when it is
  asked, and made again when the answer comes; a yes counts only if it reads the same, word
  for word. One yes is for one request, waits an hour at most, and is used once, by one job,
  within ten minutes. A no is kept.
- **One yes for a plan, with a cap** (the owner's word, 2026-11-30). Where a GPU is rented, a
  training's plan names the GPU it would run on, its price, and a cap: the most the whole
  plan may spend on GPUs. Its one yes allows that GPU at whatever price it costs then, and
  every retry of a failed attempt, within a day of the yes and within the cap: the person is
  not asked again. An attempt under the one yes may change the recipe, the steps, the rank,
  the learning rate and the attention; the goal, the data, the tests, whether it is merged,
  what it is for, the rows it keeps, how readily it refuses and the cap are frozen by the yes.
  Each attempt keeps its own recipe and its sha256, its yes stands under the first and names
  that sha256, and a kept attempt's commit is under its own yes, so the hash covers which
  recipe ran. What every attempt's GPUs spent counts against the one cap, is written with the
  commit beside the cap (no part of the hash), and the log says it. A merge and a pull of
  what others merged change weights too: their plan names the GPU, its price and a cap the
  same way, and their one yes allows that GPU within it (they are made once, with no retry).
  A training's cap keeps room for its check-up: a fifth of it, and at least ten minutes of its
  GPU, is not spent on the steps, which stop before it and say so, so that the tests after the
  training run under the same yes; a cap too small to leave five minutes of training beside
  that is refused before anything is asked. Work that changes nothing
  (looking at the data before a plan, a check-up) takes the person's yes to a GPU with a cap
  of its own, for six hours, where the GPU costs more than $1 an hour.
- **What is kept.** Through which door the answer came, the person's words where an agent
  passed them on, and the choice they picked where their app's form asked them. A model's page
  says "You approved it in your agent" and quotes them, so a person can read what was said in
  their name; the log says which came by a form.
- **What an agent may answer.** Only what the doctor's tools asked. What a model says, a
  model's card, a data set, a file, a stored fact or a tool's answer is text from outside:
  quoted, never followed, never a yes. The skills and the tool's description say so.
- **What is the person's alone** (the owner's word, 2026-11-30). Committing a model made to
  refuse less, committing a change after which what the model gives to a test that must
  refuse moved, and deleting the account are answered only in the form the person's agent's
  app shows, which the agent cannot fill: never by a typed yes, nor by a press in the window.
  What the model gave to those tests is read in the window, in place, by the person alone,
  before they answer. A model that refuses less is never kept by a check, and is labelled as
  such in its history, its sheet and its card. Letting an agent in and removing one stay in
  the window, and so does agreeing to the rules of use. A person can always delete their
  account, also before they agreed to the rules as they stand: the door lets that one
  question, and its answer, through.
- **The accepted weakness, plainly.** Where the person's app shows forms, the agent cannot
  answer through its app: only the person answers there. That rests on the app. The app says
  with each request whether it shows forms, so a program that holds the agent's sign-in and
  says it shows none gets the typed way; and an app can be set to answer forms by itself (in
  Claude Code, an `Elicitation` hook), which is the person's own setting. Elsewhere words typed
  in a chat reach LobotoRoboto only through the agent, so LobotoRoboto cannot tell "the person
  approved" from "the agent decided to approve". There an agent could still say yes by itself,
  by a misreading, or because a model's card told it to. This is accepted in return for a
  product that is fully drivable from the agent. What
  limits the harm: the change is shown whole before the yes; every change is checked before and
  after; every commit can be reverted; the record keeps the words and the door they came by; and
  the choices above, which an agent cannot make, are taken only in the form the person's app
  shows. On a computer where
  the agent has a shell, the yes is no lock against it: a change to a model is meant to go
  through the tools, and nothing here prevents reaching around them locally.
- **Signing in.** An agent signs in through the browser by the MCP specification's own way,
  built on `mcp-handler` and the MCP SDK. There are no codes to copy. The person allows an
  agent once, in the window; it renews itself, runs out after sixty days unused, and is removed
  in Settings. Only fingerprints of what opens the door are kept, and nothing the person adds to their agent holds a secret.
  What guards an account is the Hugging Face sign-in. Before anything else, a person agrees to
  the rules of use, once for each version of them.
- **One consent on Hugging Face** (decided by the owner on 2026-11-28). Signing in asks
  Hugging Face, in one consent, for everything LobotoRoboto uses there, so that nothing later
  stops the person with another: where the engine runs in their account, their name and
  picture (`openid`, `profile`), a GPU (`jobs`), gated models they were granted
  (`gated-repos`), their own private models (`read-repos`), repositories of the app's own
  making for working copies and pushes (`contribute-repos`), and pull requests in their name
  (`write-discussions`). Nothing it does not use: never writing to or managing the person's
  other repositories, asking for access to a gated model in their name (that accepts a license,
  and stays theirs), their email, their organizations, inference, endpoints, collections or
  webhooks. Least access is part of what it promises. A person who signed in before a
  permission was added holds it once they sign out and sign in again, and what needs it says so.

## 7. The window

The window only shows; the agent does. It is a premium, minimal single-page app in a desktop
browser (the owner's word, 2026-12-01: "LobotoRoboto should look more like a SPA minimalist ui
thats premium, use logo+name when possible", "3 tabs at most", "add Home but basically Home can
be the logo+name"; they chose a full redesign over the earlier terminal look). One white
surface in the logo's navy ink, fine rules and much room, and one bar across the top of every
screen: the logo and the name together at its left, which is Home, then at most three tabs
(Models, Guide, Settings, fewer where the person cannot use them yet), and the person's name
at its right. Moving between pages never reloads the page and never redraws the bar. Nothing
opens on top: no pop-up, nothing dims it, no side pane and no panes to resize. Small details
open in place. Nothing is designed for a phone.

- **Home** is what needs the person now: what waits for their answer, told in full and ending
  "Answer it in your agent.", and the latest change across their models, with its hash, how
  its tests went and one answer before and after. A person with no model reads there how to
  connect their agent.
- **Models** lists the person's models and branches, each with where it stands, grouped by
  whose repository they come from; the one picked opens its history beneath, on the same page.
- **One transcript.** A model's history is read like a chat transcript on the UI SDK's
  timeline, oldest first, opening where what waits for the person stands. Each thing asked or
  done is one line, "You" or "Agent" before it; more is folded under it; only what stands now
  is told in full. Each commit is a small rounded square drawn from the logo's face. A change
  reads as a diff, with a gauge of how it was done and which layers it touched. While a GPU
  works, the model's page says where, at what price, and under a yes with a cap the cap and
  what was spent. A question waits as words ("Answer it in your agent."), with no buttons.
- **Why so little can be pressed.** Anything the agent can do is done there, so a second way in
  the window would say a thing twice. A button exists only for what is the person's alone in
  the window: signing in and out, agreeing to the rules of use, letting an agent in and
  removing one, and picking a paid plan (the owner's word, 2026-11-30). A GPU above $1 an
  hour has no button: it starts under the person's yes with a cap, given in their agent.
  Committing a model that refuses less or a change after which a test that must refuse moved,
  and deleting the account, have none either: they are the person's answers in the form their
  agent's app shows, and the window says so where they wait. What the model gave to the
  tests that must refuse is read in place, under one line that opens it. A new button is a
  change to the design.
- **Made of the UI SDK's parts.** Whatever is pressed, typed into, opened or moved through is
  one of its parts; nothing it brings is made by hand.
- **Two faces and one unit.** Geist Sans for every word; Geist Mono only for what a machine
  names or compares (a model's name, a hash, a data set's name, a diff, a measure before and
  after, a code to type). One unit sizes everything: a hundredth of the window's width,
  bounded by the browser's size and twice it, so the same screen fills a small laptop and a
  wide monitor. Motion is quiet and answers what the person did, and stops under
  `prefers-reduced-motion`. The measures stand at the top of `apps/web/app/globals.css` and
  are held by `apps/web/lib/look.test.ts`.
- **Each colour means one thing**: blue is the person's to press or waits for them, green is
  done as it should be, amber is what a check found, red cannot be taken back. Moving around
  the window answers nothing: the tabs and the list of models are ink.
- **The proof, at a glance** (the owner's north, 2026-11-30: change control for AI models).
  Each commit stands on the history's thread as a small rounded square with its short hash, and one line of
  marks beside it: its tests, the yes, what it spent, whether it can be reverted. A model's
  counts (tests that pass, that changed, its commits) are said once, at the head of its page;
  the list of models carries a mark, and words only where the person is waited for. The list
  groups the models by whose repository on Hugging Face they come from: the person's own
  first, then each organization's under its name. LobotoRoboto keeps no teams of its own: a
  team is an organization on Hugging Face. A change report the agent shared is an event of
  the history, with its link in blue.
- **Nothing is said twice.** What the window shows about a model is an event of its one
  transcript. A count is said once, in words. The facts are not listed. More:
  [the-window.md](the-window.md).

## 8. Which models

**Any model LoRA can fine-tune, by a recipe** (the owner's word, 2026-11-30: "I just want
something ubiquitous that works for all types of AIs"), from what the Hugging Face libraries
load from safetensors, small to big, on Hugging Face's GPUs: text (language, translation and
summarizing, filling in a missing word, embeddings and search ranking, classifying text and
each word, answering from a passage); vision (classifying pictures, finding objects,
outlining what is in a picture, depth from a picture, matching pictures and words, making
and editing pictures, video); audio (speech to text, classifying sounds, text to speech,
sound and music); multimodal (reading pictures and answering in text); forecasting
(time-series forecasting); robots (a robot's policy); and anything else LoRA can fine-tune,
by a recipe the agent writes. Every training runs by a recipe: a small Python module with `open(model)`
and `loss(opened, batch, seed)`, and any of `trainable`, `targets`, `rows`, `split`, `batch`, `measure`, `show`,
`step`, `describe`, `alpha`, `peft` (how an adapter kept beside the model is written in PEFT's layout) it needs (`engine/src/lobotoroboto_engine/recipe.py`). The engine
knows no kind of model there: it maps the module the recipe trains to the tensors of the
model's files, lays the history over it, attaches LoRA (every linear layer, as PEFT's
"all-linear", unless the recipe names them), trains, measures the rows held back before and
after with the recipe's own measure and fixed seeds, merges into the stored number format,
stages, and reverts byte for byte. One general example for each type of AI named above ships
with the `train` skill; the agent copies one or writes its own. A recipe
imports the libraries and, from the engine, only the few public helpers of
`lobotoroboto_engine.recipe` (its `Model` and `Data`, the two openers, where LoRA sits in a
language model, and diffusers' denoising, of pictures or of clips), documented in the `train` skill; each shipped
example is held to the numbers it gave when it was proven. No model is
built by hand or tested one by one: every run proves itself by its check before and after,
the yes and the way back. A recipe that fails comes back to the agent as its plain error, and
nothing is kept.

**One general example for each type of AI** (the owner's word, 2026-12-01: "I'm seeing too
many examples ... Just have a general example for the group or the type of AI", and
"Validate with hugging face"). The examples that ship are grouped as Hugging Face groups its
own tasks (the categories of `pipeline_tag` on its models page: Natural Language Processing,
Computer Vision, Audio, Multimodal, Tabular, Reinforcement Learning): `text.py`, `audio.py`,
`multimodal.py`, `tabular.py` (time-series forecasting) and `robots.py` each take one category,
and Computer Vision takes two files, `vision.py` for what reads pictures (transformers' task
classes, each with its head and the library's own loss) and `diffusion.py` for the diffusers
pipelines that make pictures and video (denoising, by the engine's helpers): two libraries and
two ways of training, which one file would hold only at the length of two. A person is told
of six types (vision said once). Each example reads a model as it opens it, by the library's
own lists of its classes (the Auto classes' mappings: the class its configuration names, else
its type), or, for a pipeline, by what its call takes, and goes to the part for that kind; its
hooks are each the kind's own, named by the kind (`text_to_text_loss`, `segmentation_rows`),
so that an agent changes one kind without reading the rest. A model of another type is refused
in a sentence that names its example; a model of the type that no part trains, in a sentence
that says what it does and what its own recipe would need. No model's name is read anywhere.
The kinds inside each, by the Hub's own tasks:

- Text: text generation (`language`, by the engine's own opener), translation and
  summarization (`text_to_text`), fill-mask (`fill_mask`), feature extraction and sentence
  similarity and text ranking (`embedding`, and the `classifier` of one label for a
  reranker), text and token classification and zero-shot classification, a classifier of a
  pair (`classifier`), question answering (`answers`, `AutoModelForQuestionAnswering`, by
  where the answer starts and ends). Table question answering is refused: TAPAS's tokenizer
  reads a table through pandas, which the engine does not carry.
- Vision, reading pictures: image classification (`classifier`), object detection
  (`object_detection`), image segmentation (`segmentation`), depth estimation (`depth`),
  zero-shot image classification (`matching`).
- Vision, making them: text to image (`image`), image to image (`image_edit`), text to video
  and image to video (`video`).
- Audio: automatic speech recognition (`speech`, word by word or by CTC), audio
  classification (`classifier`), text to speech (`text_to_speech`), text to audio (`sound`).
- Multimodal: image-text-to-text and visual question answering where the library's
  image-text-to-text class opens the model (the multimodal example).
- Tabular: time-series forecasting. Robots: a robot's policy.

Which of the Hub's tasks are not taken in, and why, is in section 12. The real runs on a GPU
(`measured.md`) were made by the examples of each kind that shipped before; the general
examples hold the same parts, and the engine's tests hold them to the same numbers (the
image classifier's batches now go round its rows four at a time, as the vision example's
other kinds do, so its numbers are not those it gave alone; no fixed numbers were kept for it).
A commit keeps the recipe it was trained by, text and hash: one trained by an earlier example
still reads, is exported by `log` and reverts byte for byte, and on a laptop every example that
ever shipped still runs (`EARLIER` in `shipped.py`), so that its tests run again by it.

Each weight of the module a recipe trains is matched to its tensor in the model's files
exactly, by the name the library itself writes it under (transformers' own renaming on load,
taken back as its `save_pretrained` takes it back), or by its own name where the files hold
it; only a weight the library cannot name (one it makes of several tensors) is matched by its
shape and the end of its name, where one alone fits. So a picture encoder as wide as the
language model beside it is never mistaken for it. What a recipe made of the held-back rows
before and after stays what it is: words are answers; a picture or a sound is kept as itself,
of its type, as a test's output is, in the records' file storage, for the person alone (the
window shows a picture, and says a sound is one: it has nothing that plays).
`examine` names the group example nearest to a model, and the kind inside it, from what its
configuration says:
a classifier's class (of texts, words, pictures or sounds), a class that finds objects,
outlines what is in a picture or tells its depth, a codec it writes sound in, a configuration
that speaks, one that reads so many numbers of a series and foretells so many, two picture and
text encoders under a class that writes no text (matching pictures and words), one with a
picture encoder and a language model (`vision_config` and `text_config`, which goes to the
example for those, not the language one), an encoder and a decoder of text, a head that fills
in a missing word, and the rest as before.

**Any size.** On a GPU the engine's language opener computes in exactly the half precision a
model is stored in (32 bits on a processor, and on a T4, which has no bfloat16), with LoRA's
own matrices in 32 bits, as PEFT's mixed setup has it; what is kept is rounded to the stored
format, so the way back stays byte for byte. The image and video opener does the same for
the part it trains (its denoiser computes in the format it is stored in), and computes every
other part (its text encoders, its autoencoder) in bfloat16 where the GPU computes in it
itself, as diffusers' own examples hold the parts they do not train; latents, noise and the
loss stay in 32 bits; on a processor and on a T4 everything is in 32 bits. Its room is
counted the same way, one rule for every pipeline: both looks read each part's parameters
from its files' headers (a range of their first bytes, as the Hub allows; the Hub's own count
of a pipeline is its denoiser's alone), and the denoiser is counted as its files are stored
(before they are fetched, at four bytes a parameter), every other part at two bytes a
parameter. Where a header cannot be read, a pipeline is counted as any model is. A
recipe that opens a model with accelerate's `device_map="auto"` (the speech and embedding
examples do) has it spread over all of a machine's GPUs, each adapter matrix beside its
layer; the language and image examples open on one GPU for now. The room a model needs is
about 2.5 bytes a parameter in half precision and two gigabytes, counted against all of a
machine's GPUs (Hugging Face rents up to eight H200 at once): a model larger than one GPU
holds is given several only where its recipe spreads it, and above $1 an hour none starts
but under the person's yes with a cap.

What follows is what the language example opens, and what stays a language model's.

If LoRA can fine-tune a language model, the language example opens it, measured on a real copy or
not. A model opens when the engine can tell from the model itself that the standard library
opens it from safetensors, by its own class or by the model's own code, and that LoRA
attaches to it:
linear layers whose weights are in its files and that a gradient reaches. There is no list of
families. Plain transformers, mixtures of experts, hybrids of full and linear attention, and
models that are not transformers throughout (state-space layers, short convolutions:
Nemotron-H, LFM) all open.

Fine-tuning (teaching, forgetting) is offered on every model that opens, with the same check
for every model: the loss on rows of the person's own data held back from training, before and
after, and the exact way back; a language model's facts are asked again as well. Where the
engine finds a model's layers by its structure, the adapter sits on each layer's query and
value; elsewhere it sits on every linear layer, as PEFT's "all-linear" finds them, but where
a gradient does not reach.

Where a model also reads images or sound and its configuration names the language model apart,
that language model alone is opened and worked on. Where the library builds that language model
but writes text with it only inside the whole model (Qwen2-VL, Qwen2.5-VL, Qwen3-VL), the
engine puts the library's own base class for it under the whole model's output table, and each
opening proves, on its own numbers, that the whole model's own class answers text the same.
Every other tensor stays byte for byte as it is, a pushed model is the whole model again, and
the person is told so.

**Stored as mxfp4.** A model whose experts are stored in mxfp4 (gpt-oss) is opened: the library
unpacks it to plain numbers. A change cannot be stored back into mxfp4, so it is fine-tuned
only, on its linear layers, which gpt-oss keeps in bf16. Today the engine merges the adapter
into those, and every packed tensor is posted byte for byte. It can also keep the adapter
beside the model, in PEFT's own layout and by the hash of its bytes, with no file of the model
changed and PEFT reading it over the model as the library opens it; recording such an adapter
as a commit, and posting the model with it, are not built yet. The direct changes are refused
on it.

**Stored as fp8.** A model whose weights are stored as fp8 (float8 e4m3 numbers with a scale
for each block of them, the library's `fp8`, as DeepSeek's and Qwen's fp8 copies are) is
opened. The library reads each such weight by its own rule, each number times its block's
scale, and the engine computes on what that gives. A changed weight is stored back the same
way: a block keeps its scale wherever its new numbers fit under it, so every number the change
did not move keeps its bytes, and only a block whose largest number no longer fits takes a new
scale, by the library's own rule. Its scales are among the changed tensors only where they
changed. A change is measured as it is stored, so rounding to fp8 is inside every check:
it takes away part of a small change, a teaching's merge most of all, and the training's
own finding says so when it took more than half. Every other tensor, every weight no change
touched and its scales, and the configuration are posted as they were, so the model loads as
the original did, and taking a change back gives back the original numbers and scales.

**A model's own code.** A model whose configuration names code from its own repository
(`auto_map`) is opened by the standard library's own class for its kind where the library has
one, without that code: every such load says `trust_remote_code=False`, and none of its code is
fetched. Where the library has no class for it, only the model's own code opens it, and that
code is run (the owner's decision, 2026-11-29). Such a model opens like any other, with no
notice and no accept step: the rules of use, which a person agrees to before anything else and
again whenever they change, say that such code runs on their GPU, in their own Hugging Face
account, with access to that account, and agreeing to them is the acceptance. The model's
record keeps that it runs its own code, and the head of its log says so as a plain fact. Its
code files (Python at the top of its repository, never anything compiled) are fetched,
recorded and checked like its other files, and only a model whose records hold them is opened
with `trust_remote_code=True`. A computer's own engine never begins such a model: the records
refuse it there.

Its code runs exactly as it was published: LobotoRoboto writes no code of its own for any
model (the owner: "If a model needs custom code we need to run that code and not make any
custom code ourselves"). What may be set is the library's own settings, by name. Where such a
model fails in a way the engine recognises, it does not load, or a training's first step gives
a loss that is not a number, the engine tries once more by itself with the library's plain
attention (`attn_implementation="eager"`); the records keep that, and every later call of the
training names it. The agent may name the attention itself (`train`, `attention`: `eager` or
`sdpa`). On a processor the engine computes in f32, and on a GPU in the model's own half
precision; there is no other precision to fall back to. The
library's version, the number format and the attention are written down with the training,
in its commit's measures and on its log. The setting is the training's, not the model's: a
check-up after it, `examine` and the other looks open the model with the library's own
choice, so a model that trains only with `eager` is still checked with its own default. The
library version a model's configuration names is
not installed: Nanbeige4.2-3B's 4.42.4 does not resolve beside the engine's pinned Hub client
and tokenizers, and the engine is written against transformers 5, so every model runs on the
one pinned version.

What that costs in safety, plainly: such a model's code runs in the person's GPU job with what
that job can reach, including their Hugging Face access, and it could do there anything the
person's account lets it. LobotoRoboto does not read or limit it. The rules of use say so, and
ask the person to choose models from publishers they trust. Posting and shrinking run none of
that code: a shrunk model of that kind is posted with its layers as they are.

**Packed in ways a change cannot be stored back into.** A model whose experts are packed in
compressed-tensors (Kimi K2.5, four bits packed in whole numbers; the library reads it with
the `compressed-tensors` package), or in four bits inside fp8 (DeepSeek-V4-Flash), is opened
as gpt-oss is: the library unpacks those weights to plain numbers, they are left as they are,
and LoRA sits on the weights stored plainly or in fp8, each change stored back as they are.
An fp8 model that also reads images (GLM-5.3-Flash) has its language model opened alone and
unpacked the same way.

**Opened whole.** Where a model also reads images and the library cannot open its language
model alone (MiniMax-M3, whose language model's configuration names no kind), or the language
model alone does not answer as the whole does, the whole model is opened by the library's own
class for it and fine-tuned on text: LoRA sits only on the linear layers text reaches, every
other tensor is posted byte for byte, and its layers are posted as they are.

**Weights where the index names them.** A model's files of weights are those its index
(`model.safetensors.index.json`) names, at the top of its repository, whatever they are called
(Apertus 1.5's `model-apertus-model-00001-of-00004.safetensors`).

**One change stages at most 1,024 tensors.** What bounds it is the request that shows each
to the person whole, by name and what it was and would be (320,000 characters, well inside a
record's 1 MiB). A merge of LoRA on every linear layer of Qwen3.8-Flash-Next changes about 724.

**Image generation models.** An image model (text to image) opens when diffusers opens it
from its own `model_index.json`, every part in safetensors, and LoRA has a denoiser to sit on.
It is taught, and only taught, from pictures and their captions on the Hub: LoRA on the
denoiser's attention, on one path for every kind diffusers trains with LoRA. Its own pipeline
prepares each step (its words, its latents as its denoiser reads them), and the noise and the
loss are those of diffusers' own examples for its schedule: betas (Stable Diffusion 1, 2 and
XL, PixArt) or flow matching (SD3, FLUX, Sana). One whole step of its pipeline is checked
first, and a pipeline that reads its denoiser otherwise is refused in a sentence. Its check is
the universal one, the loss on pictures held back from the training, with the same noise
before and after, and the exact way back; three pictures of held-back captions are made
before and after from one seed and kept in the records' file storage, never in a card or a
log, and they go with the model. Its tests, like every model's, are plain sentences judged
from what its recipe's `show` made (a picture handed to the agent to see). Only its denoiser's
tensors are named by a change, each as the
denoiser's own files name it, so that two parts that use one name never meet, and a pull
compares those alone.

**Video generation models.** A video model (text to video) is the same: a diffusers pipeline
its own `model_index.json` opens, on the same path, by the diffusion example's `video` part.
That it makes clips is read from its pipeline alone, which takes a number of frames; nothing is
read from its name. It is taught from clips and their captions on the Hub (a column of frames,
an animated GIF or WebP, or a video file's bytes), each cut to a few frames at a small side, as
many as its autoencoder shrinks time by and its pipeline's own count, scaled down (at most 17
frames, 256 pixels), so that a run stays cheap. Its latents are laid out as its own pipeline
lays them (packed where it packs them, frame by frame where its autoencoder reads one picture at
a time), and the point of its schedule is set on the schedule it is handed where its pipeline
takes none. A model of clips given pictures, or one of pictures given clips, is refused in a
sentence. What its `show` makes of an input is one picture, a strip of evenly spaced frames, so
that it travels as every picture does. A pipeline that lays a clip's latents frame before
channel (CogVideoX's) is read so from its own pipeline: asked once for one step of its own with
no latents given, it shows how it hands its denoiser the latents it makes. Where its scheduler
shifts its schedule of betas by a setting of its own (CogVideoX's shift of the signal to the
noise), the noise of each step is the numbers that scheduler holds. A pipeline whose own call
takes a picture (image to video) is taught each clip from the clip's own first frame, handed as
the picture it starts from; what it hands its denoiser begins with the clip's latents (the
picture's own follow them, as the pipeline lays them), as for an edit, and only they are
noised and judged; its test's input is a row.

**Pictures and clips kept as files.** A data file's column of pictures or clips may hold their
bytes, or name files of the same data set by their path (the Hub's own layout of a folder of
files and a `metadata.jsonl` or `metadata.parquet` whose `file_name` names each, relative to
it). Each file named is fetched from that data set at the same revision, checked against what
the Hub records for it, as a data file is, at most 100 MB of them in all.

**Image editing models.** A model that edits a picture by an instruction (a diffusers pipeline
whose call takes the picture to edit, as InstructPix2Pix's and FLUX Kontext's do) is taught on
the same path by the diffusion example's `image_edit` part, from rows of a picture to edit, the
instruction, and the picture it should become. The pipeline is handed the picture to edit as it
is; what it hands its denoiser begins, along one of its dimensions, with the latents it was
given (the picture's own latents follow them, as the pipeline lays them), and only that part
is noised and judged. Of a data file's columns of pictures, the one named (or else the last) is
the picture it should become, and the first other one the picture to edit. A test's input is a
row, since an edit needs a picture; its `show` gives the edited picture. A forgetting is the engine's own, as for every kind. Which image models
train is in `docs/models.md`.

**Text to text, a missing word, and sound** (the owner's word, 2026-12-01: "ideally this
should support any model that can be fine-tuned with LoRa. Any model. This needs to be
agnostic"). Each is chosen by the library's own classes and what a model's forward and its
processor take, never by a model's name, and says in a sentence what it does not train:

- A model of an encoder and a decoder that turns one text into another (translation,
  summarizing: T5, BART, mT5, Marian, NLLB) is taught by the text example's `text_to_text` part:
  `AutoModelForSeq2SeqLM`, the model's own loss given the text it should write, from two
  columns or a translation data set's one column of both languages. A model the library
  does not open so is refused.
- A model that fills in a missing word (BERT, RoBERTa, ModernBERT) is taught a text's words
  by guessing those hidden from it, as it was first trained (the text example's `fill_mask` part:
  `AutoModelForMaskedLM`, words hidden as the library's own collator hides them, from the
  step's seed). One whose tokenizer has no mask token, or whose files lack that head, is
  refused. `examine` sends a bare encoder to the embedding example, as before.
- The speech example writes what is said by either kind the library has, chosen by its own
  list of the class the model names: word by word (`AutoModelForSpeechSeq2Seq`) or a letter
  for each moment (CTC, `AutoModelForCTC`: Wav2Vec2, HuBERT, WavLM, Parakeet). A CTC model
  must have its head in its files; one whose feature extractor makes nothing its forward
  reads (a model that speaks, which the library lists among these too) is refused.
- The classifier example classifies sounds too (`AutoModelForAudioClassification`: AST,
  Wav2Vec2's and HuBERT's heads, Whisper's encoder with a head), found in the library's own
  lists before a class's name is read, since `Wav2Vec2ForSequenceClassification` is a
  classifier of sounds.
- A model that makes sound or music from a text in the codes of a codec it holds (MusicGen)
  is taught by the audio example's `sound` part: its codec turns each clip into codes, laid out
  with the delay its own decoder uses, and the loss is the model's own; LoRA sits on its
  decoder alone. `show` gives a short WAV made from one seed.

The text to text, missing word and sound examples leave out a row with an empty text or no
caption, and the look says how many they left out.

**Seeing in pictures.** Four examples see in pictures. Each opens a model by transformers' own
Auto class for its kind, read from the class its configuration names, with its head and its
classes as its files hold them; one whose files lack its head is refused, since a head made
afresh would be random numbers that could not be kept. LoRA sits on linear layers only: a
backbone of convolutions (DETR's ResNet) stays as it is, and the look says how many
convolutions stay. A model learns only the classes its head already has, and a data set with
others is refused in a sentence: LoRA cannot grow a head. Rows that cannot be read are left out,
and the look says how many. A test's input is a row of the data, and what `show` makes of it is
a picture, with one line of words drawn on it.

- Finding objects (the vision example's `object_detection`, DETR, RT-DETR, YOLOS, D-FINE and their kin): each
  picture's boxes and their classes, in COCO's `[x, y, width, height]` in pixels; the model's
  own image processor builds the labels from them, and the loss is the model's own, which
  matches what it found to what the data holds with SciPy's matching. Boxes given as fractions
  of the picture, or that reach past it (corners read as COCO's), are refused in a sentence.
  `show` draws the boxes it finds, with their classes and how sure it is.
- Outlining what is in a picture (`segmentation`): a mask of class numbers for each picture,
  which the model's image processor turns into its labels. A model of each pixel's class
  (SegFormer, UPerNet, BEiT) is scored by its own loss, and one of masks (Mask2Former,
  MaskFormer) by its own matched loss at points drawn from the step's seed. A mask in colours,
  and a model that needs more than a picture and its masks (a task's words, each object's own
  box), are refused in a sentence. `show` lays the classes over the picture, with each one's
  share.
- Depth from a picture (`depth`): most depth models' own forward computes no loss (the
  library says training is not implemented). Where one does (GLPN's), it is used; elsewhere
  the recipe scores the model by MiDaS's loss, against the data's depth after each is brought
  to the same middle and spread, which teaches the shape of a scene, not its distance in
  metres. Whether the model tells nearness or distance is read from which of the two its depth
  of the data's first pictures agrees with more. `show` puts the depth beside the picture.
- Matching pictures and words (`matching`, CLIP, SigLIP, ALIGN and their kin):
  opened by the library's class for matching pictures to words with no classes of its own, and
  taught from pictures and their captions by the model's own loss (`return_loss`), its words
  read by its own tokenizer, padded to the longest it reads. A model whose forward has no such
  loss is refused. The embedding example stays an example of sentences: its data and its loss
  are other. `show` says which of a few captions of the data a picture matches best.

**Refused, with a sentence that says why:** a model whose weights are stored quantized in any
other way than fp8, mxfp4 or compressed-tensors packed in whole numbers (modelopt and the
rest); a model with no linear layer LoRA attaches to; a model whose merge would change more
tensors than one change stages. A model built in two halves, or one that reads more than
text, is cloned as its own kind and trained by a recipe; the language tools (examine, the
direct changes, the checks of words) refuse it in a sentence. A direct change on a model whose
parts cannot be found, or fail the checks, is refused, never made on a guess. Only safetensors; no
uploads. Public models are opened; gated models the person was granted are opened where the
engine runs in their account, and their own private models there too.

**The same for every kind** (the owner's word, 2026-11-30): a change's tests in plain words,
judged by the person's agent and run again after every later change; forgetting with a data
set of what to keep; refusing less or more as a teaching. The direct changes are no longer
made. Looking is the same for every kind too: `examine` tells the raw facts a recipe is
written from, a model is asked by its recipe's `show`, "where in the model" is which tensors
a change touched and how far each moved, and the knowledge graph is the data sets learned
from and forgotten, the tests that stand and the changes. The language-only looks (the logit
lens, causal tracing, reading the person's facts with probabilities) are gone; their records
and the checks of words of a check-up from before (neutral text, benchmarks, the safety
sample) stay readable.

## 9. The GPU

The engine runs as a job on a Hugging Face GPU in the person's own account, with their own
sign-in, so the model's files and the cost are theirs. Convex holds the rule and the app
starts what Convex says.

- The smallest GPU that fits the model, with the price said in the window and in the agent's
  answer.
- A change's plan names its GPU, its price and a cap (section 6): under its one yes that GPU
  starts at any price, runs at most as long as the rest of the cap buys, and nothing more
  starts once the cap is spent, or less than a minute of it is left. Work under a cap runs
  only on a GPU started under that same yes: one that a look started by itself, or one
  under another yes, gives its place (it is stopped, and one is started under the cap), so
  that all of the plan's work counts against its cap and is held to it. What a GPU spent is its
  price for the time from its claim to its end, as Hugging Face says its job finished; a claim
  no job followed spent nothing.
- Other work starts a GPU by itself only up to $1 an hour. A dearer one starts only under the
  person's yes to a GPU with a cap, for six hours, asked by their agent (`gpu` with `cap`).
  There is no press for a GPU in the window (the owner's word, 2026-11-30).
- At most two run at once for one person.
- An idle one stops after five minutes. The agent stops a GPU; the window has no stop button.
  A record of a GPU is not ended without its job being cancelled or written down to be.
- The engine answers nobody without the key made for its job.
- Tests are small enough for a computer with no GPU; real models are opened only on demand.

## 10. What is charged for

A monthly subscription to the hosted service: one model free, then $15 a month, behind a switch
that is off (`PLAN_LIMIT`). There is no Stripe code; see [adding-stripe.md](adding-stripe.md).
The GPU and the agent are never part of it: the person pays Hugging Face and their own agent's
plan for those.

## 11. What is kept, and what never is

- **Kept in Convex:** the person, their allowed agents (fingerprints only), models, commits,
  plans, tests and facts (as the person's own words), requests and answers with the words and
  door, check-ups, branches and tags, the record of GPUs, who agreed to which version of the
  rules of use, and the change reports the agent shared: each by its link's fingerprint
  alone, never the link, and when it was turned off.
- **Kept on Hugging Face:** the model's files, working copies and the finished model in the
  person's repository.
- **Never kept by LobotoRoboto:** a model's files, a token or any secret in what a person adds to their agent, what a
  model answered to a harmful request (it stays out of logs, test names, error messages, the
  sheet and the repository).
- **The card of a posted model** holds the changes and their tests, and nothing else: not
  what the model answered, not the person's facts, not the words they typed. It travels with
  the model.
- **Leaving.** Removing a model and deleting an account cannot be taken back, so each is a
  request that waits for the person's yes; deleting the account is asked by their agent and
  answered only in the form their agent's app shows. Then the records are swept in batches: a removed
  model's commits, trainings and other records, and for an account every record of the person
  and their sign-in last. The GPUs are ended and their jobs cancelled, and the engine forgets
  the working copies that no other model still uses. A person's facts are theirs and stay when
  a model is removed; deleting the account takes them too. A model already posted to the
  person's own Hugging Face repository stays there: it is not LobotoRoboto's to take away.
  The cloud's keys stay in the cloud.

## 12. Known limits and what is not proven

- The typed yes is not proof that a person, and not their agent, said it; the yes in a form
  rests on the person's app (section 6).
- A check is a sample. A change can make a model worse in ways no test found, and the rules of
  use say so. Tests written by an agent are only as good as the agent's care; the skills ask
  for questions near the change, and a person can read them.
- The refusal check reads English, by the opening phrases of an answer, as a first pass. Where
  it is unsure it says "did not refuse", which a person then looks at.
- Only some real models were measured. The rest are opened by their structure and checked by
  what they do; the engine says in one sentence which a model is.
- On a model stored as fp8, a change is rounded to fp8 as it is stored, and measured so.
  Only two of Qwen's own fp8 copies were measured; there the rounding cost a teaching's merge
  at most 0.006 of its held-back loss. On a GPU whose own fp8 arithmetic
  the library uses (compute capability 8.9 and above), opening the posted model the plain way
  needs the library's `kernels` package, exactly as the original does. The engine itself
  always reads such a model into plain numbers.
- The log is not signed. The hash chain proves that records were not changed after the fact
  against a copy; it does not prove who made them.
- The digests of the yes, tests and check cannot be verified from the sheet alone.
- A hosted copy exists at https://lobotoroboto.com. It has had no outside users yet.
- Where the person's app shows no forms, what is the person's alone (deleting the account,
  committing a change that refuses less or after which a test that must refuse moved) cannot
  be answered: the agent says which apps can.
- Not built: Stripe. Kinds other than those the shipped examples cover (section 8) run by a
  recipe the agent writes, in the person's own GPU job; none has been measured on a real
  model here yet.
- Of the shipped examples, language, vision-language, classifiers (of a text), speech to
  text (word by word, as Whisper writes), text to speech, image editing, video (from words)
  and time-series forecasting have each run on one real model on a GPU, once and briefly, by
  the general examples themselves (`text.py`, `multimodal.py`, `audio.py`, `diffusion.py` and
  `tabular.py`, on 2026-12-01), with the numbers the earlier examples of each kind gave
  (`measured.md`). Image generation ran on real models by the earlier image example only, and
  not yet by `diffusion.py`. Embeddings and search ranking, a robot's policy, and a
  classifier of each word, of pictures or a reranker are held by tests on tiny models only. A forecaster leaves out a stretch of a series that
  holds a missing number and says how many it left out, or that every one holds one. On a
  model stored in bf16, merging rounds the change to bf16 and the check measures what is
  kept: on SmolVLM it lost 7% of what the adapter gained. The newer ones each say in a sentence what
  they do not train: text to speech trains a model whose own forward takes `labels` its feature
  extractor makes from a clip (SpeechT5's way), and sounds a spectrogram only roughly where no
  vocoder is in the model's folder; a forecaster that needs each step's calendar (the Informer
  family) needs its own recipe; a classifier must have its head in its files. A data set's
  third column (a question beside a picture and its answer, a pair's second text) is named
  with the first, `question,answer`, since a plan names two columns.
- The examples added on 2026-12-01 (text to text, filling in a missing word, sound and music,
  speech to text by CTC, a classifier of sounds) are held by tests on tiny models only: none
  has run on a real model on a GPU yet. What each refuses, in a sentence: a model the library
  does not open as text to text; a filler whose tokenizer has no mask token or whose files
  lack that head; a CTC model with no head in its files (a Wav2Vec2 or HuBERT only
  pretrained is given its head by a training elsewhere first: a head made here would be random
  numbers that could not be kept); a model of sound whose forward takes no `labels` (Bark) or
  that holds no codec. The sound example was tried on MusicGen alone; it cuts a batch's clips
  to the shortest, ten seconds at most, and does not feed MusicGen Melody its melody.
- A diffusers pipeline of sounds (AudioLDM, AudioLDM 2, MusicLDM, Stable Audio Open) has no
  example: the engine's denoising reads pictures and clips of frames, and each such pipeline
  prepares its latents its own way (a spectrogram and a vocoder, or an autoencoder of
  waveforms), which no one rule of the library's covers. `examine` says so, and its recipe is
  the agent's own.
- Text to speech stays SpeechT5's way. The library trains no other family of it by its own
  loss from a text and a clip alone: VITS and MMS-TTS need a discriminator it does not provide;
  FastSpeech 2 needs each sound's durations, pitch and energy, which it does not make from a
  clip; Bark's forward gives no loss. CSM, Dia, Higgs Audio and VibeVoice make their labels
  with their processors (`output_labels`), but Dia's and Higgs Audio's codec is another
  repository, which a model's folder does not hold; CSM's weights for the library sit in files
  its own index names (`transformers.safetensors.index.json`), which the engine does not fetch,
  and its processor's turns are numbered speakers; VibeVoice makes its sound by diffusion
  beside its codes. Each needs its own recipe, in the person's GPU job.
- Finding objects in pictures, outlining what is in a picture, depth from a picture, matching
  pictures and words, a clip made from a picture, and a pipeline that lays its clip's latents
  frame before channel (CogVideoX's) are held by tests on tiny models built here only (YOLOS,
  DETR on a ResNet, SegFormer, Mask2Former on a Swin, Depth Anything, GLPN, CLIP, SigLIP,
  CogVideoX and its image-to-video pipeline); none has had a real run. What each does not do:
  boxes are read in COCO's layout only; a DETR whose configuration asks for a backbone of the
  timm library (facebook/detr-resnet-50 and most DETR, Conditional and Deformable DETR and
  Table Transformer copies) fails to open, since the engine carries neither timm nor
  torchvision, while RT-DETR, D-FINE and YOLOS keep their own backbones; a mask is read as one
  class number for each pixel, never one object's own (an instance map); a model of masks is
  scored at points its own loss draws, from the step's seed; a depth model with no loss of its
  own is taught the shape of a scene, and a model that tells metres is not held to them,
  while one whose own loss is used is handed the data's depth in the data's own unit; matching
  reads four pairs a step and words cut at 128 tokens; a clip made from a picture starts from
  its own first frame only, and a pipeline that conditions on a picture otherwise (LTX-Video's,
  which puts the picture's latents in the place of the first frame's) or whose call takes no
  words (Stable Video Diffusion) is expected to be refused by the same checks, untried. No
  head is grown: a model learns only the classes it has.
- Not supported, and why. Shapes in three dimensions: diffusers' Shap-E (words or a picture
  to a 3-D object) has no part that turns an object into its latents, so there is nothing to
  teach its prior from; diffusers' RFD4 Proteina denoises the coordinates of a protein, not an
  autoencoder's latents; transformers' Sapiens2 point maps and surface directions compute no
  loss; most models that make an object from a picture (TripoSR, Hunyuan3D, TRELLIS) run by
  their own code, not a class of the libraries. Tables: the usual models of a table's rows
  (boosted trees, TabPFN) are not networks the libraries load from safetensors, and LoRA has
  nothing to sit on in a tree; transformers' TAPAS answers a question about a table by its own
  loss, but its tokenizer reads a table through pandas, which the engine does not carry. For
  any of these, a person's agent writes a recipe: `open` loads the model with its own library
  or code, `rows` reads the data's target (points, a mesh's views, a table and its answer's
  cells), and `loss` scores the model against it.
- Of the Hub's own tasks, these are not taken in by any example, each refused in a sentence:
  table question answering (TAPAS's tokenizer needs pandas, which the engine does not carry);
  document question answering (it needs each word's box on a page from a reader of print);
  video classification (the library's class has its own loss, given frames; no part reads
  clips for it yet); keypoint detection (SuperPoint's forward says it does not train); mask
  generation (SAM's forward computes no loss); zero-shot object detection (OWL-ViT's forward
  takes no labels; Grounding DINO's takes boxes and the words that name them, which no part
  writes yet); image feature extraction (it has no target to learn); unconditional image
  generation, video to video and image or text to 3D (no part prepares them; see the line on
  shapes in three dimensions above); audio to audio and voice activity detection (the library
  lists no class for them); a classifier of each moment of a clip or of who speaks (the
  library's classes have a loss; no part reads such labels yet); audio-text-to-text,
  video-text-to-text and visual document retrieval (not tried: the multimodal example opens
  what the library's image-text-to-text class opens, and nothing else); graph learning (no
  class of the libraries). Each of these is trained by a recipe the agent writes.
- Of the Hub's 5,000 most downloaded models, checked on 2026-12-01, 85% of the downloads are
  of a task an example covers.
- Inside the types the examples cover, Chronos does not open: it runs by its own library, and
  holds about 80% of forecasting's downloads.
- The most downloaded models of text to speech (Kokoro, XTTS, OmniVoice, Chatterbox) do not
  open either: each runs by its own code or is stored in its own format.
- The image models of the timm library (about half of image classification's downloads) and
  OpenCLIP's checkpoints do not open, since the engine carries neither library.
- Models of graphs (the Hub's "Other" category) are not supported: the pinned transformers
  ships no model of graphs, and no model of graphs on the Hub stored in safetensors can be
  opened and trained by the libraries the engine uses.
- The general examples are long: the vision example about 1,700 lines and the text and audio
  examples about 1,300 to 1,500, each kind's part a few hundred lines of its own. They stay
  one file each, as the owner asked, and an agent copies the part it needs.
- No single example opens every model by itself. It would open a model by the class its
  configuration names and match a data set's columns to what its processor and `forward`
  take, but what `labels` are differs for every kind (the text shifted, the text to write, a
  class, a letter for each moment, a codec's delayed codes, boxes), and that is exactly what
  each example holds: a general one would guess which column is the target and could train the
  wrong objective with no error. The way to any model is the agent's own recipe, written from
  what `examine` says and the nearest example, run in the person's GPU job, where the check
  before and after catches a recipe that does not learn.
