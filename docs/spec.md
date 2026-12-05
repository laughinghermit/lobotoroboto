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
change and asks. LobotoRoboto has no doctor of its own, and a current frontier model is expected as the agent
(the owner's word, 2026-12-02: "People should use frontier models or just modern models").
What LobotoRoboto adds is what an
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

It is a remote MCP server that a person may also run themselves, for free, on their own
computer or server (the owner's word, 2026-12-02: "This is a remote MCP that can be run
locally also for free for the user"). Such a copy is the same program: the person starts it
([running-locally.md](running-locally.md)), adds its address (`http://localhost:3000/api/mcp`
on their own computer) to their agent, and it trains on that machine. The hosted service
trains only in the person's own Hugging Face GPU job.

## 2. The parts, and why each lives where it does

| Part | Lives on | Why there |
|---|---|---|
| The window, the door (MCP server), the jobs | Vercel, one TypeScript project | One deployment for everything a person or an agent reaches. Never a model's files. |
| Every record and every rule | Convex | One place decides. No rule lives in a tool, a page or a job. Never a model's files. |
| Sign-in, models, data, GPU, working copies, publishing | Hugging Face | The person already has an account there that holds all of these; nothing is rebuilt. |
| The engine, and the recipes it runs | Python and PyTorch, in a container | Opening and changing weights needs PyTorch. It is the only Python in the project; the recipes it runs are written by the person's agent and run in the person's GPU job, or on the machine of a copy the person runs themselves. |
| The code, its checks, and the deploy | GitHub | GitHub's runners run every check on each push and pull request. The Vercel project is connected to the repository: a push to `main` is the deploy, and nothing else deploys. |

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
- **A push to `main` is the deploy** (the owner's word, 2026-12-02), made only once
  development is finished and checked and the owner says so. No other branch and no pull
  request deploys, and there is no preview deployment: `apps/web/vercel.json` holds it. A
  deploy by hand from a clean copy of what is committed remains the fallback, never from the
  working folder, and after any deploy its list of files is read
  (`docs/your-own-copy-in-the-cloud.md`).
- **The repository is guarded by GitHub's own means:** Dependabot alerts and security
  updates, secret scanning with push protection, private vulnerability reporting and CodeQL
  are on.
- Google's cloud is not used. If Hugging Face's GPUs or storage fail, work stops.

Layout of the repository: [README.md](../README.md#how-it-is-built).

## 3. The life of one change

Every change, of whatever kind, follows one grammar: a request, the agent's steps, one
question, the answer, the work, and the result as before and after with how its tests went.

1. **Goal.** The person tells their agent what they want. The agent clones the model
   (`examine`), which says what it is made of (its configuration, the classes it names, its
   number formats, its size) and what it gives to an input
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

**Guards on the instruments.** The person's agent writes the training recipe for a model:
how to open it, feed it its data and score it (the owner's word, 2026-11-30). On the hosted
service the recipe runs only in the person's own GPU job; in a copy a person runs themselves,
on their own computer or server, it runs on that machine, free, at their own risk, like any
script their agent runs (the owner's word, 2026-12-02). It is stored with the training, its
sha256 named in the yes that the commit's hash covers. Before the first step the engine tries
it on a few rows (it opens the model, reads the rows and takes the loss of one batch), so that
a recipe with a mistake comes back as its own error in seconds and the person's cap is spent
no further. The engine alone attaches LoRA, trains, checks before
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
- **Countersigned report** (hosted only; the owner's word, 2026-12-04, approving the plan to give
  the hosted tiers what only a hosted service can give). A self-run copy's hash chain vouches
  only for itself: whoever runs it could write any chain. On the hosted service each commit's
  hash is also countersigned by a key that only the hosted service can use, held by Vercel's
  Key Management Service (KMS), which never lets the private key out and publishes its public
  keys for anyone. All the code stays open; only the key is the hosted service's.
  - *What is signed, and when.* Soon after the records write a commit (each time the door has
    answered an agent, it takes the newest commits that wait: a commit comes from a tool or a
    job a tool started, and the agent comes back to follow it), a Vercel Function of the hosted
    service reads its hash from the records and asks KMS to sign a JWT whose subject
    is that hash and nothing else: no name, no model, no words (the hash already stands for the
    whole commit and its parents). KMS sets the time it signed (`iat`), so the time is
    Vercel's, not ours. The JWT is kept beside the commit in the records, written once. Signing
    is allowed only to the hosted project's production deployment (KMS's project grant, by the
    deployment's own OIDC token), so no key sits in a setting and no laptop can sign. One
    issuer, for production alone, `RS256`, named by the setting `KMS_ISSUER`; with none set,
    nothing is signed.
  - *How a reader checks it, from the report alone.* The report shows the JWT under "How to
    verify", beside the text the hash was made of, and the address of the issuer's public keys
    (`https://kms.vercel.com/<issuer>/jwks.json`). The reader checks three things with any JWT
    library or the page itself, in their browser: the hash of the text is the commit's hash (as
    today); the JWT's subject is that hash; and its signature holds under a key at that
    address, whose issuer is the one LobotoRoboto names in its README and on its site. The JWT
    is a statement made at its time, so its expiry is not what is checked. The report says it in
    one line: "Countersigned by LobotoRoboto's hosted service on <date>."
  - *What a self-run copy shows instead.* It has no issuer, so its report says, in the same
    place, "Not countersigned: this copy runs on its owner's computer, and its hash chain vouches
    only for itself." A copy that someone runs on a Vercel team of their own may have a key of
    its own; its issuer is not LobotoRoboto's, and a reader sees so.
  - *If signing is unavailable.* A commit is never held back, delayed or refused for it. The
    report says "Not countersigned yet", and the hosted service tries again until it is; a
    commit made while signing was off stays "Not countersigned" if it never succeeds, said
    plainly, never in red.
  - *Keys.* The key is rotated only if it is ever exposed. KMS removes a retired key from its
    published keys after a grace period, so the records keep each public key KMS signed with,
    by its fingerprint, and the report of a commit signed by a retired key carries that key and
    says it was retired.
  - The report is the one place it shows: no button, nothing in the window's other pages, and no
    second way in the tools (the agent hands over the report as today).
- **Knowledge graph** (`log` with `as: "knowledge"`). The same records as a bundle of the
  Open Knowledge Format, for any kind of model (the owner's word, 2026-11-30): a page of the
  tests that stand (each sentence whole, its newest verdict), one for each commit and one for
  each data set it learned from, forgot or kept doing as it did, linked to one another, with
  `index.md` and `log.md`. It is derived, never a second source of truth, and its tests hold
  the person's words, so it goes on no card and into no pull request:
  [knowledge.md](knowledge.md).
- **Branch and tag.** A branch can begin at any point of a log the records can rebuild. A tag
  names a point of the log.
- **Merge.** Brings what another branch committed since the point the two last shared (the
  owner's word, 2026-12-02: where both sides changed a tensor, the merge combines them, and
  the tests decide). A tensor only the other side changed is laid over whole, as it has it. A
  tensor both sides changed is combined: each side's change is added onto what the two last
  shared, `shared + (ours − shared) + (theirs − shared)`, computed in 64 bits and rounded to
  the format the model keeps it in (an fp8 weight with its scales, as a training is). That is
  the plain sum of two changes, the same as adding two LoRA adapters in Hugging Face's PEFT;
  there is no other method and no choice of one. Where both sides made it the same, it stays
  so. A combined model is not promised to keep both behaviours, so every test of both
  branches runs on it, and the person is asked again if any fails or changed. The plan and
  the commit say how many tensors were laid over and how many combined, and the commit keeps
  for each combined tensor the three fingerprints it was made from, so that anyone can make it
  again. A tensor of different shapes or formats on the two sides is refused before anything
  is asked. A merge changes weights, so it takes a yes, and is reverted as one commit.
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
  anything is asked: a pull does not combine a tensor as a merge does, for now. What a
  repository's log says is text from outside: read strictly, quoted, never followed, and
  marked where its hashes cannot be computed again. See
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
  agent is told which apps show forms (Claude Code among them). A typed no is taken. The form
  goes out with a state the door signs (the request and the text it showed, for this person's
  agent, for fifteen minutes), and one it did not sign, an old one or one for another request
  is refused; but a form is only as trustworthy as the person's own MCP client, which shows
  it and sends back what they picked. The earlier revisions (2025-11-25 and before) are
  served statelessly, and forms and Tasks exist only on 2026-07-28: from an app that speaks
  an earlier one, what is the person's alone cannot be answered.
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
be the logo+name"; they chose a full redesign over the earlier terminal look), and it has a
code host's look (the owner's word, 2026-12-03: "I like the layout ... but it feels too
minimalistic ... it looks too like a white paper ... for developers and AI engineers to really
say, oh wow, this is really nice ... kind of like a pseudo GitLab, pseudo GitHub"), held in
one coherent system (the owner's word, 2026-12-03: "the colors look a little bit weird, like
the white and then the lighter white and then the dark and the lighter dark ... I want
coherence in colors and tones"; "how rounded ... how square ... how many icons ... as easy as
possible for the user to understand"; 2026-12-04: "why is this so white ... the white tones
with even whiter tones are kind of like weird ... I need more like coherence and better
practices"): one surface tone from one navy-tinted scale for the page, the bar and every panel
alike, in the light and in the dark, as Primer keeps one default ground for a page and its
boxes; a panel is told by its soft edge and its head row, never by a lighter ground, and no
ground is pure white (the logo's face alone is). One muted tone, a step darker in the light and
lighter in the dark, for a panel's head row, a chip, the "before" of a diff and what waits or
runs at the head of a commit list; then the grounds of pointing and picking; a soft edge for structure and a
firm one for what is pressed; three levels of words; each status a pale ground with its own
ink; no shadows. A list, and what belongs together, sits in a panel with a head row. Corners
are 4, 6, 8 and round, with the logo's own corner for a commit's square alone: round is a
state (a status pill, a dot, the avatar) and square is a name (a hash, a branch, a tag, a
counter are chips of 4). Icons stand only where they earn their place: the three tabs of a
model, the mark inside a status pill and the chevron of what opens, each beside its word, at
the word's size and one stroke. Dark follows the computer's setting, with no switch. The layout, the words and every
rule below stay as they are. One bar runs across the top of every screen: the logo and the name together at its left, which is Home, then at most three tabs
(Models, Guide, Settings, fewer where the person cannot use them yet), and the person's name
at its right. Moving between pages never reloads the page and never redraws the bar. Nothing
opens on top: no pop-up, nothing dims it, no side pane and no panes to resize. Small details
open in place. Nothing is designed for a phone.

An agent in the person's browser may read the window and move through it, by the UI SDK's
bridge (the owner's word, 2026-12-02: "use UI SDK to its fullest agentic potential"): the shell
makes it once (`apps/web/lib/bridge.ts`), as `window.agent`, and registers its three tools
(`snapshot`, `query`, `act`) through WebMCP where the browser offers it. One rule answers both:
a step may move between the bar's tabs and a model's tabs, follow a link of the window (each
drawn through the UI SDK's Button, as its docs say, so that the bridge can press it: a model, a
branch, a commit, a report), open or close what opens in place and a tree's branches, or look at
what a part holds; every other press, tick and word is refused, and so is every step
on a part marked for the person: signing in and out, the rules' checkbox and button, letting an
agent in or not, removing one, and picking a plan, each marked with a plain sentence that the
agent is handed. What a model gave to a test that must refuse is left out of what it reads,
and its fold cannot be opened by it. It changes nothing in the window; the MCP server stays the
one way to do anything, and its tools are never offered in the browser.

- **The landing page and the sign-in** (the owner's word, 2026-12-02: "Lobotoroboto needs a
  landing page ... Create a sign-in. Always use UI SDK"). `/` is a landing page for whoever is
  not signed in, one page that scrolls as one, in the window's own look and made of the UI
  SDK's parts. Its first screen sells three values, in this order (the owner's word, 2026-12-02:
  "this allows collaborative work by fine-tuning with LoRA AI models the same [way] people work
  on repos collaboratively ... And this also provides the change control also ... and the
  auditability"): a team works on a model's weights the way it works on a repository, together
  (branch, commit, review, merge, revert); every change is tested before and after, approved and
  undoable; and it leaves a record no one can quietly edit, that anyone can check and that is
  handed to a client or reviewer. Its headline is "Work on AI models like a repo.", under a small
  line that keeps the north, "Change control for AI models.". What may be said of working
  together is what ships: branches, pull requests on Hugging Face, pulls, and a merge of two
  branches fine-tuned side by side, which adds both changes and is decided by every test of
  both; never live editing at once, never that a merge always keeps both behaviours, and never a
  team-wide log today (that is the Team tier, coming soon). Its words are in Alex Hormozi's
  manner (the owner's word, 2026-12-02: "landing page copywriting should be written in Alex
  Hormozi style"), kept true and within the window's rules: short blunt sentences to "you",
  the pain first in the reader's words (you fine-tune a model, something else breaks, nobody
  knows what changed, you cannot undo it, you cannot show a client what you did), then the
  outcome; the page in the order of his value equation (the outcome, the proof, how little it
  takes, then the offer with the risk taken away); real numbers only where they are true, no
  hype word, no invented number, no scarcity, and nothing unbuilt claimed outside a tier that
  is coming soon; each part's heading a benefit, not a category. Its order is the owner's (2026-12-02): the first screen holds the three
  values alone, in their order, with one change as its history tells it; right beneath, the two
  reasons to believe and to start, never more selling points: you just say it to your agent
  (one server added, the change described in plain words, no training scripts and no setup of
  machine learning) and it works with any model LoRA can fine-tune (the guide naming each type
  in full); then the proof at a glance (the owner's word, 2026-12-02: "seeing a lot of
  redundancy in landing page ... It's not easy to understand at a glance"): four close-ups of
  the real window in one row, each one thing large enough to read at once with a caption of a
  few words (nothing changes without your yes; tested before and after, in plain words; undo
  any change, byte for byte; hand your client the proof, with the sample report). Then the offer with the risk taken away, its heading
  "Start free. Leave with everything." and one line that it is yours (open source, free on
  your own machine, in your own Hugging Face account, your model and your log leave with you
  any time), never a fourth value: the three tiers of section 10 as three panels, the one
  place on any page that has cards, because a tier is a thing a person picks (the owner's
  word, 2026-12-02: "this needs to be like cards ... fits the UI better"): four columns each on
  the page's grid, the same height, a fine edge in the rule's colour and the medium corner, the
  same room inside on every side, no ground and no shadow; Team, the fullest, told apart by its
  edge in the ink and one short line over its list, never by a badge; the hosted two saying
  "Coming soon" and holding no button; under them, on the content's edge, that the hosted
  service is free until then and the GPU is paid to Hugging Face. Prices stand nowhere else
  on the page and nothing is said twice. The page ends in one part of two halves sharing a top
  line: the closing call at the left (its heading, the button, the rules of use), and at the
  right where the name comes from (the owner's word, 2026-12-02: Loboto from lobotomy, Roboto
  from robot, "because we're lobotomizing AIs"), told lightly and truly, its small heading
  over its lines; under it, the page's last line, a fine rule over the lockup and a few plain
  links in a note's ink (the code, the guide, the rules of use, the license), part of the page
  and not a bar of the window. Its buttons sign in at
  once. The close-ups are of the real window, never drawings (the owner's word, 2026-12-02:
  "Pictures of the product, not illustrations, not drawings ... high resolution screenshots"),
  taken from the running app by a script of the checks (`apps/web/e2e/shots.ts`) with a
  made-up team, agent and tests, on a widely known open model that a copy on a laptop can truly
  fine-tune (the owner's word, 2026-12-02: "for examples, use a better known model"; it is
  `Qwen/Qwen3-0.6B`, public, ungated, Apache-2.0), and retaken whenever the window changes; the
  hero's sample names the same model, and the browser checks keep their small one. A sample change
  report, at `/report/sample`, opens from the report's close-up for anyone (the owner's word,
  2026-12-02: "can't even see like a copy of the report. But that's something valuable"): the
  real report's own page, fed a real record that the same script captures (its hash checks in
  the reader's browser), marked as a sample in one line, and no page to be found, as every
  report. The sign-in page (`/sign-in`, and in place wherever a page needs a person signed in)
  holds one sentence, the button, what Hugging Face asks, and the link to the rules of use.
  Signing in is Hugging Face's own: no password, email or code.
- **Home** is what needs the person now, from the top of the page like every other (the
  owner's word, 2026-12-02, of an empty Home: "Why does it look so empty?"), on the whole grid:
  at the left, what waits for their answer, told in full and ending "Answer it in your agent.",
  or, when nothing waits, "Nothing waits for you." and the one line to say to their agent next;
  at the right, their latest changes across their models, newest first, on the timeline in a
  model's own grammar, each with what came of it (its square and hash, the model, what was
  done, how its tests went as counts, approved by them, whether it can be or was reverted, its
  time; one never committed says so), the newest told a little more fully, each leading to its
  model; while a GPU works or a change is staged, one line over them says so with the moving
  dot. A person with no model reads there how to connect their agent, on the same two halves.
- **Models** lists the person's models and branches as repositories, one row each across the
  page: its mark, its name, where it comes from, its commits, how its tests stand, and its last
  change; grouped by whose repository they come from. A row leads to the model's page; nothing
  is picked by itself.
- **The Guide** is one ruled grid (the owner's word, 2026-12-02: "this needs to be a grid"):
  fine lines on every side of every cell, drawn once each and meeting at every corner, an outer
  edge with the medium corner, no gaps; every row complete and its cells the same height; each
  command in the same three lines. Fine rules, not cards: nothing in it has a ground.
- **The rules of use** read as a document on two columns: at the left the title, the version,
  the sections as links that stay in view while the text scrolls (sticky under the bar, which
  opens nothing), and, for whoever has not agreed, the checkbox and the button, always in
  sight; at the right the rules on the reading measure, each section under its heading, parted
  by a fine rule. Their words never change for a look.
- **A repository page.** A model's page is shaped as a code host's repository page (the
  owner, 2026-12-03: "take example from GitLab or GitHub ... the repos are the AI"; "simple
  and intuitive. Don't overcomplicate stuff"): a header with its name and one plain sentence
  of how it stands (how the tests that stand went; its commits and branches are counted
  beside their tabs, so the sentence does not count them again); beneath, a main column and,
  at its right, an About column of 296, as a code host has it, part of the page and no pane:
  labelled rows of its kind of AI in Hugging Face's category words, its parameters, its size,
  its license, the model it came from at its revision, the data set it learned from, and its
  tags (under the header in a window under 1,012 wide). The main column holds three in-page
  tabs, Commits, Branches and Audit. Commits lists the commits newest first, one row of 48
  each: the small rounded square drawn from the logo's face, the short hash, one plain
  sentence of what was done, a tag where one names it, one status (how its tests went,
  "nothing to test" for a revert, or reverted) and the time, the status and the time in
  columns of their own down the list; what waits for the person or works on a GPU stands
  first, and the clone from the Hub last, saying once that every hash chains back to it. A
  commit opens in place, at an address of its own, to labelled rows: "You asked", "What
  changed", "Before and after" (what the model gave before and gives now, hidden where it
  must be, the model's text shown as plain text), "Tests" as counts, "Approved", and
  "Revert"; everything else stands under one fold, "Details": the hash and its parent, what
  it was trained on, how well it learned, where in the model (the strip of layers, in one
  sentence), what it spent, the report, and the chat-style telling of the change (request, steps, question, answer, work, result). Branches lists the branches
  with where each stands ("2 commits ahead, not merged"); the tags stand in the About column. Audit says
  whether the record is unaltered, checked in the reader's browser, the reports shared, and
  that the log as a file is asked of the agent. Never in the window: weights or numbers taken
  from them, tensor names, a file tree, a list of what differs by tensor; the word "tensor" is
  not used there. While a GPU works, the page says where, at what price, and under a yes with a
  cap the cap and what was spent. A question waits as words ("Answer it in your agent."), with
  no buttons.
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
- **One layout for every page** (the owner's word, 2026-12-02: "ensure balance in spacing
  and ensure a good design system"). One content width: the window less a gutter at each
  side (4 units, 2.5 under 1,400 wide, 1 in a narrow window), at most 1,280 pixels whatever the
  unit, centred; the bar
  and every page begin and end at its edges. One grid of twelve columns with a gap of 2 units,
  from 1,100 wide (one column below, but for the guide, which keeps two halves to 720). A page
  parts in halves, six columns and six: the first screen's words and its sample, a part's
  heading and its lines (the landing page, Settings, the sign-in), Home's two parts; the
  guide as one ruled grid; the rules of use on four columns and eight; Models' list across all
  twelve, and a model's page as a main column and its About column of 296, 24 apart. A rule between columns stands in the middle of their gap. One
  measure for a line of reading, about 66 letters. One scale of room (4, 8, 12, 16, 24, 32,
  48, 64, 96): 8 to 16 within a part, 16 from a heading to its content, 32 between the blocks
  of a part, 64 between parts, 48 at a page's top under the bar, 96 between the landing page's
  bands; where a rule parts two of them, it stands in the middle of their room. The whole
  design system, with the published source of each rule, is in `docs/the-window.md`, "Design
  system".
- **Two faces and one unit.** Geist Sans for every word; Geist Mono only for what a machine
  names or compares (a model's name, a hash, a data set's name, a diff, a measure before and
  after, a code to type). One unit sizes everything: the person's own browser size (16
  where they set none) up to 1,280 wide, then growing gently with the window to about 17 at
  1,920 and no more (the owner's word, 2026-12-02, of a model's page at 1,920: "it's too big";
  a hundredth of the width had made it 19.2 there), so nothing is small on a laptop and
  nothing oversized on a wide screen. Motion is quiet and answers what the person did, and stops under
  `prefers-reduced-motion`. The measures stand at the top of `apps/web/app/globals.css` and
  are held by `apps/web/lib/look.test.ts`.
- **Each colour means one thing**: blue is the person's to press or waits for them, green is
  done as it should be, amber is what a check found, red cannot be taken back. Moving around
  the window answers nothing: the tabs and the list of models are ink.
- **The proof, at a glance** (the owner's north, 2026-11-30: change control for AI models).
  Each commit is a row with a small rounded square, its short hash and one status: how its
  tests went, or that it was reverted; opened, it says the yes and whether it can be
  reverted. A model's counts (commits, branches, tags, the tests that stand) are said once, at
  the head of its page; the list of models carries a mark, and words only where the person is
  waited for. The list
  groups the models by whose repository on Hugging Face they come from: the person's own
  first, then each organization's under its name. LobotoRoboto keeps no teams of its own: a
  team is an organization on Hugging Face. A change report the agent shared is listed in
  the model's Audit, with its link in blue.
- **Nothing is said twice.** What the window shows about a model is told once, on its page. A count is said once, in words. The facts are not listed. More:
  [the-window.md](the-window.md).

## 8. Which models

**Any AI that can be fine-tuned with LoRA** (the owner's word, 2026-11-30: "I just want
something ubiquitous that works for all types of AIs"; 2026-12-02: "I just want to be as
agnostic as possible. LobotoRoboto should work with any AI that supports fine-tuning with
LoRA"), from what the Hugging Face libraries load from safetensors, small to big, on Hugging
Face's GPUs. To help a person recognise theirs, the types are said as Hugging Face names the
categories of its tasks, one plain line each: text (language models, translation, embeddings
and classifiers of text); vision (models that read pictures, and those that make pictures
and video); audio (speech to text, text to speech, and sound); multimodal (models that read
pictures or sound and answer in text); tabular (forecasting a series); robots (a robot's
policy); and others (anything else LoRA can fine-tune). What was tested is not said where a
person reads; what was measured stays in [measured.md](measured.md).

**No example ships** (the owner's word, 2026-12-02: "If we truly want to be agnostic, I don't
think we should have examples ... the user's agent can just explore on how to do it ... people
already do that in Hugging Face"). Every training runs by a recipe the person's agent writes:
a small Python module with `open(model)` and `loss(opened, batch, seed)`, and any of
`trainable`, `targets`, `rows`, `split`, `batch`, `measure`, `show`, `step`, `describe`,
`alpha`, `peft` (how an adapter kept beside the model is written in PEFT's layout) it needs
(`engine/src/lobotoroboto_engine/recipe.py`). The agent takes how to train a model from Hugging
Face's own material, never from memory and never from files of ours (the owner's word,
2026-12-02: "Always use Hugging Face own material and examples"): the model's card, the
library's documentation and its examples, and Hugging Face's own training skills where the
person has them. The `train` skill holds the contract, one short skeleton of its form, of no
type of AI, and the engine's helpers a recipe may call: from the engine a recipe imports only
the few public helpers of `lobotoroboto_engine.recipe` (its `Model` and `Data`, the two
openers, where LoRA sits in a language model, and diffusers' denoising, of pictures or of
clips). On the hosted service a recipe runs only in the person's own GPU job; a copy a person
runs themselves trains on that machine.

The engine knows no kind of model there: it maps the module the recipe trains to the tensors
of the model's files, lays the history over it, attaches LoRA (every linear layer, as PEFT's
"all-linear", unless the recipe names them), tries the recipe on a few rows, trains, measures
the rows held back before and after with the recipe's own measure and fixed seeds, merges into
the stored number format, stages, and reverts byte for byte. No model is built by hand or
tested one by one: every run proves itself by its check before and after, the yes and the way
back. A recipe that fails comes back to the agent as its plain error, and nothing is kept.

A commit keeps the recipe it was trained by, text and hash. The examples that shipped before
2026-12-02 are known to the engine by the sha256 of every version (`EARLIER` in `shipped.py`):
a commit made by one still reads, is exported by `log`, re-checks and reverts byte for byte, on
a computer's own copy too, where its tests run again by the text its records keep. A training planned
before recipes existed (before 2026-11-30), which names none, is not run again: it is refused
in a sentence that asks for it to be planned anew. The real runs on a GPU in `measured.md` were
made by the examples.

Each weight of the module a recipe trains is matched to its tensor in the model's files
exactly, by the name the library itself writes it under (transformers' own renaming on load,
taken back as its `save_pretrained` takes it back), or by its own name where the files hold
it; only a weight the library cannot name (one it makes of several tensors) is matched by its
shape and the end of its name, where one alone fits. So a picture encoder as wide as the
language model beside it is never mistaken for it. What a recipe made of the held-back rows
before and after stays what it is: words are answers; a picture or a sound is kept as itself,
of its type, as a test's output is, in the records' file storage, for the person alone (the
window shows a picture, and says a sound is one: it has nothing that plays).
`examine` says what a model is, read from its own files: its configuration, the library
classes it names, its parts, its number formats and its size, in plain words, for the agent to
write its recipe from.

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
recipe that opens a model with accelerate's `device_map="auto"` has it spread over all of a
machine's GPUs, each adapter matrix beside its layer; the engine's language and image openers
open on one GPU for now. The room a model needs is
about 2.5 bytes a parameter in half precision and two gigabytes, counted against all of a
machine's GPUs (Hugging Face rents up to eight H200 at once): a model larger than one GPU
holds is given several only where its recipe spreads it, and above $1 an hour none starts
but under the person's yes with a cap.

What follows is what the engine's language opener (`open_language_model`) opens, and what
stays a language model's.

If LoRA can fine-tune a language model, the language opener opens it, measured on a real copy
or not. A model opens when the engine can tell from the model itself that the standard library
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
its own `model_index.json` opens, on the same path, by the engine's denoising helpers.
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
the same path by the engine's denoising helpers, from rows of a picture to edit, the
instruction, and the picture it should become. The pipeline is handed the picture to edit as it
is; what it hands its denoiser begins, along one of its dimensions, with the latents it was
given (the picture's own latents follow them, as the pipeline lays them), and only that part
is noised and judged. Of a data file's columns of pictures, the one named (or else the last) is
the picture it should become, and the first other one the picture to edit. A test's input is a
row, since an edit needs a picture; its `show` gives the edited picture. A forgetting is the engine's own, as for every kind. Which image models
train is in `docs/models.md`.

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

On the hosted service the engine runs as a job on a Hugging Face GPU in the person's own
account, with their own sign-in, so the model's files and the cost are theirs. In a copy a
person runs themselves it runs on that machine, and what follows does not apply there:
nothing is rented, and no GPU, price or cap is named. Convex holds the rule and the app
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

Three tiers (the owner's word, 2026-12-02: "the team hosted pricing tier should be the best one
that has the best features. There should be an individual hosted pricing tier ... And the free
tier, which is the running locally lobotoroboto"):

- **Your own copy**, free: one person, on their own computer or server. Everything: any number
  of models, tests, the yes, commits, revert, the log. It trains on that machine. Open source,
  Apache-2.0.
- **Individual**, hosted, $29 a month, 14 days free: one person. Nothing to set up, any number
  of models, training on a GPU in their own Hugging Face account, a record held for them, and
  report links that open anywhere, each commit countersigned by the hosted service (section 5,
  "Countersigned report").
- **Team**, hosted, $39 a seat a month, 14 days free: a Hugging Face organization of the team's
  own (they create it on Hugging Face and add their members; LobotoRoboto provides none and only
  reads who is in it). Everything in Individual, and the organization's models under one plan,
  GPU time billed by Hugging Face to the organization rather than to each member, one log and one audit sheet across
  the team, each member's changes seen live, members who fine-tune side by side and merge, and
  review and merge by pull request on Hugging Face. It is the fullest tier, the one a buyer is
  led to.

Nothing is rented in Your own copy; in Individual the GPU is billed to the person's own Hugging
Face account. The Team tier's billing to the organization is what that tier is to do: it is
not built. There is no hosted free tier. After a hosted tier's 14 days, a person's models and log stay
readable and exportable, but no new change is made without a plan. Both hosted tiers are coming
soon: until they open, the hosted service is free for everyone. The GPU and the agent are never
part of a plan: the person pays Hugging Face for the GPU, by the minute, and their own agent's
plan for the agent, never us. The tiers are said in one place in the window
(`apps/web/lib/tiers.ts`), read by the landing page's Pricing, Settings and `llms.txt`; the paid
ones say "Coming soon" and have no button. The switch (`PLAN_LIMIT`) stays off and there is no
Stripe code; the limit built behind it is of the earlier plan (one model free) and is made to
fit these tiers before it is turned on; see [adding-stripe.md](adding-stripe.md).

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
  against a copy; it does not prove who made them. On the hosted service each commit's hash is
  countersigned (section 5): that proves the hosted service saw the hash at that time, not that
  what led to it was true. Built, and off until the owner makes the issuer.
- The digests of the yes, tests and check cannot be verified from the sheet alone.
- A hosted copy exists at https://lobotoroboto.com. It has had no outside users yet.
- Where the person's app shows no forms, what is the person's alone (deleting the account,
  committing a change that refuses less or after which a test that must refuse moved) cannot
  be answered: the agent says which apps can.
- Not built: Stripe.
- No example ships, and how well a recipe trains rests on the person's agent: a current
  frontier model writing from Hugging Face's own material. The quick trial catches a recipe
  that does not run; the check before and after, on rows held back, catches one that does not
  learn. Neither proves that a recipe trained the objective the person meant.
- What was measured on real models on a GPU (`measured.md`) was made by the examples that
  shipped before 2026-12-02. On a model stored in bf16, merging rounds the change to bf16 and
  the check measures what is kept: on SmolVLM it lost 7% of what the adapter gained.
- A recipe imports what the engine's job carries: its pinned libraries (transformers,
  diffusers, PEFT, accelerate and their kin). A model that only another library opens (timm,
  OpenCLIP, Chronos's own) does not open there.
- Models of graphs (the Hub's "Other" category) are not supported: the pinned transformers
  ships no model of graphs, and no model of graphs on the Hub stored in safetensors can be
  opened and trained by the libraries the engine uses.
- A copy a person runs themselves trains on that machine, by its own GPU or its processor,
  and rents no GPU: no price or cap is named there. There is no way yet from such a copy to a
  GPU job on Hugging Face.

## 13. The next step: change control, with the changes made for you

Written down on 2026-12-04, as the direction the owner chose ("this is a good north"), to be
planned from Monday 2026-12-07. Nothing in this section is built, and nothing in it is
decided as a rule yet: each point below that overturns a rule of sections 1 to 12 needs the
owner's word and a plan of its own before any code.

- **The north stays change control for model weights.** Fine-tuning by itself is sold by
  many, by the token. What is rare is the place where a model lives and every change to it is
  tested, approved, countersigned and revertible. The line: "Change control for your AI
  models. Every change tested, approved, signed and revertible. We can make the changes for
  you."
- **What is sold is the outcome**, as an AI-native service: the person's model, changed as
  they asked, with its countersigned report, in their own Hugging Face repository. A fixed
  price for each change, by the model's size, said before the yes; the card is authorized at
  the yes and charged when the change is committed, and released when it is thrown away.
  Every job has a hard cap on what it may cost us. A monthly plan with changes included
  comes later, for those who return. GPU minutes and tokens are never billed as such.
- **A doctor of LobotoRoboto's own**, for those who bring no agent: an eve agent on the
  hosted service, with one connection to the MCP server and the skills of `skills/` as they
  are (skills for a general agent, never an agent built by hand). Its model is paid by us.
  The owner's later word, the same day (said as what they are deciding, to be settled in
  Monday's plan): everyone on the hosted service uses this doctor and our GPU, and the free
  hosted way with the person's own agent and their own GPU is removed. The person may work in
  the window themselves, and their own agent may still drive the service if they want. All
  the code stays open, so a copy a person runs themselves remains possible: it has no
  countersignature and none of our GPU. Open: whether the MCP server stays the way a person's
  agent drives the service (recommended, since it is built and the doctor uses it too).
- **A place to ask in the window**: the person says what they want, reads the plan and its
  price, and gives their yes there. This is the first new thing to press since the rules of
  use.
- **The GPU on our account** for these jobs, on Hugging Face, inside the price, with a
  model's own code kept away from what our account can reach. The person still signs in with
  Hugging Face for their models and their repository.
- **Payment** through Stripe, which is the owner's to add.

- **Keeping a job's cost under its price.** The card is committed before any GPU starts:
  the whole price held at the yes, a small part of it kept as a deposit if the person
  abandons the job or throws away a change that passed the tests they agreed to. The request
  is screened before a price is said (the model opens, the data fits, the tests can be
  answered), and the recipe is tried on a few rows before it trains. The tests are agreed
  with the plan. A job has a set number of attempts inside its price. Only what a check
  finds is looked at by a person of ours, and each correction becomes part of a skill. A
  cheaper model does the routine steps. A card's hold lasts about a week (to be confirmed
  with Stripe), so a job ends within it.
- **What a job is thought to cost** (an estimate of 2026-12-04, not measured): a few dollars
  to about fifteen for a small model, thirty to eighty-five for a large one, which would
  leave 70 to 85 percent of a price of $99 or $499 after failures and retries. The prices are
  placeholders. The first real jobs replace these numbers.

What it would overturn: "LobotoRoboto has no doctor of its own" and "eve is not used"
(section 2), "the window only shows" (section 7), and "the GPU is always paid to Hugging
Face by the person, never to us" (sections 9 and 10).

Done so far: `eve` 1.9.0 is installed in the web app, with the AI SDK it requires (2026-12-04,
the owner's word). No agent is defined and nothing uses it.

Not known yet: whether eve drives the MCP server and its client fits the window; how a
model's own code is kept from our account; whether Hugging Face is content with customers'
jobs on our account; what a job costs and what a person will pay for it; and whether those
who buy fine-tuning want it with change control. The plan of Monday begins with the first
two.
