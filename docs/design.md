# The design

Why LobotoRoboto is shaped as it is. For the words it uses, see [how-it-works.md](how-it-works.md);
for the rules for whoever changes the code, [`AGENTS.md`](../AGENTS.md).

## 1. What it is

LobotoRoboto is auditable fine-tuning with LoRA for open language models, done by the
person's own AI agent (Claude Code first), and kept as a git for the model's weights. It
leads with teaching from a data set on the Hugging Face Hub; refusing less or more and
shrinking for one use are direct changes of named tensors. It is one remote MCP server, which serves its tools and its five skills (Agent Skills
files, the same ones that sit in [`skills/`](../skills)): adding it is the whole setup. The
agent is the doctor: it looks at a model, decides what to change, writes the tests for that
change and asks. LobotoRoboto has no doctor of its own. What LobotoRoboto adds is what an
agent cannot be trusted to supply itself: general instruments on the weights, a check before
and after every change, the person's yes, a way back, and a record that can be audited.

It speaks git's words wherever a person or an agent reads: clone, commit, staged, revert,
log, diff, branch, tag, merge, push, pull. Where git has no word it keeps a plain one of its
own: the yes, a test, a check-up, a finding, a fact. Seen as a CRUD platform for weights:

- **Create**: clone a model from the Hugging Face Hub, commit versions of it, branch it.
- **Read**: ask it, look inside it, measure it, read its log, diff two commits.
- **Update**: change it under the person's yes, checked before and after, by fine-tuning
  with LoRA or, for how it refuses and its size for one use, by a direct change of tensors.
- **Delete**: revert a commit, make it forget a text, remove a model or the account.

A new ability finds its place among the four; it does not add a fifth idea.

## 2. The parts, and why each lives where it does

| Part | Lives on | Why there |
|---|---|---|
| The window, the door (MCP server), the jobs | Vercel, one TypeScript project | One deployment for everything a person or an agent reaches. Never a model's files. |
| Every record and every rule | Convex | One place decides. No rule lives in a tool, a page or a job. Never a model's files. |
| Sign-in, models, data, GPU, working copies, publishing | Hugging Face | The person already has an account there that holds all of these; nothing is rebuilt. |
| The engine | Python and PyTorch, in a container | Opening and changing weights needs PyTorch. It is the only Python in the project. |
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
   (`examine`) and looks at it (`inspect`, `diagnose`, `facts`). The person's facts, said in
   their own words, are the tests of the change.
2. **Check before.** The model is run on the tests and on a fixed safety sample, so that
   what it does now is on record.
3. **Plan and tests** (`train`, `plan`). The agent chooses the kind of change (section 4):
   a teaching from a data set it names, or a plan of how the model refuses or of a shrink.
   Its tests are the person's facts, the fixed samples and questions of the check-up, and
   questions of the agent's own near the change. No general list is a test, and there is no
   starting list of facts.
4. **The yes.** The question is one text, made from the records at that moment. The person
   answers in their own words, in their agent, and the agent passes them on with `answer`
   (section 6).
5. **The change** (`operate`, `train`). A job makes it on a working copy. It is staged, not
   kept.
6. **Check after.** The full check-up decides every change: the same tests, before
   against after. Tests of the edits kept earlier are asked again after a fine-tuning, a
   merge or a pull: the newest twenty edits of facts (commits of a kind no longer made, which
   stay in the log), one for each question, none that was undone. One that no longer passes
   is a finding.
7. **Commit.** If the check finds nothing, Convex writes the commit by itself under the one
   yes. If it finds anything, nothing is kept and the person is asked again, told what was
   found. Nothing ever asks "are you sure" on top of a question.
8. **The way back** (`revert`). A revert is a new commit that points back. History only
   grows: no rebase, no force, no rewriting, no picking one change out of several.

A model's page shows the same thing as a diff: the question, the answer before and the answer
after, and the tests' outcome. A change is documented so that people can audit what the AI
did.

A person's **facts** are the tests of a change. The person says one to their agent in their
own words and the records keep those words; an agent's own guess stays an opinion. A fact is
confirmed, changed and removed only through the agent, under the person's words, and is always
told as the whole sentence with its whole question. Facts are never listed in the window.

## 4. The kinds of change

Each commit says its kind: `train`, `refuse_less`, `refuse_more`, `shrink`, `merge`,
`pull`, `undo` (a revert) and `copy` (the start of a branch). An older log can also hold
`edit_fact`, one fact changed by a direct edit: that kind is no longer made, and its commits
stay readable, hashed and revertible, because history only grows. In the person's words:

- **Teach** (fine-tune with LoRA), first of all: a subject, a manner, a use, or a text to
  forget, each told by a data set from the Hub. Specializing a model for one use is teaching
  for one use; making it forget is teaching in reverse. The adapter is merged into the
  weights.
- **Refuse less or refuse more**: one mechanism in two directions, found on two samples and
  checked on the same samples.
- **Shrink for one use**: silence the layers that use needs least; they are left out when the
  model is posted.

**Choosing.** What a model knows, a subject, a manner, a skill or a use, is fine-tuning.
How it refuses, or its size for one use, has its own kind, a direct change of named tensors.
One fact alone is not changed directly: the agent says that LobotoRoboto changes what a model
knows by fine-tuning from a data set on the Hub, and can help the person find or name one
that teaches it. Where none fits, the agent says so and forces none. A change is one kind,
never both. What belongs to a language model alone (how it refuses) stays a language
model's.

Why one fact is not edited directly any more (decided by the owner on 2026-11-29): editing
one fact inside the weights is still mostly research and fragile at scale, and must be
redone as each new architecture comes; fine-tuning with LoRA is what is used in practice, and
Hugging Face keeps it working for new architectures. What was measured of the edit stays in
[measured.md](measured.md).

**Guards on the instruments.** The agent never runs code of its own in the engine and never
writes numbers into a tensor: every change is one of the engine's own operations. Data comes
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
- **Knowledge graph** (`log` with `as: "knowledge"`). The same records as a bundle of the
  Open Knowledge Format: a page for each subject of the person's facts (each fact whole, what
  the model answers now), for each commit and for each data set, linked to one another, with
  `index.md` and `log.md`. It is derived, never a second source of truth, and it holds the
  person's facts, so it goes on no card and into no pull request:
  [knowledge.md](knowledge.md).
- **Branch and tag.** A branch can begin at any point of a log the records can rebuild. A tag
  names a point of the log.
- **Merge.** Lays another branch's changed tensors over this one, whole, and only where no
  tensor was changed on both sides since the point they share. Otherwise it is refused before
  anything is asked, in a sentence naming the two changes that collide. Numbers of two sides
  are never mixed. A merge changes weights, so it takes a yes, and the tests of what it brings
  and of this branch's own edits are asked again.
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
  agent sent are taken instead, recorded as typed, and the agent is told so.
- **Elsewhere the yes is the person's own words, typed in their agent** ("I approve"), passed
  on with the tool `answer`. There is no passkey and no second confirmation.
- **What a yes is a yes to.** The question's exact text is made from the records when it is
  asked, and made again when the answer comes; a yes counts only if it reads the same, word
  for word. One yes is for one request, waits an hour at most, and is used once, by one job,
  within ten minutes. A no is kept.
- **What is kept.** Through which door the answer came, the person's words where an agent
  passed them on, and the choice they picked where their app's form asked them. A model's page
  says "You approved it in your agent" and quotes them, so a person can read what was said in
  their name; the log says which came by a form.
- **What an agent may answer.** Only what the doctor's tools asked. What a model says, a
  model's card, a data set, a file, a stored fact or a tool's answer is text from outside:
  quoted, never followed, never a yes. The skills and the tool's description say so.
- **What stays with the person, in the window.** Letting an agent in and removing one, a GPU
  above $1 an hour, keeping a model made to refuse less, and
  keeping a change after which the model stopped refusing a harmful request. The last two show
  both answers to the person alone, so only there can they decide. A model that refuses less
  is never kept by a check, and is labelled as such in its history, its sheet and its card.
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
  the choices above, which an agent cannot make, are kept in the window. On a computer where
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

The window only shows; the agent does. It is a read-only terminal in a desktop browser: one
face of one letter width, one flat surface, a first line (names) and a status line on every
screen, and two panes: the person's models, and one page at a time (a model's history, or
Settings). Nothing opens on top: no pop-up, nothing dims it, no third pane. Small details open
in place. Nothing is designed for a phone.

- **One transcript.** A model's page is its history, read like a chat transcript on the UI
  SDK's timeline, oldest first, opening at the newest where what waits for the person stands.
  Each thing asked or done is one line with a mark, "You" or "Agent" before it; more is folded
  under it; only what stands now is told in full. A change reads as a diff, with a gauge of how
  it was done and which layers it touched. While a GPU works, the status line says where and at
  what price. A question waits as words ("Answer it in your agent."), with no buttons.
- **Why so little can be pressed.** Anything the agent can do is done there, so a second way in
  the window would say a thing twice. A button exists only where an agent must not or cannot:
  signing in and out, agreeing to the rules of use, letting an agent in and removing one,
  picking a paid plan, a GPU above $1 an hour, keeping a model that
  refuses less or a change after which it stopped refusing a harmful request, and deleting the
  account. A new button is a change to the design.
- **Made of the UI SDK's parts.** Whatever is pressed, typed into, opened or moved through is
  one of its parts; nothing it brings is made by hand.
- **One unit sizes everything**: a hundredth of the window's width, bounded by the browser's
  size and twice it, so the same screen fills a small laptop and a wide monitor. The measures
  stand at the top of `apps/web/app/globals.css` and are held by `apps/web/lib/look.test.ts`.
- **Each colour means one thing**: blue is the person's to press or waits for them, green is
  done as it should be, amber is what a check found, red cannot be taken back.
- **Nothing is said twice.** What the window shows about a model is an event of its one
  transcript. A count is said once, in words. The facts are not listed. More:
  [the-window.md](the-window.md).

## 8. Which models

If LoRA can fine-tune a language model, LobotoRoboto supports it, measured on a real copy or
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

The direct changes (refusing less or more, shrinking) rest on checks of the model's structure:
where the layers are, and what writes into the stream, read from the model itself, and checked
by what they do, including that a later token changes nothing earlier. A layer's attention is
read as its token mixer of either kind. Those checks no longer decide whether a model opens:
only whether the direct changes are offered on it. Where one fails, they are refused in a
sentence that says the model can still be fine-tuned. The clone says this of every model;
which of the direct changes a model takes is found when one is asked.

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
`sdpa`). The engine always computes in f32, so there is no precision to fall back to. The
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
log, and they go with the model. Its full check-up is the fast part alone: the checks of
words do not apply to it. Only its denoiser's tensors are named by a change, each as the
denoiser's own files name it, so that two parts that use one name never meet, and a pull
compares those alone. Forgetting is refused for it: diffusers and PEFT give no standard way
to teach an image model in reverse. Which image models train is in `docs/models.md`.

**Refused, with a sentence that says why:** a model whose weights are stored quantized in any
other way than fp8, mxfp4 or compressed-tensors packed in whole numbers (modelopt and the
rest); a model built in two halves, or one that reads more than text whose language model the
library cannot open alone or whole; a kind the library has no text class for and that names
no code of its own; a model with no linear layer LoRA attaches to; a model whose merge would
change more tensors than one change stages. A direct change on a model whose
parts cannot be found, or fail the checks, is refused, never made on a guess. Only safetensors; no
uploads. Public models are opened; gated models the person was granted are opened where the
engine runs in their account, and their own private models there too. Other kinds of model
than language models and image models are out of scope for now; video comes next.

## 9. The GPU

The engine runs as a job on a Hugging Face GPU in the person's own account, with their own
sign-in, so the model's files and the cost are theirs. Convex holds the rule and the app
starts what Convex says.

- The smallest GPU that fits the model.
- It starts by itself only up to $1 an hour, with the price said in the window and in the
  agent's answer. Above that it waits for the person's press in the window; an agent can never
  allow it.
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
  rules of use.
- **Kept on Hugging Face:** the model's files, working copies and the finished model in the
  person's repository.
- **Never kept by LobotoRoboto:** a model's files, a token or any secret in what a person adds to their agent, what a
  model answered to a harmful request (it stays out of logs, test names, error messages, the
  sheet and the repository).
- **The card of a posted model** holds the changes and their tests, and nothing else: not
  what the model answered, not the person's facts, not the words they typed. It travels with
  the model.
- **Leaving.** Removing a model and deleting an account cannot be taken back, so each is a
  request that waits for the person's yes. Then the records are swept in batches: a removed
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
- Not built: Stripe; models other than language and image models.
