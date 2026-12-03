# Working on one model as a team

How several people change one model together, through its repository on Hugging Face.

The shared thing is the model's repository on Hugging Face. Who belongs to the team, who
may open a pull request and who may merge are set there, in the repository's or the
organization's settings: LobotoRoboto keeps no members and no roles.

The loop, each person in their own agent:

1. Clone the repository's model (`examine`), and branch it (`examine` with `branch`).
2. Commit changes, each under the person's own yes.
3. Send them as a pull request (`push` with `pull_request` and `to`). It adds to
   `lobotoroboto-log/`, the repository's log of commits: one file for each commit it does
   not hold yet, named by the commit's hash, by the sender's Hugging Face name, written once
   and never changed. Two pull requests never edit a common file of it. The log is its
   description, and it holds no list of the person's facts, because others read it. Before
   it is opened the engine checks that the repository holds the model this branch began from
   and that the files it sends were not changed there since. Hugging Face opens a
   pull request made by a program as a draft that nobody can merge, so the engine marks it
   ready, and where the sign-in may not, the agent says so and the person marks it ready on
   Hugging Face. Once it is merged, a second one is refused with the true reason: its
   changes are there already, pull first.
4. Review and merge on Hugging Face.
5. Pull (`examine` with `pull: true`): what the others merged comes in whole, read tensor by
   tensor, and this model's own commits stay laid over it. It is asked, staged, decided by
   the full check-up, and reverted as one commit, whose parents are this model's HEAD and the
   repository's revision. A tensor both sides changed, a changed tokenizer, chat format or
   index of the weights, or a configuration that alters the model is refused before anything
   is asked, in a sentence that names what collides.

What a repository's log tells of commits that came in is read strictly and quoted, never
followed, and is marked where its hashes cannot be computed again. A revision with no such
log is pulled all the same, and the commit says so. The same words work between two models
of one person: a merge (`plan` with `from`) lays another branch's
commits over this one, and where both changed a tensor it adds both changes onto what the two
last shared; the tests of both branches decide. A pull does not combine a tensor so, for now:
one both sides changed is refused.
