# The audit sheet

What the tool `log` hands over, and how to check it.

The tool `log` hands over one sheet. It opens with what model this is and a table of its
commits, then tells each commit in the same parts and order: its kind, how it was done and
in which layers, what was asked, the yes and the agent it came through, its tests with the
answers before and after, the check's numbers, the findings, the changed tensors with their
fingerprints, and what its hash was made from. A commit's hash is the sha256 of its
parents' hashes, its kind, the changed tensors' fingerprints and the digests of the yes, the
tests and the check, with its time; it is written with the commit and never changed.

To check it, follow the sheet's own last section (six steps): take each commit's "Hashed
from" text exactly as it stands, hash it with sha256, and see that it is the commit's hash
and that its first parent is the commit before it; see that the newest hash is the head's;
and read the changed tensors from the model's files and compare their fingerprints. The
digests of the yes, the tests and the check can be checked against LobotoRoboto's records
only, not against the sheet alone. The sheet is not signed, holds no answer of a model to a
harmful request and no secret, and a commit made before 2026-11-27 has no hash. The browser
check `branches` computes the chain again from a sheet (see [checks.md](checks.md)).

## A countersigned report

On the hosted service, a commit's change report also carries its hash countersigned by the
hosted service (docs/design.md, "Countersigned report"): a JWT made by Vercel's KMS with a key
only the hosted service can use. The report checks it in the reader's browser. To check it by
hand, with any JWT library (for example `jose`'s `compactVerify`):

1. Its subject (`sub`) is the commit's hash, the sha256 of the report's "How to verify" text.
2. Its issuer (`iss`) is LobotoRoboto's hosted issuer: **to be filled in once it is made:
   `https://kms.vercel.com/<issuer id>`**.
3. Its signature holds under the key of its `kid` at `<issuer>/jwks.json`. A key the service has
   since retired is no longer there; the report then carries it, and its fingerprint is the one
   KMS published.
4. Its time (`iat`) is when the hosted service signed it, by Vercel's clock. Its expiry (`exp`)
   is not checked: it is a statement made at that time.

A copy run by its owner has no such key, and its report says that its chain vouches only for
itself.
