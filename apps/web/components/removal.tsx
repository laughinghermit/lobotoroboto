"use client";

// What cannot be taken back, in Settings: deleting the account. It is asked by the person's
// agent (`remove` with `account`) and answered only in the form their agent's app shows, which
// their agent cannot fill (the owner's word, 2026-11-30). The window only says so, and shows
// the question while it waits. Nothing here is pressed. (Removing a model is asked for by the
// person's agent too: its question shows on the model's page, once.)

import { api } from "@lobotoroboto/convex/api";
import { Asking } from "@/components/sheets";
import { Item, ItemContent, ItemDescription, ItemTitle } from "@/components/ui/item";
import { useQuery } from "@/lib/live";

/** The request to delete the account that waits, if one does. */
function useWaiting() {
  const waiting = useQuery(api.requests.waiting);
  return (waiting ?? []).find((each) => each.action === "delete_account")?.id ?? null;
}

/** In Settings: one line that says how the account is deleted. */
function DeleteRow() {
  return (
    <Item render={<li />} className="rounded-none border-t-border px-0">
      <ItemContent>
        {/* Red: what cannot be taken back. */}
        <ItemTitle className="font-normal text-destructive">Delete this account</ItemTitle>
        <ItemDescription>Ask your agent: its app asks you in a form.</ItemDescription>
      </ItemContent>
    </Item>
  );
}

/** The question, while it waits for the person's answer in their agent's app. */
function DeleteQuestion() {
  const waiting = useWaiting();
  return waiting ? <Asking id={waiting} answers={[]} /> : null;
}

export const DeleteAccount = { Row: DeleteRow, Question: DeleteQuestion };
