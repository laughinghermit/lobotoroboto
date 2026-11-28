"use client";

// What cannot be taken back, and is the person's own to ask for in the window: deleting
// the account, in Settings. Pressing the button only asks, and the question's own red
// button is the yes. A question that waits is shown again after a reload. (Removing a
// model is asked for by the person's agent: its question shows on the model's page, once.)

import { api } from "@lobotoroboto/convex/api";
import type { Id } from "@lobotoroboto/convex/dataModel";
import { Button } from "@ui-sdk/react/button";
import { useMutation } from "convex/react";
import { useState } from "react";
import * as L from "@/components/looks";
import { Asking, Trouble } from "@/components/sheets";
import { useQuery } from "@/lib/live";
import { sentence } from "@/lib/yes";

const NOT_ASKED = "That could not be asked. Nothing changed.";

/** The request of this action that waits, or the one just raised. */
function useWaiting(action: "remove_model" | "delete_account", model?: Id<"models">) {
  const waiting = useQuery(api.requests.waiting);
  const found = (waiting ?? []).find(
    (each) => each.action === action && (model === undefined || each.model === model),
  );
  return found?.id ?? null;
}

/** In Settings: a row, and under it the question once it is asked. */
function DeleteRow() {
  const ask = useMutation(api.requests.askDeleteAccount);
  const waiting = useWaiting("delete_account");
  const [trouble, setTrouble] = useState<string | null>(null);

  async function press() {
    setTrouble(null);
    try {
      await ask({});
    } catch (error) {
      setTrouble(sentence(error, NOT_ASKED));
    }
  }

  return (
    <>
      <div className={L.row}>
        <span className={L.grow}>Delete this account</span>
        {waiting ? null : (
          <Button className={L.btnPlainSmall} onClick={press}>
            Delete
          </Button>
        )}
      </div>
      <Trouble>{trouble}</Trouble>
    </>
  );
}

function DeleteQuestion() {
  const waiting = useWaiting("delete_account");
  return waiting ? <Asking id={waiting} answers={[]} /> : null;
}

export const DeleteAccount = { Row: DeleteRow, Question: DeleteQuestion };
