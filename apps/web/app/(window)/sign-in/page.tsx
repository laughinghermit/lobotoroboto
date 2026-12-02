"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { SignIn } from "@/components/first";
import { useWindow, Waiting } from "@/components/shell";

// The sign-in page, at its own address: whoever is already signed in is taken home.
export default function SignInPage() {
  const { standing } = useWindow();
  const router = useRouter();
  const out = standing === "out";
  useEffect(() => {
    if (!out) router.replace("/");
  }, [out, router]);
  return out ? <SignIn /> : <Waiting />;
}
