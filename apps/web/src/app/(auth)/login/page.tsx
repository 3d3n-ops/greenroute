import { redirect } from "next/navigation";
import { getSignInUrlSafe } from "@/lib/auth";

export const instant = false;

export default async function LoginPage() {
  const signInUrl = await getSignInUrlSafe();
  redirect(signInUrl);
}
