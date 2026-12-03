import Link from "next/link";
import { withAuth } from "@workos-inc/authkit-nextjs";

export const instant = false;

export default async function Home() {
  const { user } = await withAuth();

  return (
    <div className="flex flex-col items-center justify-center min-h-screen gap-8">
      <div className="flex flex-col items-center gap-3">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded bg-accent" />
          <h1 className="text-2xl font-semibold tracking-tight">Infergy</h1>
        </div>
        <p className="text-muted text-sm max-w-md text-center">
          Green compute platform for AI. Carbon-aware inference, serving, and
          training — efficient on latency, cost, and emissions.
        </p>
      </div>

      {user ? (
        <Link
          href="/dashboard"
          className="px-4 py-2 text-sm font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors"
        >
          Go to Dashboard
        </Link>
      ) : (
        <Link
          href="/login"
          className="px-4 py-2 text-sm font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors"
        >
          Sign in
        </Link>
      )}
    </div>
  );
}
