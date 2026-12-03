import { withAuth } from "@workos-inc/authkit-nextjs";
import { redirect } from "next/navigation";
import { Sidebar } from "@/components/sidebar";

export const instant = false;

export default async function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const { user } = await withAuth();
  if (!user) redirect("/login");

  return (
    <div className="flex min-h-screen">
      <Sidebar />
      <main className="flex-1 min-w-0">
        <div className="border-b border-border h-14 flex items-center px-6">
          <div className="ml-auto flex items-center gap-3">
            <span className="text-xs text-muted">{user.email}</span>
            <div className="w-7 h-7 rounded-full bg-accent-subtle flex items-center justify-center text-xs font-medium text-accent">
              {(user.firstName?.[0] || user.email?.[0] || "U").toUpperCase()}
            </div>
          </div>
        </div>
        <div className="p-6">{children}</div>
      </main>
    </div>
  );
}
