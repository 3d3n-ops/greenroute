"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  Key,
  BarChart3,
  Leaf,
  Settings,
  Users,
  Zap,
} from "lucide-react";

const nav = [
  { href: "/dashboard", label: "Overview", icon: LayoutDashboard },
  { href: "/usage", label: "Usage", icon: BarChart3 },
  { href: "/keys", label: "API Keys", icon: Key },
];

const navSecondary = [
  { href: "/carbon", label: "Carbon", icon: Leaf },
  { href: "/team", label: "Team", icon: Users },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="flex flex-col w-56 shrink-0 border-r border-border bg-surface h-screen sticky top-0">
      <div className="flex items-center gap-2 px-4 h-14 border-b border-border">
        <div className="w-6 h-6 rounded bg-accent flex items-center justify-center">
          <Zap className="w-3.5 h-3.5 text-white" />
        </div>
        <span className="text-sm font-semibold tracking-tight">Infergy</span>
      </div>

      <nav className="flex-1 px-2 py-3 space-y-0.5">
        {nav.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || pathname.startsWith(href + "/");
          return (
            <Link
              key={href}
              href={href}
              className={`flex items-center gap-2.5 px-2.5 py-1.5 text-[13px] rounded-md transition-colors ${
                active
                  ? "bg-accent-subtle text-accent font-medium"
                  : "text-muted hover:text-foreground hover:bg-surface-elevated"
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </Link>
          );
        })}

        <div className="pt-4 pb-1 px-2.5">
          <span className="text-[11px] font-medium uppercase tracking-wider text-muted">
            Platform
          </span>
        </div>

        {navSecondary.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || pathname.startsWith(href + "/");
          return (
            <Link
              key={href}
              href={href}
              className={`flex items-center gap-2.5 px-2.5 py-1.5 text-[13px] rounded-md transition-colors ${
                active
                  ? "bg-accent-subtle text-accent font-medium"
                  : "text-muted hover:text-foreground hover:bg-surface-elevated"
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </Link>
          );
        })}
      </nav>

      <div className="px-4 py-3 border-t border-border">
        <div className="flex items-center gap-2">
          <div className="w-6 h-6 rounded-full bg-accent-subtle flex items-center justify-center text-[11px] font-medium text-accent">
            I
          </div>
          <span className="text-xs text-muted truncate">infergy.ai</span>
        </div>
      </div>
    </aside>
  );
}
