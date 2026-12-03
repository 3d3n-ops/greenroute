import { Activity, DollarSign, Leaf, Zap, Clock } from "lucide-react";
import { StatCard } from "@/components/stat-card";

export default function DashboardPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Overview</h1>
        <p className="text-sm text-muted mt-0.5">
          Your organization&apos;s compute at a glance.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Requests"
          value="0"
          sub="Last 30 days"
          icon={Activity}
        />
        <StatCard
          label="Cost"
          value="$0.00"
          sub="Last 30 days"
          icon={DollarSign}
        />
        <StatCard
          label="Carbon Saved"
          value="0g CO₂"
          sub="vs. US average grid"
          icon={Leaf}
        />
        <StatCard
          label="Avg Latency"
          value="—"
          sub="TTFT median"
          icon={Clock}
        />
      </div>

      <div className="border border-border rounded-md p-6 bg-surface">
        <h2 className="text-sm font-medium mb-4">Daily Usage</h2>
        <div className="flex items-center justify-center h-48 text-sm text-muted">
          Usage chart will appear once you make your first API call.
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-border rounded-md p-6 bg-surface">
          <h2 className="text-sm font-medium mb-4">Usage by Model</h2>
          <div className="flex items-center justify-center h-32 text-sm text-muted">
            No data yet.
          </div>
        </div>
        <div className="border border-border rounded-md p-6 bg-surface">
          <h2 className="text-sm font-medium mb-4">Quick Start</h2>
          <div className="space-y-3">
            <div className="text-xs text-muted">
              Send your first request:
            </div>
            <pre className="text-xs font-mono bg-surface-elevated rounded-md p-3 overflow-x-auto">
{`curl https://api.infergy.ai/v1/chat/completions \\
  -H "Authorization: Bearer inf_live_..." \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello"}]
  }'`}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
