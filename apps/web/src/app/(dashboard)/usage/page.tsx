import { BarChart3, Coins, Cpu, Clock } from "lucide-react";
import { StatCard } from "@/components/stat-card";

export default function UsagePage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Usage</h1>
        <p className="text-sm text-muted mt-0.5">
          Token usage, costs, and performance across all models.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Total Tokens"
          value="0"
          sub="Input + output, 30 days"
          icon={Cpu}
        />
        <StatCard
          label="Total Cost"
          value="$0.00"
          sub="30 days"
          icon={Coins}
        />
        <StatCard
          label="Requests"
          value="0"
          sub="30 days"
          icon={BarChart3}
        />
        <StatCard
          label="Avg TTFT"
          value="—"
          sub="Time to first token"
          icon={Clock}
        />
      </div>

      <div className="border border-border rounded-md p-6 bg-surface">
        <h2 className="text-sm font-medium mb-4">Daily Cost</h2>
        <div className="flex items-center justify-center h-48 text-sm text-muted">
          Cost chart will appear once you make your first API call.
        </div>
      </div>

      <div className="border border-border rounded-md overflow-hidden">
        <div className="px-4 py-3 bg-surface border-b border-border">
          <h2 className="text-sm font-medium">Usage by Model</h2>
        </div>
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-surface text-left">
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider">
                Model
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider">
                Provider
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider text-right">
                Requests
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider text-right">
                Tokens
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider text-right">
                Cost
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider text-right">
                Avg Latency
              </th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td
                colSpan={6}
                className="px-4 py-8 text-center text-sm text-muted"
              >
                No usage data yet.
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
