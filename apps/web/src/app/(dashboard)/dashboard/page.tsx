import { Activity, DollarSign, Leaf, Clock } from "lucide-react";
import { StatCard } from "@/components/stat-card";
import { internalFetch } from "@/lib/api";
import { DailyChart } from "@/components/daily-chart";

export const instant = false;

interface UsageSummary {
  period_days: number;
  total_requests: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_cost_usd: number;
  total_carbon_grams: number;
  avg_latency_ms: number | null;
  avg_ttft_ms: number | null;
}

interface DailyPoint {
  date: string;
  requests: number;
  cost_usd: number;
  tokens: number;
}

interface ModelRow {
  model: string;
  provider: string;
  requests: number;
  output_tokens: number;
  cost_usd: number;
  avg_latency_ms: number | null;
}

async function getData() {
  try {
    const [summary, daily, byModel] = await Promise.all([
      internalFetch<UsageSummary>("/usage/summary?days=30"),
      internalFetch<DailyPoint[]>("/usage/daily?days=30"),
      internalFetch<ModelRow[]>("/usage/by-model?days=30"),
    ]);
    return { summary, daily, byModel, error: null };
  } catch {
    return {
      summary: null,
      daily: [] as DailyPoint[],
      byModel: [] as ModelRow[],
      error: "Could not connect to the Infergy API.",
    };
  }
}

function fmt(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return n.toLocaleString();
}

export default async function DashboardPage() {
  const { summary, daily, byModel, error } = await getData();

  const requests = summary?.total_requests ?? 0;
  const cost = summary?.total_cost_usd ?? 0;
  const carbon = summary?.total_carbon_grams ?? 0;
  const ttft = summary?.avg_ttft_ms;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Overview</h1>
        <p className="text-sm text-muted mt-0.5">
          Your organization&apos;s compute at a glance.
        </p>
      </div>

      {error && (
        <div className="border border-warning/30 rounded-md p-3 bg-warning/5 text-sm text-warning">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Requests"
          value={fmt(requests)}
          sub="Last 30 days"
          icon={Activity}
        />
        <StatCard
          label="Cost"
          value={`$${cost.toFixed(2)}`}
          sub="Last 30 days"
          icon={DollarSign}
        />
        <StatCard
          label="Carbon Saved"
          value={`${carbon.toFixed(1)}g CO₂`}
          sub="vs. US average grid"
          icon={Leaf}
        />
        <StatCard
          label="Avg TTFT"
          value={ttft ? `${ttft.toFixed(0)}ms` : "—"}
          sub="Time to first token"
          icon={Clock}
        />
      </div>

      <div className="border border-border rounded-md p-6 bg-surface">
        <h2 className="text-sm font-medium mb-4">Daily Usage</h2>
        {daily.length > 0 ? (
          <DailyChart data={daily} />
        ) : (
          <div className="flex items-center justify-center h-48 text-sm text-muted">
            Usage chart will appear once you make your first API call.
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-border rounded-md overflow-hidden">
          <div className="px-4 py-3 bg-surface border-b border-border">
            <h2 className="text-sm font-medium">Usage by Model</h2>
          </div>
          {byModel.length > 0 ? (
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-surface text-left">
                  <th className="px-4 py-2 text-xs font-medium text-muted uppercase tracking-wider">Model</th>
                  <th className="px-4 py-2 text-xs font-medium text-muted uppercase tracking-wider text-right">Requests</th>
                  <th className="px-4 py-2 text-xs font-medium text-muted uppercase tracking-wider text-right">Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {byModel.map((r) => (
                  <tr key={`${r.model}-${r.provider}`} className="hover:bg-surface transition-colors">
                    <td className="px-4 py-2">
                      <span className="font-medium">{r.model}</span>
                      <span className="text-xs text-muted ml-1.5">{r.provider}</span>
                    </td>
                    <td className="px-4 py-2 font-mono text-xs text-right">{fmt(r.requests)}</td>
                    <td className="px-4 py-2 font-mono text-xs text-right">${r.cost_usd.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="flex items-center justify-center h-32 text-sm text-muted">
              No data yet.
            </div>
          )}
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
