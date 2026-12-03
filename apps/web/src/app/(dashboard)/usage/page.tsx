import { BarChart3, Coins, Cpu, Clock } from "lucide-react";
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

export default async function UsagePage() {
  const { summary, daily, byModel, error } = await getData();

  const totalTokens = (summary?.total_input_tokens ?? 0) + (summary?.total_output_tokens ?? 0);
  const cost = summary?.total_cost_usd ?? 0;
  const requests = summary?.total_requests ?? 0;
  const ttft = summary?.avg_ttft_ms;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Usage</h1>
        <p className="text-sm text-muted mt-0.5">
          Token usage, costs, and performance across all models.
        </p>
      </div>

      {error && (
        <div className="border border-warning/30 rounded-md p-3 bg-warning/5 text-sm text-warning">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Total Tokens"
          value={fmt(totalTokens)}
          sub="Input + output, 30 days"
          icon={Cpu}
        />
        <StatCard
          label="Total Cost"
          value={`$${cost.toFixed(2)}`}
          sub="30 days"
          icon={Coins}
        />
        <StatCard
          label="Requests"
          value={fmt(requests)}
          sub="30 days"
          icon={BarChart3}
        />
        <StatCard
          label="Avg TTFT"
          value={ttft ? `${ttft.toFixed(0)}ms` : "—"}
          sub="Time to first token"
          icon={Clock}
        />
      </div>

      <div className="border border-border rounded-md p-6 bg-surface">
        <h2 className="text-sm font-medium mb-4">Daily Cost</h2>
        {daily.length > 0 ? (
          <DailyChart data={daily} />
        ) : (
          <div className="flex items-center justify-center h-48 text-sm text-muted">
            Cost chart will appear once you make your first API call.
          </div>
        )}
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
            {byModel.length === 0 ? (
              <tr>
                <td
                  colSpan={6}
                  className="px-4 py-8 text-center text-sm text-muted"
                >
                  No usage data yet.
                </td>
              </tr>
            ) : (
              byModel.map((r) => (
                <tr
                  key={`${r.model}-${r.provider}`}
                  className="hover:bg-surface transition-colors border-t border-border"
                >
                  <td className="px-4 py-2.5 font-medium">{r.model}</td>
                  <td className="px-4 py-2.5 text-muted">{r.provider}</td>
                  <td className="px-4 py-2.5 font-mono text-right">{fmt(r.requests)}</td>
                  <td className="px-4 py-2.5 font-mono text-right">{fmt(r.output_tokens)}</td>
                  <td className="px-4 py-2.5 font-mono text-right">${r.cost_usd.toFixed(4)}</td>
                  <td className="px-4 py-2.5 font-mono text-right">
                    {r.avg_latency_ms ? `${r.avg_latency_ms.toFixed(0)}ms` : "—"}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
