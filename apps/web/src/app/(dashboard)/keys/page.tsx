"use client";

import { useState, useEffect, useCallback } from "react";
import { Key, Plus, Copy, Check, Trash2, Loader2 } from "lucide-react";
import { listKeys, createKey, revokeKey } from "@/app/actions/keys";

interface ApiKeyRow {
  id: string;
  key_prefix: string;
  name: string | null;
  scopes: string[];
  rate_limit_rpm: number;
  rate_limit_tpm: number;
  spend_limit_usd: number | null;
  is_active: boolean;
  created_at: string;
  last_used_at: string | null;
}

export default function KeysPage() {
  const [keys, setKeys] = useState<ApiKeyRow[]>([]);
  const [newKeyPlaintext, setNewKeyPlaintext] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [showCreate, setShowCreate] = useState(false);
  const [name, setName] = useState("");
  const [loading, setLoading] = useState(false);
  const [fetching, setFetching] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchKeys = useCallback(async () => {
    setFetching(true);
    try {
      const data = await listKeys();
      setKeys(data);
      setError(null);
    } catch {
      setError("Could not load API keys.");
    } finally {
      setFetching(false);
    }
  }, []);

  useEffect(() => {
    fetchKeys();
  }, [fetchKeys]);

  async function handleCreate() {
    setLoading(true);
    setError(null);
    try {
      const result = await createKey(name);
      setNewKeyPlaintext(result.key);
      setShowCreate(false);
      setName("");
      await fetchKeys();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to create key.");
    } finally {
      setLoading(false);
    }
  }

  async function handleRevoke(keyId: string) {
    try {
      await revokeKey(keyId);
      await fetchKeys();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to revoke key.");
    }
  }

  async function copyKey() {
    if (!newKeyPlaintext) return;
    await navigator.clipboard.writeText(newKeyPlaintext);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-lg font-semibold">API Keys</h1>
          <p className="text-sm text-muted mt-0.5">
            Manage keys for the Infergy API. Keys are shown once at creation.
          </p>
        </div>
        <button
          onClick={() => setShowCreate(true)}
          className="flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors"
        >
          <Plus className="w-3.5 h-3.5" />
          Create key
        </button>
      </div>

      {error && (
        <div className="border border-destructive/30 rounded-md p-3 bg-destructive/5 text-sm text-destructive">
          {error}
        </div>
      )}

      {newKeyPlaintext && (
        <div className="border border-accent rounded-md p-4 bg-accent-subtle">
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm font-medium text-accent">
              New API key created
            </span>
            <button
              onClick={() => setNewKeyPlaintext(null)}
              className="text-xs text-muted hover:text-foreground"
            >
              Dismiss
            </button>
          </div>
          <p className="text-xs text-muted mb-3">
            Copy this key now. You won&apos;t be able to see it again.
          </p>
          <div className="flex items-center gap-2">
            <code className="flex-1 text-xs font-mono bg-background rounded px-3 py-2 border border-border truncate">
              {newKeyPlaintext}
            </code>
            <button
              onClick={copyKey}
              className="flex items-center gap-1 px-3 py-2 text-xs font-medium border border-border rounded-md hover:bg-surface-elevated transition-colors"
            >
              {copied ? (
                <Check className="w-3.5 h-3.5 text-accent" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
        </div>
      )}

      {showCreate && (
        <div className="border border-border rounded-md p-4 bg-surface">
          <h2 className="text-sm font-medium mb-3">Create API Key</h2>
          <div className="space-y-3">
            <div>
              <label className="block text-xs text-muted mb-1">
                Key name (optional)
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g., production, staging"
                className="w-full px-3 py-1.5 text-sm border border-border rounded-md bg-background focus:outline-none focus:ring-1 focus:ring-accent"
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleCreate();
                }}
              />
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => {
                  setShowCreate(false);
                  setName("");
                }}
                className="px-3 py-1.5 text-sm border border-border rounded-md hover:bg-surface-elevated transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={handleCreate}
                disabled={loading}
                className="flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors disabled:opacity-50"
              >
                {loading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                {loading ? "Creating..." : "Create"}
              </button>
            </div>
          </div>
        </div>
      )}

      <div className="border border-border rounded-md overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-surface text-left">
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider">
                Name
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider">
                Prefix
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider">
                Scopes
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider">
                Rate Limit
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider">
                Status
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider">
                Last Used
              </th>
              <th className="px-4 py-2.5 text-xs font-medium text-muted uppercase tracking-wider w-10" />
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {fetching && keys.length === 0 && (
              <tr>
                <td
                  colSpan={7}
                  className="px-4 py-8 text-center text-sm text-muted"
                >
                  <Loader2 className="w-5 h-5 mx-auto mb-2 animate-spin text-muted" />
                  Loading keys...
                </td>
              </tr>
            )}
            {!fetching && keys.length === 0 && (
              <tr>
                <td
                  colSpan={7}
                  className="px-4 py-8 text-center text-sm text-muted"
                >
                  <Key className="w-5 h-5 mx-auto mb-2 text-muted" />
                  No API keys yet. Create one to get started.
                </td>
              </tr>
            )}
            {keys.map((k) => (
              <tr key={k.id} className="hover:bg-surface transition-colors">
                <td className="px-4 py-2.5 font-medium">
                  {k.name || "Unnamed"}
                </td>
                <td className="px-4 py-2.5 font-mono text-xs text-muted">
                  {k.key_prefix}...
                </td>
                <td className="px-4 py-2.5">
                  <div className="flex gap-1">
                    {k.scopes.map((s) => (
                      <span
                        key={s}
                        className="inline-flex items-center px-1.5 py-0.5 text-[11px] font-medium rounded bg-accent-subtle text-accent"
                      >
                        {s}
                      </span>
                    ))}
                  </div>
                </td>
                <td className="px-4 py-2.5 font-mono text-xs">
                  {k.rate_limit_rpm} RPM
                </td>
                <td className="px-4 py-2.5">
                  <span
                    className={`inline-flex items-center gap-1 text-xs font-medium ${
                      k.is_active
                        ? "text-accent"
                        : "text-muted"
                    }`}
                  >
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        k.is_active ? "bg-accent" : "bg-muted"
                      }`}
                    />
                    {k.is_active ? "Active" : "Revoked"}
                  </span>
                </td>
                <td className="px-4 py-2.5 text-xs text-muted">
                  {k.last_used_at
                    ? new Date(k.last_used_at).toLocaleDateString()
                    : "Never"}
                </td>
                <td className="px-4 py-2.5">
                  {k.is_active && (
                    <button
                      onClick={() => handleRevoke(k.id)}
                      className="p-1 rounded hover:bg-surface-elevated text-muted hover:text-destructive transition-colors"
                      title="Revoke key"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
