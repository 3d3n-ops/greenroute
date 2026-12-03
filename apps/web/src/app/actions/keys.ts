"use server";

import { keysFetch } from "@/lib/api";

interface ApiKeyRow {
  id: string;
  key_prefix: string;
  name: string | null;
  scopes: string[];
  allowed_models: string[];
  rate_limit_rpm: number;
  rate_limit_tpm: number;
  spend_limit_usd: number | null;
  is_active: boolean;
  created_at: string;
  last_used_at: string | null;
}

interface CreateKeyResult {
  key: string;
  id: string;
  key_prefix: string;
  name: string | null;
  message: string;
}

export async function listKeys(): Promise<ApiKeyRow[]> {
  try {
    return await keysFetch<ApiKeyRow[]>("");
  } catch {
    return [];
  }
}

export async function createKey(name: string): Promise<CreateKeyResult> {
  return keysFetch<CreateKeyResult>("", {
    method: "POST",
    body: JSON.stringify({
      name: name || null,
      scopes: ["inference"],
    }),
  });
}

export async function revokeKey(keyId: string): Promise<void> {
  await keysFetch(`/${keyId}`, { method: "DELETE" });
}
