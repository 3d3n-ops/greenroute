const API_BASE = process.env.INFERGY_API_URL || "http://localhost:8000";

export async function apiFetch<T = unknown>(
  path: string,
  apiKey: string,
  init?: RequestInit,
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });
  if (!res.ok) {
    throw new Error(`API ${res.status}: ${await res.text()}`);
  }
  return res.json();
}

function getAdminKey(): string {
  const key = process.env.INFERGY_ADMIN_KEY;
  if (!key) throw new Error("INFERGY_ADMIN_KEY not set");
  return key;
}

export async function internalFetch<T = unknown>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  return apiFetch<T>(`/internal${path}`, getAdminKey(), init);
}

export async function keysFetch<T = unknown>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  return apiFetch<T>(`/v1/keys${path}`, getAdminKey(), init);
}
