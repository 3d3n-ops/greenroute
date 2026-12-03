const API_BASE = process.env.INFERGY_API_URL || "http://localhost:8000";

export async function apiFetch(
  path: string,
  apiKey: string,
  init?: RequestInit,
) {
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
