import type {
  ConnectionTestResult,
  DocumentChunk,
  DocumentItem,
  DocumentSearchResponse,
  InvestigationDetail,
  InvestigationSummary,
  ProvidersResponse,
  VerifyPayload,
  VerifyResponse,
} from "../types/api";

const API_BASE = "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) {
        msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      const txt = await res.text().catch(() => "");
      if (txt) msg = txt.slice(0, 200);
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  verify: (payload: VerifyPayload) =>
    request<VerifyResponse>("/verify", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getProviders: () => request<ProvidersResponse>("/providers"),
  testProvider: (provider: "gemini" | "groq", model?: string) =>
    request<ConnectionTestResult>("/providers/test", {
      method: "POST",
      body: JSON.stringify({ provider, model }),
    }),
  updateProviderSettings: (payload: {
    ai_provider?: "gemini" | "groq";
    gemini_model?: string;
    groq_model?: string;
    enable_online_search?: boolean;
    enable_url_checks?: boolean;
  }) =>
    request<ProvidersResponse>("/providers/settings", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  listDocuments: () => request<DocumentItem[]>("/documents"),
  uploadDocuments: (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return request<DocumentItem[]>("/documents/upload", { method: "POST", body: fd });
  },
  getDocumentChunks: (docId: string) => request<DocumentChunk[]>(`/documents/${docId}/chunks`),
  searchDocuments: (query: string, top_k = 6) =>
    request<DocumentSearchResponse>("/documents/search", {
      method: "POST",
      body: JSON.stringify({ query, top_k }),
    }),
  deleteDocument: (docId: string) => request<{ status: string }>(`/documents/${docId}`, { method: "DELETE" }),

  listInvestigations: (search?: string) => {
    const qs = search?.trim() ? `?search=${encodeURIComponent(search.trim())}` : "";
    return request<InvestigationSummary[]>(`/investigations${qs}`);
  },
  getInvestigation: (id: string) => request<InvestigationDetail>(`/investigations/${id}`),
  deleteInvestigation: (id: string) => request<{ status: string }>(`/investigations/${id}`, { method: "DELETE" }),
  exportUrl: (invId: string, format: "pdf" | "json") => `${API_BASE}/investigations/${invId}/export/${format}`,
  resetData: () => request<{ status: string }>("/data/reset", { method: "DELETE" }),
};

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso.slice(0, 16);
  }
}
