import { useEffect, useState } from "react";
import { Download, ExternalLink, Search, Trash2, X } from "lucide-react";
import { api, formatTimestamp } from "../api/client";
import type { InvestigationDetail, InvestigationSummary } from "../types/api";

function verdictPill(inv: InvestigationSummary): { label: string; style: string } {
  const counts = inv.verdict_counts || {};
  if ((counts.refuted ?? 0) > 0 && (counts.supported ?? 0) === 0) {
    return { label: "CONTRADICTED", style: "bg-red-50 text-red-700 border-red-200" };
  }
  if ((counts.refuted ?? 0) > 0 || (counts.partially_supported ?? 0) > 0) {
    return { label: "PARTIALLY SUPPORTED", style: "bg-amber-50 text-amber-800 border-amber-200" };
  }
  if ((counts.supported ?? 0) > 0 && (counts.insufficient_evidence ?? 0) === 0) {
    return { label: "SUPPORTED", style: "bg-emerald-50 text-emerald-700 border-emerald-200" };
  }
  if ((counts.supported ?? 0) > 0) {
    return { label: "PARTIALLY SUPPORTED", style: "bg-amber-50 text-amber-800 border-amber-200" };
  }
  return { label: "INSUFFICIENT EVIDENCE", style: "bg-slate-100 text-slate-600 border-slate-200" };
}

export function HistoryPage({ refreshToken }: { refreshToken: number }) {
  const [items, setItems] = useState<InvestigationSummary[]>([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [detail, setDetail] = useState<InvestigationDetail | null>(null);

  const load = async () => {
    setLoading(true);
    try {
      setItems(await api.listInvestigations(search));
    } catch {
      setItems([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [search, refreshToken]);

  const openDetail = async (id: string) => {
    try {
      setDetail(await api.getInvestigation(id));
    } catch {
      setDetail(null);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteInvestigation(id);
      if (detail?.id === id) setDetail(null);
      load();
    } catch {
      // ignore
    }
  };

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Verification History</h1>
        <p className="mt-1 text-sm text-slate-500">Past checks saved locally in SQLite, with PDF and JSON export.</p>
      </div>

      <div className="relative">
        <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search previous verifications..."
          className="vs-input pl-10"
        />
      </div>

      {loading ? (
        <div className="vs-card p-10 text-center text-sm text-slate-500">Loading history...</div>
      ) : items.length === 0 ? (
        <div className="vs-card p-10 text-center text-sm text-slate-500">
          No verification records found yet.
        </div>
      ) : (
        <div className="vs-card divide-y divide-slate-100 overflow-hidden">
          {items.map((inv) => {
            const vp = verdictPill(inv);
            return (
              <div key={inv.id} className="flex flex-col gap-3 px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
                <button onClick={() => openDetail(inv.id)} className="min-w-0 flex-1 text-left">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold ${vp.style}`}>
                      {vp.label}
                    </span>
                    {inv.is_synthetic_demo && (
                      <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                        Demo
                      </span>
                    )}
                    <span className="text-xs text-slate-400">{formatTimestamp(inv.created_at)}</span>
                  </div>
                  <div className="mt-1 truncate text-sm font-medium text-slate-900 hover:text-blue-700">
                    {inv.title}
                  </div>
                </button>
                <div className="flex shrink-0 items-center gap-1">
                  <a
                    href={api.exportUrl(inv.id, "pdf")}
                    download
                    className="vs-btn-ghost p-2"
                    title="Export PDF report"
                  >
                    <Download className="h-4 w-4" />
                  </a>
                  <button
                    onClick={() => handleDelete(inv.id)}
                    className="vs-btn-ghost p-2 hover:text-red-600"
                    aria-label={`Delete ${inv.title}`}
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {detail && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-sm" onClick={() => setDetail(null)} />
          <div
            role="dialog"
            aria-modal="true"
            aria-label="Saved verification detail"
            className="relative z-10 flex max-h-[85vh] w-full max-w-2xl flex-col rounded-2xl border border-slate-200 bg-white shadow-xl"
          >
            <div className="flex items-start justify-between gap-4 border-b border-slate-200 px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">{detail.title}</h3>
                <p className="text-xs text-slate-500">{formatTimestamp(detail.created_at)}</p>
              </div>
              <button
                onClick={() => setDetail(null)}
                aria-label="Close detail"
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 space-y-4 overflow-y-auto p-5 text-sm">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-slate-700">
                {detail.ai_answer}
              </div>
              {detail.claims.map((c) => (
                <div key={c.id} className="space-y-1.5 rounded-xl border border-slate-200 p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-semibold uppercase text-slate-700">{c.verdict.replace(/_/g, " ")}</span>
                  </div>
                  <p className="font-medium text-slate-900">{c.original_text}</p>
                  <p className="text-xs text-slate-600">{c.reasoning}</p>
                  {c.evidence.length > 0 && (
                    <ul className="space-y-1 pt-1 text-xs">
                      {c.evidence.slice(0, 3).map((e) => (
                        <li key={e.id} className="flex items-center gap-1.5 text-slate-500">
                          <span className="font-medium text-slate-700">[{e.stance}]</span>
                          {e.source_url ? (
                            <a
                              href={e.source_url}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-1 text-blue-700 hover:underline"
                            >
                              {e.source_title}
                              <ExternalLink className="h-3 w-3" />
                            </a>
                          ) : (
                            <span>{e.source_title}</span>
                          )}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
            </div>
            <div className="flex justify-end gap-2 border-t border-slate-200 px-5 py-3">
              <a href={api.exportUrl(detail.id, "json")} download className="vs-btn-secondary px-3 py-1.5 text-xs">
                Export JSON
              </a>
              <a href={api.exportUrl(detail.id, "pdf")} download className="vs-btn-primary px-3 py-1.5 text-xs">
                Export PDF
              </a>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
