import { useState } from "react";
import { Eye, FileText, FileUp, Search, Trash2, X } from "lucide-react";
import { api, formatBytes, formatTimestamp } from "../api/client";
import type { DocumentChunk, DocumentItem, DocumentSearchResponse } from "../types/api";

interface DocumentsPageProps {
  documents: DocumentItem[];
  onRefresh: () => Promise<void>;
}

export function DocumentsPage({ documents, onRefresh }: DocumentsPageProps) {
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchRes, setSearchRes] = useState<DocumentSearchResponse | null>(null);
  const [inspectDoc, setInspectDoc] = useState<DocumentItem | null>(null);
  const [chunks, setChunks] = useState<DocumentChunk[]>([]);

  const handleUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setMessage(null);
    try {
      const res = await api.uploadDocuments(Array.from(files));
      const ok = res.filter((d) => d.status === "indexed").length;
      const bad = res.filter((d) => d.status === "failed");
      await onRefresh();
      if (bad.length > 0) {
        setMessage({ type: "err", text: `${bad[0].original_filename}: ${bad[0].error_message ?? "Failed to parse."}` });
      } else {
        setMessage({ type: "ok", text: `Indexed ${ok} document(s) for verification.` });
      }
    } catch (err) {
      setMessage({ type: "err", text: err instanceof Error ? err.message : "Upload failed." });
    } finally {
      setUploading(false);
    }
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (query.trim().length < 2) return;
    setSearching(true);
    try {
      setSearchRes(await api.searchDocuments(query.trim()));
    } catch (err) {
      setMessage({ type: "err", text: err instanceof Error ? err.message : "Search failed." });
    } finally {
      setSearching(false);
    }
  };

  const handleInspect = async (doc: DocumentItem) => {
    setInspectDoc(doc);
    try {
      setChunks(await api.getDocumentChunks(doc.id));
    } catch {
      setChunks([]);
    }
  };

  const handleDelete = async (doc: DocumentItem) => {
    try {
      await api.deleteDocument(doc.id);
      await onRefresh();
    } catch (err) {
      setMessage({ type: "err", text: err instanceof Error ? err.message : "Delete failed." });
    }
  };

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Reference Documents</h1>
          <p className="mt-1 text-sm text-slate-500">
            Upload PDF, TXT, or MD files to verify claims against your own primary documents.
          </p>
        </div>
        <label className="vs-btn-primary shrink-0 cursor-pointer self-start whitespace-nowrap sm:self-auto">
          <FileUp className="h-4 w-4" />
          {uploading ? "Uploading..." : "Upload File"}
          <input
            type="file"
            multiple
            accept=".pdf,.txt,.md"
            className="sr-only"
            disabled={uploading}
            onChange={(e) => handleUpload(e.target.files)}
          />
        </label>
      </div>

      {message && (
        <div
          className={`rounded-xl border px-4 py-3 text-sm ${
            message.type === "ok"
              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
              : "border-red-200 bg-red-50 text-red-700"
          }`}
        >
          {message.text}
        </div>
      )}

      {/* Search */}
      <form onSubmit={handleSearch} className="vs-card flex flex-col gap-2 p-4 sm:flex-row">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search passages across uploaded documents..."
            className="vs-input pl-9"
          />
        </div>
        <button type="submit" disabled={searching || query.trim().length < 2} className="vs-btn-secondary shrink-0">
          {searching ? "Searching..." : "Search"}
        </button>
      </form>

      {searchRes && (
        <div className="vs-card space-y-2.5 p-5">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>{searchRes.total_hits} matching passage(s)</span>
            <button onClick={() => { setSearchRes(null); setQuery(""); }} className="text-blue-700 hover:underline">
              Clear
            </button>
          </div>
          {searchRes.hits.map((h) => (
            <div key={h.id} className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 text-sm">
              <div className="mb-1 text-xs font-medium text-slate-700">
                {h.document_title}
                {h.page_number != null ? ` · Page ${h.page_number}` : ""}
              </div>
              <p className="text-slate-600">{h.content}</p>
            </div>
          ))}
        </div>
      )}

      {/* Table */}
      {documents.length === 0 ? (
        <div className="vs-card px-6 py-12 text-center">
          <FileText className="mx-auto h-7 w-7 text-slate-300" />
          <p className="mt-3 text-sm font-medium text-slate-700">No documents uploaded yet</p>
          <p className="mt-1 text-xs text-slate-500">
            VeriScan still verifies claims online without local files. Upload PDFs or TXTs whenever you want to check against private reports.
          </p>
        </div>
      ) : (
        <div className="vs-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs font-medium uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-3">Filename</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3">Pages</th>
                  <th className="px-4 py-3">Size</th>
                  <th className="px-4 py-3">Added</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {documents.map((doc) => (
                  <tr key={doc.id} className="hover:bg-slate-50/70">
                    <td className="max-w-[260px] px-4 py-3 font-medium text-slate-900">
                      <div className="flex min-w-0 items-center gap-2">
                        <span className="truncate" title={doc.original_filename}>{doc.original_filename}</span>
                        {doc.is_synthetic_demo && (
                          <span className="shrink-0 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                            Demo
                          </span>
                        )}
                      </div>
                      {doc.error_message && <p className="mt-0.5 text-xs text-red-600">{doc.error_message}</p>}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-md px-2 py-0.5 text-xs font-medium ${
                          doc.status === "indexed"
                            ? "bg-emerald-50 text-emerald-700"
                            : "bg-red-50 text-red-700"
                        }`}
                      >
                        {doc.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-slate-600">{doc.page_count}</td>
                    <td className="px-4 py-3 text-slate-500">{formatBytes(doc.file_size_bytes)}</td>
                    <td className="px-4 py-3 text-xs text-slate-500">{formatTimestamp(doc.created_at)}</td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1">
                        {doc.status === "indexed" && (
                          <button
                            onClick={() => handleInspect(doc)}
                            aria-label={`Inspect ${doc.original_filename}`}
                            className="vs-btn-ghost p-1.5"
                          >
                            <Eye className="h-4 w-4" />
                          </button>
                        )}
                        <button
                          onClick={() => handleDelete(doc)}
                          aria-label={`Delete ${doc.original_filename}`}
                          className="vs-btn-ghost p-1.5 hover:text-red-600"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {inspectDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-sm" onClick={() => setInspectDoc(null)} />
          <div
            role="dialog"
            aria-modal="true"
            aria-label={`Passages for ${inspectDoc.original_filename}`}
            className="relative z-10 flex max-h-[82vh] w-full max-w-2xl flex-col rounded-2xl border border-slate-200 bg-white shadow-xl"
          >
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">{inspectDoc.original_filename}</h3>
                <p className="text-xs text-slate-500">
                  {inspectDoc.page_count} page(s) · {inspectDoc.chunk_count} passage(s)
                </p>
              </div>
              <button
                onClick={() => setInspectDoc(null)}
                aria-label="Close document preview"
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 space-y-3 overflow-y-auto p-5">
              {chunks.map((c) => (
                <div key={c.id} className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-sm">
                  <div className="mb-1 text-xs font-medium text-slate-500">
                    Passage #{c.chunk_index + 1}
                    {c.page_number != null ? ` · Page ${c.page_number}` : ""}
                  </div>
                  <p className="leading-relaxed text-slate-700">{c.content}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
