import { useState } from "react";
import { Globe, Link2, Loader2, Plus, ShieldCheck, X } from "lucide-react";
import { api } from "../api/client";
import { VerdictResultCard } from "../components/VerdictResultCard";
import type { ProvidersResponse, VerifyResponse } from "../types/api";

interface VerifyPageProps {
  providers: ProvidersResponse | null;
  onOpenSettings: () => void;
  onVerified: () => void;
}

const SAMPLE_CLAIMS = [
  "The World Health Organization declared the end of the COVID-19 global health emergency in May 2023.",
  "NASA's James Webb Space Telescope was launched in 2018 from Florida.",
  "The EU AI Act entered into force on August 1, 2024.",
];

export function VerifyPage({ providers, onOpenSettings, onVerified }: VerifyPageProps) {
  const [text, setText] = useState("");
  const [showSources, setShowSources] = useState(false);
  const [urlInput, setUrlInput] = useState("");
  const [sourceUrls, setSourceUrls] = useState<string[]>([]);
  const [useOnline, setUseOnline] = useState(true);
  const [useLocalDocs, setUseLocalDocs] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VerifyResponse | null>(null);

  const activeKey = providers?.active_provider ?? "gemini";
  const activeProv = providers?.providers[activeKey];
  const hasAIKey = Boolean(providers?.providers.gemini.configured || providers?.providers.groq.configured);

  const addUrl = () => {
    const trimmed = urlInput.trim();
    if (!trimmed) return;
    if (!/^https?:\/\//i.test(trimmed)) {
      setError("Source URL must start with http:// or https://");
      return;
    }
    if (!sourceUrls.includes(trimmed)) {
      setSourceUrls((prev) => [...prev, trimmed]);
    }
    setUrlInput("");
    setError(null);
  };

  const handleVerify = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const cleaned = text.trim();
    if (cleaned.length < 5) {
      setError("Enter a claim or AI-generated answer to verify.");
      return;
    }
    setLoading(true);
    try {
      const pendingUrls = [...sourceUrls];
      if (urlInput.trim() && /^https?:\/\//i.test(urlInput.trim()) && !pendingUrls.includes(urlInput.trim())) {
        pendingUrls.push(urlInput.trim());
      }
      const res = await api.verify({
        text: cleaned,
        source_urls: pendingUrls,
        use_online_search: useOnline,
        use_local_docs: useLocalDocs,
      });
      setResult(res);
      onVerified();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Verification failed. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      {/* Focused Header */}
      <div className="pt-4 text-center sm:pt-8">
        <div className="mx-auto mb-3 inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-blue-50 text-blue-700 ring-1 ring-blue-100">
          <ShieldCheck className="h-5.5 w-5.5" />
        </div>
        <h1 className="text-3xl font-semibold tracking-tight text-slate-900 sm:text-4xl">
          Verify claims with real evidence.
        </h1>
        <p className="mx-auto mt-2.5 max-w-xl text-sm text-slate-500 sm:text-base">
          Paste a factual claim or AI-generated answer. VeriScan retrieves sources, checks consistency, and returns a clear verdict.
        </p>
      </div>

      {/* Prominent Input Card */}
      <form onSubmit={handleVerify} className="vs-card p-4 sm:p-5">
        <label htmlFor="verify-input" className="sr-only">
          Claim or AI-generated answer
        </label>
        <textarea
          id="verify-input"
          rows={5}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste a factual claim or an AI-generated answer to check against sources..."
          className="w-full resize-y rounded-xl border border-slate-200 bg-slate-50/50 p-4 text-[15px] leading-relaxed text-slate-900 placeholder-slate-400 transition-colors focus:border-blue-600 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600/15"
        />

        {/* Optional Source URLs (collapsed by default for clean UX) */}
        {showSources && (
          <div className="mt-3 space-y-2.5 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5">
            <div className="flex gap-2">
              <input
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    addUrl();
                  }
                }}
                placeholder="https://example.gov/report (optional source URL)"
                className="vs-input py-2 text-xs"
              />
              <button type="button" onClick={addUrl} className="vs-btn-secondary shrink-0 px-3 py-2 text-xs">
                <Plus className="h-3.5 w-3.5" />
                Add
              </button>
            </div>
            {sourceUrls.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {sourceUrls.map((u) => (
                  <span
                    key={u}
                    className="inline-flex max-w-full items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] text-slate-700"
                  >
                    <Link2 className="h-3 w-3 shrink-0 text-blue-600" />
                    <span className="max-w-[220px] truncate">{u}</span>
                    <button
                      type="button"
                      onClick={() => setSourceUrls((prev) => prev.filter((item) => item !== u))}
                      className="text-slate-400 hover:text-red-600"
                      aria-label={`Remove ${u}`}
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                ))}
              </div>
            )}
            <div className="flex flex-wrap gap-5 pt-1 text-xs text-slate-600">
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={useOnline}
                  onChange={(e) => setUseOnline(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                />
                <Globe className="h-3.5 w-3.5 text-slate-400" />
                Search online sources (OpenAlex, Wikipedia, Web)
              </label>
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={useLocalDocs}
                  onChange={(e) => setUseLocalDocs(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                />
                Include uploaded documents
              </label>
            </div>
          </div>
        )}

        {/* Action Bar */}
        <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => setShowSources((v) => !v)}
              className="vs-btn-ghost text-xs"
            >
              <Link2 className="h-3.5 w-3.5" />
              {showSources ? "Hide source options" : "Add source URLs / options"}
            </button>
            <button
              type="button"
              onClick={onOpenSettings}
              className="text-xs text-slate-400 hover:text-slate-700"
            >
              {hasAIKey
                ? `${activeProv?.display_name ?? "AI"} active`
                : "No AI key set · configure Gemini or Groq"}
            </button>
          </div>
          <button type="submit" disabled={loading} className="vs-btn-primary sm:min-w-[140px]">
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Verifying...
              </>
            ) : (
              "Verify"
            )}
          </button>
        </div>

        {error && (
          <div role="alert" className="mt-3 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700">
            {error}
          </div>
        )}
      </form>

      {/* Subtle Example Claims */}
      {!result && !loading && (
        <div className="flex flex-wrap items-center justify-center gap-2">
          <span className="text-xs text-slate-400">Try:</span>
          {SAMPLE_CLAIMS.map((sample, i) => (
            <button
              key={i}
              type="button"
              onClick={() => setText(sample)}
              className="max-w-xs truncate rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-600 transition-colors hover:border-blue-300 hover:text-blue-700"
            >
              {sample}
            </button>
          ))}
        </div>
      )}

      {/* Result */}
      {result && <VerdictResultCard result={result} />}
    </div>
  );
}
