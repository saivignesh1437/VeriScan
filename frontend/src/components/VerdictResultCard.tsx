import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  ExternalLink,
  FileJson,
  FileText,
  HelpCircle,
  XCircle,
} from "lucide-react";
import { api, formatTimestamp } from "../api/client";
import type { EvidenceSource, SimpleVerdict, VerifyResponse } from "../types/api";

const VERDICT_STYLE: Record<
  SimpleVerdict,
  {
    bg: string;
    border: string;
    text: string;
    badgeBg: string;
    Icon: typeof CheckCircle2;
  }
> = {
  SUPPORTED: {
    bg: "bg-emerald-50",
    border: "border-emerald-200",
    text: "text-emerald-800",
    badgeBg: "bg-emerald-600 text-white",
    Icon: CheckCircle2,
  },
  "PARTIALLY SUPPORTED": {
    bg: "bg-amber-50",
    border: "border-amber-200",
    text: "text-amber-800",
    badgeBg: "bg-amber-500 text-white",
    Icon: AlertTriangle,
  },
  CONTRADICTED: {
    bg: "bg-red-50",
    border: "border-red-200",
    text: "text-red-800",
    badgeBg: "bg-red-600 text-white",
    Icon: XCircle,
  },
  "INSUFFICIENT EVIDENCE": {
    bg: "bg-slate-100",
    border: "border-slate-300",
    text: "text-slate-700",
    badgeBg: "bg-slate-600 text-white",
    Icon: HelpCircle,
  },
};

function tierLabel(tier: string): string {
  const map: Record<string, string> = {
    official_gov: "Official / Gov",
    research: "Research",
    institutional: "Institutional",
    reputable: "Reputable Media",
    local_doc: "Uploaded Doc",
    supplied_url: "Supplied URL",
    web: "Web Source",
  };
  return map[tier] ?? "Source";
}

function SourceList({ items, tone }: { items: EvidenceSource[]; tone: "support" | "contradict" }) {
  const borderClass = tone === "support" ? "border-emerald-100" : "border-red-100";
  const dotClass = tone === "support" ? "bg-emerald-500" : "bg-red-500";
  return (
    <div className="space-y-2.5">
      {items.map((src, idx) => (
        <div key={`${src.url ?? src.title}-${idx}`} className={`rounded-xl border ${borderClass} bg-white p-3.5`}>
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2">
              <span className={`h-2 w-2 shrink-0 rounded-full ${dotClass}`} />
              {src.url ? (
                <a
                  href={src.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex min-w-0 items-center gap-1 text-sm font-medium text-blue-700 hover:underline"
                >
                  <span className="truncate">{src.title}</span>
                  <ExternalLink className="h-3.5 w-3.5 shrink-0" />
                </a>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-900">
                  <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                  <span>
                    {src.title}
                    {src.page_number != null ? ` (p. ${src.page_number})` : ""}
                  </span>
                </span>
              )}
            </div>
            <span className="shrink-0 rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
              {tierLabel(src.source_tier)}
            </span>
          </div>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-600">{src.summary}</p>
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-400">
            <span className="font-mono">{src.domain}</span>
            {src.publication_date && <span>Published: {src.publication_date}</span>}
            <span>Retrieved: {formatTimestamp(src.retrieved_at)}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

export function VerdictResultCard({ result }: { result: VerifyResponse }) {
  const [showClaims, setShowClaims] = useState(false);
  const style = VERDICT_STYLE[result.verdict] ?? VERDICT_STYLE["INSUFFICIENT EVIDENCE"];
  const Icon = style.Icon;

  const basisLabel =
    result.verification_basis === "evidence_backed"
      ? "Evidence-backed (live sources)"
      : result.verification_basis === "local_documents"
      ? "Local documents"
      : "No direct sources retrieved";

  const providerLabel =
    result.provider_used === "gemini"
      ? `Gemini${result.model_used ? ` · ${result.model_used}` : ""}`
      : result.provider_used === "groq"
      ? `Groq${result.model_used ? ` · ${result.model_used}` : ""}`
      : "Local checks";

  return (
    <section aria-label="Verification result" className="vs-card overflow-hidden">
      {/* Verdict Hero Banner */}
      <div className={`border-b ${style.border} ${style.bg} px-6 py-5`}>
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${style.badgeBg}`}>
              <Icon className="h-5 w-5" />
            </span>
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-widest text-slate-500">Verdict</div>
              <h2 className={`text-xl font-bold tracking-tight sm:text-2xl ${style.text}`}>{result.verdict}</h2>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-lg border border-slate-200/80 bg-white/80 px-3 py-1.5 text-xs font-semibold text-slate-800">
              <span className="font-normal text-slate-500">Evidence strength: </span>
              {result.evidence_strength}
            </span>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600">
          <span>{basisLabel}</span>
          <span className="text-slate-300">•</span>
          <span>Analyzed via {providerLabel}</span>
          <span className="text-slate-300">•</span>
          <span>{formatTimestamp(result.created_at)}</span>
        </div>
      </div>

      {/* Body */}
      <div className="space-y-6 p-6">
        {/* Explanation */}
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">Explanation</h3>
          <p className="mt-1.5 text-[15px] leading-relaxed text-slate-800">{result.explanation}</p>
        </div>

        {/* Supporting Evidence */}
        {result.supporting_evidence.length > 0 && (
          <div>
            <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-emerald-700">
              Supporting Evidence ({result.supporting_evidence.length})
            </h3>
            <SourceList items={result.supporting_evidence} tone="support" />
          </div>
        )}

        {/* Contradicting Evidence — shown ONLY when applicable */}
        {result.contradicting_evidence.length > 0 && (
          <div>
            <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-red-700">
              Contradicting Evidence ({result.contradicting_evidence.length})
            </h3>
            <SourceList items={result.contradicting_evidence} tone="contradict" />
          </div>
        )}

        {/* Final Note */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Final Note</div>
          <p className="mt-1 text-sm leading-relaxed text-slate-600">{result.final_note}</p>
        </div>

        {/* Warnings (if fallback/rate-limit/unreachable URL occurred) */}
        {result.warnings.length > 0 && (
          <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
            <div className="font-semibold">Service notices</div>
            <ul className="mt-1 list-disc space-y-0.5 pl-4">
              {result.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Individual Claim Breakdown (only shown when > 1 claim extracted) */}
        {result.claims.length > 1 && (
          <div className="border-t border-slate-100 pt-4">
            <button
              onClick={() => setShowClaims((v) => !v)}
              className="flex w-full items-center justify-between text-left text-sm font-medium text-slate-700 hover:text-slate-900"
            >
              <span>Individual claims checked ({result.claims.length})</span>
              {showClaims ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
            </button>
            {showClaims && (
              <div className="mt-3 space-y-2.5">
                {result.claims.map((c, idx) => {
                  const cs = VERDICT_STYLE[c.verdict] ?? VERDICT_STYLE["INSUFFICIENT EVIDENCE"];
                  return (
                    <div key={idx} className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className={`rounded-md border px-2 py-0.5 text-[11px] font-semibold ${cs.bg} ${cs.border} ${cs.text}`}>
                          {c.verdict}
                        </span>
                        <span className="text-[11px] font-medium text-slate-500">Strength: {c.evidence_strength}</span>
                      </div>
                      <p className="mt-2 text-sm font-medium text-slate-900">{c.claim}</p>
                      <p className="mt-1 text-xs leading-relaxed text-slate-600">{c.explanation}</p>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* Subtle Export Row */}
        <div className="flex flex-wrap items-center justify-end gap-2 border-t border-slate-100 pt-4">
          <a href={api.exportUrl(result.id, "json")} download className="vs-btn-ghost text-xs">
            <FileJson className="h-3.5 w-3.5" />
            Export JSON
          </a>
          <a href={api.exportUrl(result.id, "pdf")} download className="vs-btn-secondary px-3 py-1.5 text-xs">
            <Download className="h-3.5 w-3.5" />
            Export PDF
          </a>
        </div>
      </div>
    </section>
  );
}
