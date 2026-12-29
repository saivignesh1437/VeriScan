import { ShieldCheck } from "lucide-react";
import type { NavTab, ProvidersResponse } from "../types/api";

interface TopNavProps {
  tab: NavTab;
  onSelect: (tab: NavTab) => void;
  providers: ProvidersResponse | null;
}

const TABS: { id: NavTab; label: string }[] = [
  { id: "verify", label: "Verify" },
  { id: "documents", label: "Documents" },
  { id: "history", label: "History" },
  { id: "settings", label: "Settings" },
];

export function TopNav({ tab, onSelect, providers }: TopNavProps) {
  const activeKey = providers?.active_provider ?? "gemini";
  const activeInfo = providers?.providers[activeKey];
  const anyConfigured = Boolean(providers?.providers.gemini.configured || providers?.providers.groq.configured);

  let statusText = "Local mode";
  let dotClass = "bg-slate-400";
  if (activeInfo?.configured) {
    statusText = `${activeInfo.display_name.replace("Google ", "")} configured`;
    dotClass = "bg-emerald-500";
  } else if (anyConfigured) {
    const other = activeKey === "gemini" ? providers?.providers.groq : providers?.providers.gemini;
    statusText = `${other?.display_name.replace("Google ", "")} configured`;
    dotClass = "bg-emerald-500";
  }

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-md">
      <div className="mx-auto max-w-5xl px-4 sm:px-6">
        <div className="flex h-14 items-center justify-between gap-3 sm:h-16">
          {/* Brand */}
          <button onClick={() => onSelect("verify")} className="flex shrink-0 items-center gap-2 text-left">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-700 text-white shadow-sm">
              <ShieldCheck className="h-4.5 w-4.5" />
            </span>
            <span className="text-base font-semibold tracking-tight text-slate-900">VeriScan</span>
          </button>

          {/* Desktop Tabs */}
          <nav className="hidden items-center gap-1 sm:flex" aria-label="Primary navigation">
            {TABS.map((t) => {
              const active = tab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => onSelect(t.id)}
                  className={`whitespace-nowrap rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
                    active ? "bg-slate-100 text-slate-900" : "text-slate-500 hover:bg-slate-50 hover:text-slate-900"
                  }`}
                >
                  {t.label}
                </button>
              );
            })}
          </nav>

          {/* Subtle API Status */}
          <button
            onClick={() => onSelect("settings")}
            title="Open API provider settings"
            className="inline-flex shrink-0 items-center gap-2 whitespace-nowrap rounded-full border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 transition-colors hover:border-slate-300 hover:text-slate-900"
          >
            <span className={`h-2 w-2 rounded-full ${dotClass}`} />
            <span>{statusText}</span>
          </button>
        </div>

        {/* Mobile Tabs (clean 2nd row, zero horizontal overflow) */}
        <nav className="grid grid-cols-4 gap-1 border-t border-slate-100 py-2 sm:hidden" aria-label="Mobile navigation">
          {TABS.map((t) => {
            const active = tab === t.id;
            return (
              <button
                key={t.id}
                onClick={() => onSelect(t.id)}
                className={`rounded-lg px-2 py-1.5 text-center text-xs font-medium transition-colors ${
                  active ? "bg-slate-100 text-slate-900" : "text-slate-500 hover:bg-slate-50 hover:text-slate-900"
                }`}
              >
                {t.label}
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
