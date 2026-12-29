import { useState } from "react";
import { CheckCircle2, Globe, Loader2, Plug, XCircle } from "lucide-react";
import { api } from "../api/client";
import type { ConnectionTestResult, ProvidersResponse } from "../types/api";

interface SettingsPageProps {
  providers: ProvidersResponse | null;
  onRefresh: () => Promise<void>;
}

export function SettingsPage({ providers, onRefresh }: SettingsPageProps) {
  const [testing, setTesting] = useState<Record<string, boolean>>({});
  const [testResults, setTestResults] = useState<Record<string, ConnectionTestResult>>({});
  const [saving, setSaving] = useState(false);

  if (!providers) {
    return (
      <div className="mx-auto max-w-3xl">
        <div className="vs-card p-8 text-center text-sm text-slate-500">Loading provider settings...</div>
      </div>
    );
  }

  const update = async (patch: {
    ai_provider?: "gemini" | "groq";
    gemini_model?: string;
    groq_model?: string;
    enable_online_search?: boolean;
  }) => {
    setSaving(true);
    try {
      await api.updateProviderSettings(patch);
      await onRefresh();
    } finally {
      setSaving(false);
    }
  };

  const runTest = async (name: "gemini" | "groq", model: string) => {
    setTesting((prev) => ({ ...prev, [name]: true }));
    try {
      const res = await api.testProvider(name, model);
      setTestResults((prev) => ({ ...prev, [name]: res }));
    } catch (err) {
      setTestResults((prev) => ({
        ...prev,
        [name]: {
          ok: false,
          provider: name,
          model,
          latency_ms: null,
          error_code: "network_error",
          message: err instanceof Error ? err.message : "Connection test failed.",
          quota_note: "",
        },
      }));
    } finally {
      setTesting((prev) => ({ ...prev, [name]: false }));
    }
  };

  const cards = [providers.providers.gemini, providers.providers.groq];

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">API Settings</h1>
        <p className="mt-1 text-sm text-slate-500">
          Choose your active AI provider, test live connectivity, and review free-tier limits. API keys are kept strictly in your backend{" "}
          <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-700">.env</code> file and are never displayed here.
        </p>
      </div>

      {/* Active Provider Cards */}
      <div className="space-y-4">
        {cards.map((p) => {
          const isActive = providers.active_provider === p.provider;
          const res = testResults[p.provider];
          const isTesting = Boolean(testing[p.provider]);
          return (
            <div
              key={p.provider}
              className={`vs-card p-5 transition-colors ${isActive ? "border-blue-600/60 ring-1 ring-blue-600/15" : ""}`}
            >
              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-semibold text-slate-900">{p.display_name}</h2>
                    {isActive && (
                      <span className="rounded-md bg-blue-50 px-2 py-0.5 text-[11px] font-medium text-blue-700">
                        Active
                      </span>
                    )}
                    <span
                      className={`rounded-md px-2 py-0.5 text-[11px] font-medium ${
                        p.configured ? "bg-emerald-50 text-emerald-700" : "bg-slate-100 text-slate-500"
                      }`}
                    >
                      {p.configured ? "Key configured" : `${p.env_var} not set`}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-500">{p.quota_note}</p>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  {!isActive && (
                    <button
                      disabled={saving}
                      onClick={() => update({ ai_provider: p.provider })}
                      className="vs-btn-secondary px-3 py-1.5 text-xs"
                    >
                      Set as Active
                    </button>
                  )}
                  <button
                    disabled={isTesting}
                    onClick={() => runTest(p.provider, p.model)}
                    className="vs-btn-primary px-3 py-1.5 text-xs"
                  >
                    {isTesting ? (
                      <>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        Testing...
                      </>
                    ) : (
                      <>
                        <Plug className="h-3.5 w-3.5" />
                        Test Connection
                      </>
                    )}
                  </button>
                </div>
              </div>

              <div className="mt-4">
                <label htmlFor={`model-${p.provider}`} className="vs-label">
                  Model
                </label>
                <select
                  id={`model-${p.provider}`}
                  disabled={saving}
                  value={p.model}
                  onChange={(e) =>
                    update(p.provider === "gemini" ? { gemini_model: e.target.value } : { groq_model: e.target.value })
                  }
                  className="vs-input max-w-sm py-2 text-sm"
                >
                  {p.available_models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                  {!p.available_models.includes(p.model) && <option value={p.model}>{p.model} (custom)</option>}
                </select>
              </div>

              {res && (
                <div
                  role="status"
                  className={`mt-3 flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-xs ${
                    res.ok
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                      : "border-red-200 bg-red-50 text-red-700"
                  }`}
                >
                  {res.ok ? (
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                  ) : (
                    <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
                  )}
                  <div>
                    <div className="font-medium">{res.message}</div>
                    {res.error_code && (
                      <div className="mt-0.5 font-mono text-[11px] opacity-80">Code: {res.error_code}</div>
                    )}
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Evidence Retrieval */}
      <div className="vs-card p-5">
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <Globe className="mt-0.5 h-5 w-5 text-blue-700" />
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Live Online Evidence Retrieval</h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Active zero-key sources: {providers.online_sources.join(", ")}.
              </p>
            </div>
          </div>
          <input
            type="checkbox"
            checked={providers.enable_online_search}
            disabled={saving}
            aria-label="Enable live online evidence retrieval"
            onChange={(e) => update({ enable_online_search: e.target.checked })}
            className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
          />
        </div>
      </div>

      {/* Setup Hint */}
      <div className="rounded-2xl border border-slate-200 bg-slate-100/70 p-5 text-xs leading-relaxed text-slate-600">
        <div className="font-semibold text-slate-800">Where to add your free API keys</div>
        <p className="mt-1">
          Open the <code className="rounded bg-white px-1.5 py-0.5 font-mono text-slate-800">.env</code> file in your project root and set:
        </p>
        <pre className="mt-2 overflow-x-auto rounded-xl border border-slate-200 bg-white p-3 font-mono text-[11px] text-slate-700">
{`AI_PROVIDER=gemini
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-3.5-flash-lite

GROQ_API_KEY=your_groq_console_key
GROQ_MODEL=openai/gpt-oss-120b`}
        </pre>
        <p className="mt-2 text-slate-500">Restart VeriScan after saving changes to <code>.env</code>, then click Test Connection above.</p>
      </div>
    </div>
  );
}
