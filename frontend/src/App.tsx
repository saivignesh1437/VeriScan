import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import { TopNav } from "./components/TopNav";
import { DocumentsPage } from "./pages/DocumentsPage";
import { HistoryPage } from "./pages/HistoryPage";
import { SettingsPage } from "./pages/SettingsPage";
import { VerifyPage } from "./pages/VerifyPage";
import type { DocumentItem, NavTab, ProvidersResponse } from "./types/api";

export function App() {
  const [tab, setTab] = useState<NavTab>("verify");
  const [providers, setProviders] = useState<ProvidersResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [refreshToken, setRefreshToken] = useState(0);

  const loadProviders = useCallback(async () => {
    try {
      setProviders(await api.getProviders());
    } catch {
      // Backend unreachable; Verify view surfaces error on submit
    }
  }, []);

  const loadDocuments = useCallback(async () => {
    try {
      setDocuments(await api.listDocuments());
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    loadProviders();
    loadDocuments();
  }, [loadProviders, loadDocuments]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <TopNav tab={tab} onSelect={setTab} providers={providers} />

      <main className="mx-auto max-w-5xl px-4 py-8 sm:px-6">
        {tab === "verify" && (
          <VerifyPage
            providers={providers}
            onOpenSettings={() => setTab("settings")}
            onVerified={() => setRefreshToken((n) => n + 1)}
          />
        )}

        {tab === "documents" && (
          <DocumentsPage documents={documents} onRefresh={loadDocuments} />
        )}

        {tab === "history" && <HistoryPage refreshToken={refreshToken} />}

        {tab === "settings" && (
          <SettingsPage providers={providers} onRefresh={loadProviders} />
        )}
      </main>
    </div>
  );
}

export default App;
