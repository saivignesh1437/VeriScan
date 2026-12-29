export type SimpleVerdict =
  | "SUPPORTED"
  | "PARTIALLY SUPPORTED"
  | "CONTRADICTED"
  | "INSUFFICIENT EVIDENCE";

export type EvidenceStrength = "HIGH" | "MODERATE" | "LOW" | "NONE";

export interface EvidenceSource {
  title: string;
  url: string | null;
  domain: string;
  source_tier: string;
  publication_date: string | null;
  retrieved_at: string;
  summary: string;
  retriever: string;
  page_number: number | null;
}

export interface ClaimVerification {
  claim: string;
  verdict: SimpleVerdict;
  evidence_strength: EvidenceStrength;
  explanation: string;
  supporting_evidence: EvidenceSource[];
  contradicting_evidence: EvidenceSource[];
  final_note: string;
}

export interface VerifyPayload {
  text: string;
  source_urls?: string[];
  use_online_search?: boolean;
  use_local_docs?: boolean;
  provider?: "gemini" | "groq" | null;
}

export interface VerifyResponse {
  id: string;
  input_text: string;
  verdict: SimpleVerdict;
  evidence_strength: EvidenceStrength;
  explanation: string;
  supporting_evidence: EvidenceSource[];
  contradicting_evidence: EvidenceSource[];
  final_note: string;
  verification_basis: string;
  provider_used: string;
  model_used: string | null;
  claims: ClaimVerification[];
  non_verifiable_count: number;
  warnings: string[];
  created_at: string;
}

export interface ProviderInfo {
  provider: "gemini" | "groq";
  display_name: string;
  configured: boolean;
  model: string;
  available_models: string[];
  quota_note: string;
  detail: string;
  env_var: string;
}

export interface ProvidersResponse {
  active_provider: "gemini" | "groq";
  enable_online_search: boolean;
  online_sources: string[];
  tavily_configured: boolean;
  providers: {
    gemini: ProviderInfo;
    groq: ProviderInfo;
  };
}

export interface ConnectionTestResult {
  ok: boolean;
  provider: string;
  model: string;
  latency_ms: number | null;
  error_code: string | null;
  message: string;
  quota_note: string;
}

export interface DocumentItem {
  id: string;
  filename: string;
  original_filename: string;
  file_type: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  status: "uploaded" | "processing" | "indexed" | "failed";
  error_message: string | null;
  sha256: string;
  is_synthetic_demo: boolean;
  created_at: string;
  updated_at: string;
}

export interface DocumentChunk {
  id: string;
  document_id: string;
  document_title: string;
  chunk_index: number;
  page_number: number | null;
  content: string;
  char_count: number;
  score: number | null;
  retrieval_method: string | null;
  prompt_injection_flagged: boolean;
}

export interface DocumentSearchResponse {
  query: string;
  method: string;
  total_hits: number;
  hits: DocumentChunk[];
}

export interface InvestigationSummary {
  id: string;
  title: string;
  question: string;
  status: string;
  engine_mode: string;
  total_claims: number;
  factual_claims: number;
  verdict_counts: Record<string, number>;
  trust_score: number | null;
  citation_count: number;
  document_count: number;
  warnings: string[];
  is_synthetic_demo: boolean;
  created_at: string;
  completed_at: string | null;
}

export interface InvestigationDetail extends InvestigationSummary {
  ai_answer: string;
  limitations: string[];
  metadata: Record<string, unknown>;
  claims: {
    id: string;
    claim_index: number;
    original_text: string;
    verdict: string;
    reasoning: string;
    limitations: string[];
    evidence: {
      id: string;
      source_type: string;
      source_title: string;
      source_url: string | null;
      page_number: number | null;
      excerpt: string;
      stance: string;
      retrieval_method: string;
    }[];
  }[];
}

export type NavTab = "verify" | "documents" | "history" | "settings";
