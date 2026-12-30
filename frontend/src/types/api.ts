export interface HealthResponse {
  status: string;
  application: string;
  version: string;
}

export interface ChatRequest {
  message: string;
}

export interface ChatResponse {
  response: string;
  model: string;
  provider: string;
}

export interface RAGQueryRequest {
  question: string;
  top_k?: number;
  similarity_threshold?: number;
  source?: string | null;
  file_id?: string | null;
  page_number?: number | null;
}

export interface SourceReference {
  reference_id: number;
  file_id: string | null;
  chunk_id: string;
  source: string;
  page_number: number | null;
  content: string;
  similarity_score: number | null;
  lexical_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  ranks: Record<string, number>;
}

export interface RAGQueryResponse {
  question: string;
  answer: string;
  sources: SourceReference[];
  model: string;
  provider: string;
  failure_code?:
    | "empty_knowledge_base"
    | "insufficient_evidence"
    | "temporal_resolution_failure"
    | "invalid_citations"
    | null;
}

export type AgentStatus =
  | "running"
  | "awaiting_approval"
  | "rejected"
  | "completed"
  | "max_iterations"
  | "max_tool_calls"
  | "invalid_response"
  | "failed";

export interface AgentQueryRequest {
  question: string;
  session_id?: string;
}

export interface AgentToolTrace {
  iteration: number;
  tool_name: string;
  success: boolean;
  duration_ms: number;
}

export interface AgentSourceReference {
  citation_id: string;
  file_id?: string | null;
  chunk_id: string;
  source: string;
  page_number?: number | null;
  content: string;
}

export interface AgentApprovalToolCall {
  [key: string]: unknown;
}

export interface AgentApprovalRequest {
  approval_id: string;
  iteration: number;
  reason: string;
  tool_calls: AgentApprovalToolCall[];
  protected_tools: string[];
}

export interface AgentMemoryMetrics {
  history_tokens: number;
  retained_turns: number;
  excluded_turns: number;
  persisted: boolean;
}

export interface AgentQueryResponse {
  question: string;
  answer: string | null;
  status: AgentStatus;
  sources: AgentSourceReference[];
  traces: AgentToolTrace[];
  iterations: number;
  total_tool_calls: number;
  correction_retries: number;
  reliability: Record<string, unknown>;
  duration_ms: number;
  llm_duration_ms: number;
  tool_duration_ms: number;
  model: string;
  provider: string;
  citation_valid: boolean | null;
  error: string | null;
  session_id: string | null;
  session_version: number | null;
  memory: AgentMemoryMetrics | null;
  thread_id: string | null;
  approval_request: AgentApprovalRequest | null;
  approval_token: string | null;
}

export type ApprovalAction = "approve" | "reject";

export interface AgentApprovalDecisionRequest {
  thread_id: string;
  session_id: string;
  approval_id: string;
  approval_token: string;
  action: ApprovalAction;
  reason?: string | null;
}

export interface IngestionResponse {
  source: string;
  documents_processed: number;
  chunks_created: number;
  total_vectors: number;
  document_id: string | null;
  duplicate: boolean;
}

export interface DocumentMetadata {
  id: string;
  filename: string;
  content_hash: string;
  file_type: string;
  file_size: number;
  chunk_count: number;
  created_at: string | null;
}

export interface KnowledgeBaseStats {
  total_vectors: number;
  storage_type: string;
  index_type: string;
}

export interface DeleteDocumentResponse {
  message: string;
  document_id: string;
  total_vectors: number;
}

export interface ClearIndexResponse {
  message: string;
  total_vectors: number;
}
