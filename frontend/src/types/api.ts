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