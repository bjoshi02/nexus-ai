import type {
  HealthResponse,
  ChatRequest,
  ChatResponse,
  RAGQueryRequest,
  RAGQueryResponse,
  IngestionResponse,
  DocumentMetadata,
  KnowledgeBaseStats,
  DeleteDocumentResponse,
  ClearIndexResponse,
  AgentQueryRequest,
  AgentQueryResponse,
  AgentApprovalDecisionRequest,
} from "@/types/api";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ||
  "http://localhost:8000"
).replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(
  endpoint: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers);

  if (
    options.body &&
    !(options.body instanceof FormData)
  ) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(
    `${API_URL}${endpoint}`,
    {
      ...options,
      headers,
      cache: "no-store",
    },
  );

  if (!response.ok) {
    const error = await response
      .json()
      .catch(() => null);

    let message = `Request failed (${response.status})`;

    if (typeof error?.detail === "string") {
      message = error.detail;
    } else if (Array.isArray(error?.detail)) {
      message = error.detail
        .map(
          (item: { msg?: string }) =>
            item.msg || "Validation error",
        )
        .join(", ");
    }

    throw new ApiError(message, response.status);
  }

  return response.json() as Promise<T>;
}

export const api = {
  health: (signal?: AbortSignal) =>
    request<HealthResponse>("/health", { signal }),

  chat: (
    payload: ChatRequest,
    signal?: AbortSignal,
  ) =>
    request<ChatResponse>("/api/v1/chat", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),

  query: (
    payload: RAGQueryRequest,
    signal?: AbortSignal,
  ) =>
    request<RAGQueryResponse>("/api/v1/rag/query", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),

  agentQuery: (
    payload: AgentQueryRequest,
    signal?: AbortSignal,
  ) =>
    request<AgentQueryResponse>("/api/v1/agent/query", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),

  agentApproval: (
    payload: AgentApprovalDecisionRequest,
    signal?: AbortSignal,
  ) =>
    request<AgentQueryResponse>("/api/v1/agent/approval", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),

  ingest: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);

    return request<IngestionResponse>(
      "/api/v1/rag/ingest",
      {
        method: "POST",
        body: formData,
      },
    );
  },

  documents: (limit = 100, offset = 0) =>
    request<DocumentMetadata[]>(
      `/api/v1/rag/documents?limit=${limit}&offset=${offset}`,
    ),

  deleteDocument: (fileId: string) =>
    request<DeleteDocumentResponse>(
      `/api/v1/rag/documents/${encodeURIComponent(fileId)}`,
      {
        method: "DELETE",
      },
    ),

  stats: () =>
    request<KnowledgeBaseStats>(
      "/api/v1/rag/stats",
    ),

  clearIndex: () =>
    request<ClearIndexResponse>(
      "/api/v1/rag/index",
      {
        method: "DELETE",
      },
    ),
};