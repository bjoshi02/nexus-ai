import type {
  SourceReference,
  AgentStatus,
  AgentToolTrace,
  AgentSourceReference,
  AgentApprovalRequest,
} from "@/types/api";

export type ChatMode = "rag" | "general" | "agent";

export type MessageRole = "user" | "assistant";

export interface Message {
  id: string;
  role: MessageRole;
  content: string;
  createdAt: string;
  sources?: SourceReference[];
  agentSources?: AgentSourceReference[];
  model?: string;
  provider?: string;
  latencyMs?: number;
  mode?: ChatMode;
  agentStatus?: AgentStatus;
  agentTraces?: AgentToolTrace[];
  agentIterations?: number;
  agentToolCalls?: number;
  agentApprovalRequest?: AgentApprovalRequest;
}

export interface Conversation {
  id: string;
  title: string;
  messages: Message[];
  createdAt: string;
  updatedAt: string;
  agentSessionId?: string;
}

export interface RetrievalSettings {
  top_k?: number;
  similarity_threshold?: number;
  source?: string;
  file_id?: string;
  page_number?: number;
}
