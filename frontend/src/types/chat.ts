import type { SourceReference } from "@/types/api";

export type ChatMode = "rag" | "general";

export type MessageRole = "user" | "assistant";

export interface Message {
  id: string;
  role: MessageRole;
  content: string;
  createdAt: string;
  sources?: SourceReference[];
  model?: string;
  provider?: string;
  latencyMs?: number;
  mode?: ChatMode;
}

export interface Conversation {
  id: string;
  title: string;
  messages: Message[];
  createdAt: string;
  updatedAt: string;
}

export interface RetrievalSettings {
  top_k?: number;
  similarity_threshold?: number;
  source?: string;
  file_id?: string;
  page_number?: number;
}