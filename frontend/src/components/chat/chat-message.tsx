"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import {
  Network,
  Copy,
  Clock,
  Files,
  Cpu,
} from "lucide-react";

import { toast } from "sonner";
import { SourceCard } from "./source-card";

import type { Message } from "@/types/chat";

export function ChatMessage({
  message,
}: {
  message: Message;
}) {
  const isUser = message.role === "user";

  async function copyMessage() {
    try {
      await navigator.clipboard.writeText(
        message.content,
      );

      toast.success("Response copied");
    } catch {
      toast.error("Unable to copy response");
    }
  }

  if (isUser) {
    return (
      <div className="animate-enter flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md bg-user-message px-5 py-3.5 text-sm leading-relaxed">
          {message.content}
        </div>
      </div>
    );
  }

  return (
    <article className="animate-enter flex gap-3 sm:gap-4">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-accent text-white">
        <Network size={18} />
      </div>

      <div className="min-w-0 flex-1">
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <span className="text-sm font-semibold">
            NexusAI
          </span>

          <span className="rounded-md bg-accent-soft px-2 py-1 text-[10px] text-accent-text">
            {message.mode === "rag"
              ? "Intelligent RAG"
              : "General AI"}
          </span>
        </div>

        <div className="markdown">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>
            {message.content}
          </ReactMarkdown>
        </div>

        {!!message.sources?.length && (
          <div className="mt-6">
            <div className="mb-3 flex items-center gap-2 text-xs font-medium text-muted">
              <Files size={15} />
              Retrieved sources
              <span className="ml-auto">
                {message.sources.length} references
              </span>
            </div>

            <div className="grid gap-2 sm:grid-cols-2">
              {message.sources.map((source) => (
                <SourceCard
                  key={`${source.reference_id}-${source.chunk_id}`}
                  source={source}
                />
              ))}
            </div>
          </div>
        )}

        <div className="mt-4 flex flex-wrap items-center gap-4 text-[11px] text-muted">
          <button
            onClick={copyMessage}
            className="flex items-center gap-1.5 rounded-md p-1 hover:text-foreground"
          >
            <Copy size={14} />
            Copy
          </button>

          {message.model && (
            <span className="flex items-center gap-1.5">
              <Cpu size={13} />
              {message.model}
            </span>
          )}

          {message.latencyMs != null && (
            <span className="flex items-center gap-1.5">
              <Clock size={13} />
              {(message.latencyMs / 1000).toFixed(2)}s
            </span>
          )}

          {message.provider && (
            <span>{message.provider}</span>
          )}
        </div>
      </div>
    </article>
  );
}