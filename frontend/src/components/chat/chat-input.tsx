"use client";

import { useState, useRef } from "react";

import {
  ArrowUp,
  Square,
  Database,
  Brain,
  Bot,
  SlidersHorizontal,
  ChevronDown,
  FileText,
  X,
} from "lucide-react";

import type {
  ChatMode,
  RetrievalSettings,
} from "@/types/chat";

interface ChatInputProps {
  mode: ChatMode;
  setMode: (mode: ChatMode) => void;
  settings: RetrievalSettings;
  setSettings: (settings: RetrievalSettings) => void;
  loading: boolean;
  disabled?: boolean;
  onSend: (message: string) => void;
  onStop: () => void;
}

export function ChatInput({
  mode,
  setMode,
  settings,
  setSettings,
  loading,
  disabled,
  onSend,
  onStop,
}: ChatInputProps) {
  const [input, setInput] = useState("");
  const [showSettings, setShowSettings] = useState(false);

  const textarea = useRef<HTMLTextAreaElement>(null);

  const maxLength = mode === "rag" || mode === "agent" ? 5000 : 10000;

  function submit() {
    const message = input.trim();

    if (
      !message ||
      loading ||
      disabled ||
      message.length > maxLength
    ) {
      return;
    }

    onSend(message);
    setInput("");

    if (textarea.current) {
      textarea.current.style.height = "56px";
    }
  }

  return (
    <div className="mx-auto w-full max-w-3xl">
        {mode === "rag" && settings.file_id && (
        <div className="animate-enter mb-3 flex items-center gap-3 rounded-xl border border-accent/30 bg-accent-soft px-4 py-3">
            <FileText
            size={18}
            className="shrink-0 text-accent-text"
            />

            <div className="min-w-0 flex-1">
            <p className="text-[10px] font-medium text-accent-text">
                DOCUMENT-SCOPED RETRIEVAL
            </p>

            <p className="mt-1 truncate text-xs font-medium">
                {settings.source || settings.file_id}
            </p>
            </div>

            <button
            disabled={loading}
            aria-label="Remove document filter"
            onClick={() =>
                setSettings({
                ...settings,
                file_id: undefined,
                source: undefined,
                })
            }
            className="rounded-lg p-2 text-accent-text hover:bg-surface-hover"
            >
            <X size={16} />
            </button>
        </div>
        )}
      {showSettings && mode === "rag" && (
        <div className="animate-enter mb-3 rounded-xl border border-border bg-surface p-4">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-medium">
              Retrieval configuration
            </h3>

            <button
              disabled={loading}
              onClick={() => setSettings({})}
              className="text-xs text-accent-text"
            >
              Reset defaults
            </button>
          </div>

          <fieldset
            disabled={loading}
            className="grid gap-4 sm:grid-cols-2"
          >
            <label className="space-y-2 text-xs">
              <span className="text-muted">
                Top-K documents
              </span>

              <select
                value={settings.top_k ?? ""}
                onChange={(event) =>
                  setSettings({
                    ...settings,
                    top_k: event.target.value
                      ? Number(event.target.value)
                      : undefined,
                  })
                }
                className="w-full rounded-lg border border-border bg-background p-2.5"
              >
                <option value="">Backend default</option>

                {Array.from(
                  { length: 10 },
                  (_, index) => index + 1,
                ).map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-2 text-xs">
              <span className="text-muted">
                Similarity threshold
              </span>

              <input
                type="number"
                min={-1}
                max={1}
                step={0.05}
                placeholder="Backend default"
                value={settings.similarity_threshold ?? ""}
                onChange={(event) => {
                  const value = event.target.value;

                  setSettings({
                    ...settings,
                    similarity_threshold:
                      value === ""
                        ? undefined
                        : Math.max(
                            -1,
                            Math.min(1, Number(value)),
                          ),
                  });
                }}
                className="w-full rounded-lg border border-border bg-background p-2.5"
              />
            </label>

            <label className="space-y-2 text-xs">
              <span className="text-muted">
                Source filename
              </span>

              <input
                placeholder="All documents"
                maxLength={255}
                disabled={Boolean(settings.file_id)}
                value={settings.source ?? ""}
                onChange={(event) =>
                    setSettings({
                    ...settings,
                    source: event.target.value || undefined,
                    })
                }
                className="w-full rounded-lg border border-border bg-background p-2.5 disabled:opacity-50"
                />
            </label>

            <label className="space-y-2 text-xs">
              <span className="text-muted">
                Page number
              </span>

              <input
                type="number"
                min={1}
                step={1}
                placeholder="All pages"
                value={settings.page_number ?? ""}
                onChange={(event) =>
                  setSettings({
                    ...settings,
                    page_number: event.target.value
                      ? Math.max(
                          1,
                          Math.floor(Number(event.target.value)),
                        )
                      : undefined,
                  })
                }
                className="w-full rounded-lg border border-border bg-background p-2.5"
              />
            </label>
          </fieldset>
        </div>
      )}

      <div className="rounded-2xl border border-border bg-surface p-3 shadow-sm transition focus-within:border-accent/60">
        <textarea
          ref={textarea}
          value={input}
          disabled={disabled}
          maxLength={maxLength}
          placeholder={
            mode === "rag"
              ? "Ask anything about your documents..."
              : mode === "agent"
                ? "Ask NexusAI Agent to complete a task..."
                : "Ask NexusAI anything..."
          }
          onChange={(event) => {
            setInput(event.target.value);

            event.target.style.height = "56px";

            event.target.style.height = `${Math.min(
              event.target.scrollHeight,
              180,
            )}px`;
          }}
          onKeyDown={(event) => {
            if (
              event.key === "Enter" &&
              !event.shiftKey &&
              !event.nativeEvent.isComposing
            ) {
              event.preventDefault();
              submit();
            }
          }}
          className="h-14 w-full resize-none bg-transparent px-2 py-2 text-sm leading-relaxed outline-none placeholder:text-muted"
        />

        <div className="flex items-center gap-2">
          <div className="relative flex items-center gap-2 rounded-lg border border-border px-2.5 py-2 text-xs">
            {mode === "rag" ? (
              <Database size={14} className="text-accent-text" />
            ) : mode === "agent" ? (
              <Bot size={14} className="text-accent-text" />
            ) : (
              <Brain size={14} className="text-accent-text" />
            )}

            <select
              aria-label="Chat mode"
              disabled={loading}
              value={mode}
              onChange={(event) =>
                setMode(event.target.value as ChatMode)
              }
              className="appearance-none bg-transparent pr-5 outline-none"
            >
              <option value="rag">Intelligent RAG</option>
              <option value="general">General AI</option>
              <option value="agent">Agent</option>
            </select>

            <ChevronDown
              size={12}
              className="pointer-events-none absolute right-2 text-muted"
            />
          </div>

          {mode === "rag" && (
            <button
              onClick={() => setShowSettings(!showSettings)}
              aria-label="Retrieval configuration"
              aria-expanded={showSettings}
              title="Retrieval configuration"
              className={`rounded-lg p-2.5 transition ${
                showSettings
                  ? "bg-accent-soft text-accent-text"
                  : "text-muted hover:bg-surface-hover"
              }`}
            >
              <SlidersHorizontal size={17} />
            </button>
          )}

          <div className="flex-1" />

          {loading ? (
            <button
              onClick={onStop}
              aria-label="Cancel request"
              className="flex h-9 w-9 items-center justify-center rounded-xl bg-foreground text-background"
            >
              <Square size={15} fill="currentColor" />
            </button>
          ) : (
            <button
              disabled={
                disabled ||
                !input.trim() ||
                input.length > maxLength
              }
              onClick={submit}
              aria-label="Send message"
              className="flex h-9 w-9 items-center justify-center rounded-xl bg-accent text-white transition hover:bg-accent-hover"
            >
              <ArrowUp size={20} />
            </button>
          )}
        </div>
      </div>

      <p className="mt-3 text-center text-[10px] text-muted">
        AI-generated responses may contain errors.
        Verify important information with original sources.
      </p>
    </div>
  );
}