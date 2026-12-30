"use client";

import { useEffect, useRef, useState } from "react";

import {
  Menu,
  Network,
  ShieldCheck,
  LoaderCircle,
  Check,
  X,

} from "lucide-react";

import { useChat } from "@/hooks/use-chat";

import { Sidebar } from "@/components/layout/sidebar";
import { ChatMessage } from "@/components/chat/chat-message";
import { ChatInput } from "@/components/chat/chat-input";
import { WelcomeScreen } from "@/components/chat/welcome-screen";

export default function Home() {
  const chat = useChat();

  const [sidebarOpen, setSidebarOpen] = useState(false);

  const bottomRef = useRef<HTMLDivElement>(null);

  const messages =
    chat.activeConversation?.messages ?? [];

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
      block: "end",
    });
  }, [
    chat.activeId,
    chat.activeConversation?.messages.length,
    chat.loading,
  ]);

  const sidebar = (
    <Sidebar
      conversations={chat.conversations}
      activeId={chat.activeId}
      loading={chat.loading}
      onNew={chat.newConversation}
      onSelect={chat.selectConversation}
      onDelete={chat.deleteConversation}
      onClose={() => setSidebarOpen(false)}
    />
  );

  return (
    <div className="flex h-dvh overflow-hidden bg-background">
      <div className="hidden md:block">
        {sidebar}
      </div>

      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <button
            aria-label="Close sidebar overlay"
            onClick={() => setSidebarOpen(false)}
            className="absolute inset-0 bg-black/50"
          />

          <div className="relative z-10 h-full">
            {sidebar}
          </div>
        </div>
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-16 shrink-0 items-center justify-between gap-3 border-b border-border px-4 sm:px-7">
          <div className="flex min-w-0 items-center gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
              className="rounded-lg p-2 text-muted hover:bg-surface-hover md:hidden"
            >
              <Menu size={21} />
            </button>

            <div className="min-w-0">
              <h2 className="truncate text-sm font-semibold">
                AI Workspace
              </h2>

              <p className="mt-0.5 hidden text-[11px] text-muted sm:block">
                Retrieval-augmented intelligence
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-border bg-surface px-3 py-1.5 text-[10px] font-medium text-muted sm:text-xs">
            <ShieldCheck
              size={14}
              className="text-accent-text"
            />

            {chat.mode === "rag"
              ? "Knowledge grounded"
              : "Direct LLM"}
          </div>
        </header>

        <section className="min-h-0 flex-1 overflow-y-auto">
          {!chat.ready ? (
            <div className="flex h-full items-center justify-center">
              <LoaderCircle
                size={25}
                className="animate-spin text-accent"
              />
            </div>
          ) : messages.length === 0 ? (
            <div className="flex min-h-full items-center justify-center px-4">
              <WelcomeScreen
                mode={chat.mode}
                onPrompt={chat.sendMessage}
              />
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-9 px-4 py-8 sm:px-6">
              {messages.map((message) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                />
              ))}

              {chat.pendingApproval && (
                <section className="animate-enter rounded-xl border border-amber-500/40 bg-amber-500/5 p-4 sm:p-5">
                  <div className="flex items-center gap-2">
                    <ShieldCheck size={18} className="text-amber-500" />
                    <h3 className="text-sm font-semibold">
                      Human approval required
                    </h3>
                    <span className="ml-auto rounded-md bg-amber-500/10 px-2 py-1 text-[10px] text-amber-600">
                      Awaiting approval
                    </span>
                  </div>

                  <p className="mt-3 text-sm text-foreground">
                    {chat.pendingApproval.request.reason}
                  </p>

                  <div className="mt-4">
                    <p className="mb-2 text-xs font-semibold text-muted">
                      Protected tools
                    </p>
                    <div className="flex flex-wrap gap-2">
                      {chat.pendingApproval.request.protected_tools.map((tool) => (
                        <span
                          key={tool}
                          className="rounded-md bg-secondary px-2 py-1 text-xs"
                        >
                          {tool}
                        </span>
                      ))}
                    </div>
                  </div>

                  <div className="mt-4">
                    <p className="mb-2 text-xs font-semibold text-muted">
                      Proposed tool calls
                    </p>
                    <div className="space-y-2">
                      {chat.pendingApproval.request.tool_calls.map((call, index) => (
                        <pre
                          key={index}
                          className="overflow-x-auto rounded-lg bg-secondary p-3 text-xs"
                        >
                          {JSON.stringify(call, null, 2)}
                        </pre>
                      ))}
                    </div>
                  </div>

                  <div className="mt-5 flex flex-wrap gap-3">
                    <button
                      type="button"
                      disabled={chat.loading}
                      onClick={() => chat.resolveAgentApproval("approve")}
                      className="flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-xs font-medium text-white hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <Check size={14} />
                      Approve
                    </button>
                    <button
                      type="button"
                      disabled={chat.loading}
                      onClick={() => chat.resolveAgentApproval("reject")}
                      className="flex items-center gap-2 rounded-lg border border-border px-4 py-2 text-xs font-medium hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <X size={14} />
                      Reject
                    </button>
                  </div>
                  <p className="mt-3 text-[11px] text-muted">
                    The agent will continue only after your decision.
                  </p>
                </section>
              )}

              {chat.loading && (
                <div
                  role="status"
                  className="animate-enter flex items-start gap-4"
                >
                  <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-accent text-white">
                    <Network size={18} />
                  </div>

                  <div>
                    <p className="text-sm font-medium">
                      NexusAI
                    </p>

                    <div className="mt-3 flex items-center gap-2 text-xs text-muted">
                      <LoaderCircle
                        size={14}
                        className="animate-spin text-accent"
                      />

                      {chat.mode === "rag"
                        ? "Retrieving knowledge and generating an answer..."
                        : chat.mode === "agent"
                          ? "Agent is reasoning and executing tools..."
                          : "Generating a response..."}
                    </div>
                  </div>
                </div>
              )}

              <div ref={bottomRef} />
            </div>
          )}
        </section>

        <footer className="shrink-0 bg-background px-4 pb-4 pt-3 sm:px-6">
          <ChatInput
            mode={chat.mode}
            setMode={chat.setMode}
            settings={chat.settings}
            setSettings={chat.setSettings}
            loading={chat.loading}
            disabled={!chat.ready}
            onSend={chat.sendMessage}
            onStop={chat.stopGeneration}
          />
        </footer>
      </main>
    </div>
  );
}