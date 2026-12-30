"use client";

import {
  useState,
  useEffect,
  useRef,
} from "react";
import { toast } from "sonner";

import { api } from "@/lib/api";

import type {
  ApprovalAction,
  AgentApprovalRequest,
  AgentQueryResponse,
} from "@/types/api";

import type {
  ChatMode,
  Conversation,
  Message,
  RetrievalSettings,
} from "@/types/chat";

const STORAGE_KEY = "nexusai-conversations-v1";

interface PendingAgentApproval {
  messageId: string;
  conversationId: string;
  threadId: string;
  sessionId: string;
  approvalId: string;
  approvalToken: string;
  request: AgentApprovalRequest;
}

function createConversation(): Conversation {
  const now = new Date().toISOString();

  return {
    id: crypto.randomUUID(),
    title: "New conversation",
    messages: [],
    createdAt: now,
    updatedAt: now,
  };
}

function getAgentAnswer(response: AgentQueryResponse): string {
  if (response.answer?.trim()) {
    return response.answer;
  }

  if (response.error?.trim()) {
    return response.error;
  }

  switch (response.status) {
    case "awaiting_approval":
      return "This agent action requires your approval before execution.";
    case "rejected":
      return "The requested agent action was rejected.";
    case "max_iterations":
      return "The agent reached its maximum iteration limit.";
    case "max_tool_calls":
      return "The agent reached its maximum tool-call limit.";
    case "invalid_response":
      return "The agent could not produce a valid response.";
    case "failed":
      return "The agent execution failed.";
    default:
      return "The agent did not return an answer.";
  }
}

export function useChat() {
  const [conversations, setConversations] =
    useState<Conversation[]>([]);

  const [activeId, setActiveId] =
    useState<string | null>(null);

  const [mode, setMode] =
    useState<ChatMode>("rag");

  const [settings, setSettings] =
    useState<RetrievalSettings>({});

  const [loading, setLoading] = useState(false);

  const [ready, setReady] = useState(false);

  // Approval credentials are deliberately excluded from persisted messages.
  const [pendingApproval, setPendingApproval] =
    useState<PendingAgentApproval | null>(null);

  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    const timeoutId = window.setTimeout(() => {
      let saved: Conversation[] = [];

      try {
        const stored = localStorage.getItem(STORAGE_KEY);

        if (stored) {
          const parsed = JSON.parse(stored);

          if (Array.isArray(parsed)) {
            saved = parsed;
          }
        }
      } catch {
        saved = [];
      }

      const params = new URLSearchParams(
        window.location.search,
      );

      const fileId = params.get("file_id");
      const source = params.get("source");
      const createNew = params.get("new") === "1";

      let initialConversations =
        saved.length > 0
          ? saved
          : [createConversation()];

      if (fileId || createNew) {
        const conversation = createConversation();

        initialConversations = [
          conversation,
          ...saved,
        ];
      }

      if (fileId) {
        setMode("rag");

        setSettings({
          file_id: fileId,
          source: source || undefined,
        });
      }

      setConversations(initialConversations);
      setActiveId(initialConversations[0].id);
      setReady(true);

      if (fileId || createNew) {
        window.history.replaceState(
          window.history.state,
          "",
          window.location.pathname,
        );
      }
    }, 0);

    return () => window.clearTimeout(timeoutId);
  }, []);

  useEffect(() => {
    if (!ready) return;

    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(conversations),
      );
    } catch {
      toast.error("Unable to save conversation history");
    }
  }, [conversations, ready]);

  const activeConversation = conversations.find(
    (conversation) => conversation.id === activeId,
  );

  function clearPendingApproval() {
    setPendingApproval(null);
  }

  function newConversation() {
    if (controller.current) return;

    clearPendingApproval();

    const conversation = createConversation();

    setConversations((previous) => [
      conversation,
      ...previous,
    ]);

    setActiveId(conversation.id);
    setSettings({});
  }

  function selectConversation(id: string) {
    if (controller.current) return;

    clearPendingApproval();

    setActiveId(id);
    setSettings({});
  }

  function deleteConversation(id: string) {
    if (controller.current) return;

    if (pendingApproval?.conversationId === id) {
      clearPendingApproval();
    }

    if (activeId === id) {
      setSettings({});
    }

    const remaining = conversations.filter(
      (conversation) => conversation.id !== id,
    );

    if (remaining.length === 0) {
      const conversation = createConversation();

      setConversations([conversation]);
      setActiveId(conversation.id);

      return;
    }

    setConversations(remaining);

    if (activeId === id) {
      setActiveId(remaining[0].id);
    }
  }

  function appendMessage(
    conversationId: string,
    message: Message,
  ) {
    setConversations((previous) =>
      previous.map((conversation) => {
        if (conversation.id !== conversationId) {
          return conversation;
        }

        return {
          ...conversation,
          title:
            conversation.messages.length === 0
              ? message.content.slice(0, 45)
              : conversation.title,
          messages: [
            ...conversation.messages,
            message,
          ],
          updatedAt: new Date().toISOString(),
        };
      }),
    );
  }

  function updateMessage(
    conversationId: string,
    messageId: string,
    update: Partial<Message>,
  ) {
    setConversations((previous) =>
      previous.map((conversation) => {
        if (conversation.id !== conversationId) {
          return conversation;
        }

        return {
          ...conversation,
          messages: conversation.messages.map((message) =>
            message.id === messageId
              ? { ...message, ...update }
              : message,
          ),
          updatedAt: new Date().toISOString(),
        };
      }),
    );
  }

  function handleAgentApprovalResponse(
    response: AgentQueryResponse,
    messageId: string,
    conversationId: string,
  ) {
    updateMessage(conversationId, messageId, {
      content: getAgentAnswer(response),
      agentStatus: response.status,
      agentTraces: response.traces,
      agentIterations: response.iterations,
      agentToolCalls: response.total_tool_calls,
      agentSources: response.sources,
      agentApprovalRequest: response.approval_request ?? undefined,
      model: response.model,
      provider: response.provider,
    });

    const approval = response.approval_request;
    const token = response.approval_token;
    const threadId = response.thread_id;
    const sessionId = response.session_id;

    if (
      response.status === "awaiting_approval" &&
      approval &&
      token &&
      threadId &&
      sessionId
    ) {
      setPendingApproval({
        messageId,
        conversationId,
        threadId,
        sessionId,
        approvalId: approval.approval_id,
        approvalToken: token,
        request: approval,
      });
    } else {
      clearPendingApproval();

      if (response.status === "awaiting_approval") {
        toast.error(
          "The agent requested approval, but the approval credentials were incomplete.",
        );
      }
    }
  }

  async function sendMessage(content: string) {
    const text = content.trim();

    if (!text || controller.current || !activeId) {
      return;
    }

    const limit = mode === "rag" || mode === "agent"
      ? 5000
      : 10000;

    if (text.length > limit) {
      toast.error(`Maximum ${limit} characters allowed`);
      return;
    }

    const conversationId = activeId;
    const requestMode = mode;

    const abortController = new AbortController();

    controller.current = abortController;
    setLoading(true);

    appendMessage(conversationId, {
      id: crypto.randomUUID(),
      role: "user",
      content: text,
      mode: requestMode,
      createdAt: new Date().toISOString(),
    });

    const start = performance.now();

    try {
      const message: Message = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: "",
        mode: requestMode,
        createdAt: new Date().toISOString(),
      };

      if (requestMode === "rag") {
        const response = await api.query(
          {
            question: text,
            ...settings,
          },
          abortController.signal,
        );

        message.content = response.answer;
        message.sources = response.sources;
        message.model = response.model;
        message.provider = response.provider;
      } else if (requestMode === "agent") {
        const existingConversation = conversations.find(
          (conversation) => conversation.id === conversationId,
        );

        const response = await api.agentQuery(
          {
            question: text,
            ...(existingConversation?.agentSessionId
              ? { session_id: existingConversation.agentSessionId }
              : {}),
          },
          abortController.signal,
        );

        if (response.session_id) {
          setConversations((previous) =>
            previous.map((conversation) =>
              conversation.id === conversationId
                ? {
                    ...conversation,
                    agentSessionId: response.session_id!,
                  }
                : conversation,
            ),
          );
        }

        message.content = getAgentAnswer(response);
        message.agentStatus = response.status;
        message.agentTraces = response.traces;
        message.agentIterations = response.iterations;
        message.agentToolCalls = response.total_tool_calls;
        message.agentSources = response.sources;
        message.agentApprovalRequest =
          response.approval_request ?? undefined;
        message.model = response.model;
        message.provider = response.provider;

        appendMessage(conversationId, message);

        handleAgentApprovalResponse(
          response,
          message.id,
          conversationId,
        );

        updateMessage(conversationId, message.id, {
          latencyMs: Math.round(performance.now() - start),
        });

        return;
      } else {
        const response = await api.chat(
          { message: text },
          abortController.signal,
        );

        Object.assign(message, {
          content: response.response,
          model: response.model,
          provider: response.provider,
        });
      }

      const latencyMs = Math.round(
        performance.now() - start,
      );

      appendMessage(conversationId, {
        ...message,
        latencyMs,
      });
    } catch (error) {
      if (
        error instanceof Error &&
        error.name === "AbortError"
      ) {
        toast.info("Request cancelled");
      } else {
        toast.error(
          error instanceof Error
            ? error.message
            : "Unable to generate response",
        );
      }
    } finally {
      controller.current = null;
      setLoading(false);
    }
  }

  async function resolveAgentApproval(
    action: ApprovalAction,
    reason?: string,
  ) {
    const approval = pendingApproval;

    if (!approval || controller.current) {
      return;
    }

    const abortController = new AbortController();

    controller.current = abortController;
    setLoading(true);

    try {
      const response = await api.agentApproval(
        {
          thread_id: approval.threadId,
          session_id: approval.sessionId,
          approval_id: approval.approvalId,
          approval_token: approval.approvalToken,
          action,
          reason,
        },
        abortController.signal,
      );

      handleAgentApprovalResponse(
        response,
        approval.messageId,
        approval.conversationId,
      );

      if (response.status === "completed") {
        toast.success("Agent action completed");
      } else if (response.status === "rejected") {
        toast.info("Agent action rejected");
      }
    } catch (error) {
      if (
        error instanceof Error &&
        error.name === "AbortError"
      ) {
        toast.info("Approval request cancelled");
      } else {
        toast.error(
          error instanceof Error
            ? error.message
            : "Unable to submit approval",
        );
      }
    } finally {
      controller.current = null;
      setLoading(false);
    }
  }

  function stopGeneration() {
    controller.current?.abort();
  }

  return {
    ready,
    conversations,
    activeId,
    activeConversation,
    mode,
    setMode,
    settings,
    setSettings,
    loading,
    pendingApproval,
    newConversation,
    selectConversation,
    deleteConversation,
    sendMessage,
    resolveAgentApproval,
    stopGeneration,
  };
}
