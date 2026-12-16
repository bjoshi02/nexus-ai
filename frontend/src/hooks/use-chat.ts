"use client";

import {
  useState,
  useEffect,
  useRef,
} from "react";

import { toast } from "sonner";
import { api } from "@/lib/api";

import type {
  ChatMode,
  Conversation,
  Message,
  RetrievalSettings,
} from "@/types/chat";

const STORAGE_KEY = "nexusai-conversations-v1";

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

  const controller = useRef<AbortController | null>(
    null,
  );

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

  function newConversation() {
    if (controller.current) return;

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

    setActiveId(id);
    setSettings({});
 }

  function deleteConversation(id: string) {
    if (controller.current) return;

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

  async function sendMessage(content: string) {
    const text = content.trim();

    if (!text || controller.current || !activeId) {
      return;
    }

    const limit = mode === "rag" ? 5000 : 10000;

    if (text.length > limit) {
      toast.error(`Maximum ${limit} characters allowed`);
      return;
    }

    const conversationId = activeId;
    const abortController = new AbortController();

    controller.current = abortController;
    setLoading(true);

    appendMessage(conversationId, {
      id: crypto.randomUUID(),
      role: "user",
      content: text,
      mode,
      createdAt: new Date().toISOString(),
    });

    const start = performance.now();

    try {
      const message: Message = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: "",
        mode,
        createdAt: new Date().toISOString(),
      };

      if (mode === "rag") {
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
      } else {
        const response = await api.chat(
          { message: text },
          abortController.signal,
        );

        message.content = response.response;
        message.model = response.model;
        message.provider = response.provider;
      }

      message.latencyMs = Math.round(
        performance.now() - start,
      );

      appendMessage(conversationId, message);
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
    newConversation,
    selectConversation,
    deleteConversation,
    sendMessage,
    stopGeneration,
  };
}