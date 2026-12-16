"use client";

import {
  useState,
  useEffect,
  useCallback,
  useRef,
} from "react";

import { toast } from "sonner";
import { api } from "@/lib/api";

import type {
  DocumentMetadata,
  KnowledgeBaseStats,
} from "@/types/api";

export interface UploadProgress {
  current: number;
  total: number;
  filename: string;
}

const PAGE_SIZE = 100;

export function useDocuments() {
  const [documents, setDocuments] =
    useState<DocumentMetadata[]>([]);

  const [stats, setStats] =
    useState<KnowledgeBaseStats | null>(null);

  const [loading, setLoading] = useState(true);

  const [uploading, setUploading] = useState(false);

  const [deleting, setDeleting] =
    useState<string | null>(null);

  const [clearing, setClearing] = useState(false);

  const [error, setError] =
    useState<string | null>(null);

  const [progress, setProgress] =
    useState<UploadProgress | null>(null);

  const mutationLock = useRef(false);
  const refreshVersion = useRef(0);

  const refresh = useCallback(async () => {
    const version = ++refreshVersion.current;

    setLoading(true);
    setError(null);

    try {
      const fetchDocuments = async () => {
        const result: DocumentMetadata[] = [];
        let offset = 0;

        while (true) {
          const page = await api.documents(
            PAGE_SIZE,
            offset,
          );

          result.push(...page);

          if (page.length < PAGE_SIZE) {
            break;
          }

          offset += PAGE_SIZE;
        }

        return result;
      };

      const [documentList, knowledgeStats] =
        await Promise.all([
          fetchDocuments(),
          api.stats(),
        ]);

      if (version !== refreshVersion.current) {
        return;
      }

      setDocuments(documentList);
      setStats(knowledgeStats);
    } catch (error) {
      if (version !== refreshVersion.current) {
        return;
      }

      setError(
        error instanceof Error
          ? error.message
          : "Unable to load knowledge base",
      );
    } finally {
      if (version === refreshVersion.current) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const versionRef = refreshVersion;

    const timeoutId = window.setTimeout(() => {
        void refresh();
    }, 0);

    return () => {
        window.clearTimeout(timeoutId);
        versionRef.current++;
    };
    }, [refresh]);

  async function uploadFiles(files: File[]) {
    if (!files.length || mutationLock.current) {
      return;
    }

    mutationLock.current = true;
    setUploading(true);

    let successful = 0;
    let duplicates = 0;
    let failed = 0;

    try {
      for (let index = 0; index < files.length; index++) {
        const file = files[index];

        setProgress({
          current: index + 1,
          total: files.length,
          filename: file.name,
        });

        try {
          const response = await api.ingest(file);

          if (response.duplicate) {
            duplicates++;

            toast.info(
              `${file.name} is already indexed`,
            );
          } else {
            successful++;

            toast.success(
              `${file.name} indexed successfully`,
              {
                description:
                  `${response.chunks_created} chunks created`,
              },
            );
          }
        } catch (error) {
          failed++;

          toast.error(
            `Failed to ingest ${file.name}`,
            {
              description:
                error instanceof Error
                  ? error.message
                  : "Unknown error",
            },
          );
        }
      }

      if (files.length > 1) {
        toast.info("Batch ingestion completed", {
          description:
            `${successful} indexed · ` +
            `${duplicates} duplicates · ` +
            `${failed} failed`,
        });
      }

      await refresh();
    } finally {
      mutationLock.current = false;
      setUploading(false);
      setProgress(null);
    }
  }

  async function deleteDocument(
    document: DocumentMetadata,
  ) {
    if (mutationLock.current) return;

    mutationLock.current = true;
    setDeleting(document.id);

    try {
      await api.deleteDocument(document.id);

      toast.success(
        `${document.filename} deleted`,
      );

      await refresh();
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : "Unable to delete document",
      );
    } finally {
      mutationLock.current = false;
      setDeleting(null);
    }
  }

  async function clearKnowledgeBase() {
    if (mutationLock.current) return;

    mutationLock.current = true;
    setClearing(true);

    try {
      await api.clearIndex();

      toast.success("Knowledge base cleared");

      await refresh();
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : "Unable to clear knowledge base",
      );
    } finally {
      mutationLock.current = false;
      setClearing(false);
    }
  }

  return {
    documents,
    stats,
    loading,
    uploading,
    deleting,
    clearing,
    error,
    progress,
    refresh,
    uploadFiles,
    deleteDocument,
    clearKnowledgeBase,
    busy:
      uploading ||
      deleting !== null ||
      clearing,
  };
}