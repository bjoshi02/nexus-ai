"use client";

import { useState, useMemo } from "react";
import { useRouter } from "next/navigation";

import {
  Search,
  FileText,
  Trash2,
  MessageSquare,
  FolderOpen,
  LoaderCircle,
  RefreshCw,
  AlertTriangle,
  ArrowUpDown,
} from "lucide-react";

import type {
  DocumentMetadata,
} from "@/types/api";

interface DocumentTableProps {
  documents: DocumentMetadata[];
  loading: boolean;
  busy: boolean;
  deleting: string | null;
  onDelete: (
    document: DocumentMetadata,
  ) => Promise<void>;
  onRefresh: () => Promise<void>;
  canDelete: boolean;
}

function formatSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(
    bytes /
    (1024 * 1024)
  ).toFixed(2)} MB`;
}

function formatDate(value: string | null) {
  if (!value) return "—";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) return "—";

  return date.toLocaleDateString("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

function getFileType(document: DocumentMetadata) {
  return document.filename
    .split(".")
    .pop()
    ?.toUpperCase() ?? "FILE";
}

export function DocumentTable({
  documents,
  loading,
  busy,
  deleting,
  onDelete,
  onRefresh,
  canDelete,
}: DocumentTableProps) {
  const router = useRouter();

  const [search, setSearch] = useState("");

  const [fileType, setFileType] =
    useState("all");

  const [sort, setSort] = useState<
    "newest" | "oldest" | "name" | "chunks"
  >("newest");

  const [selected, setSelected] =
    useState<DocumentMetadata | null>(null);

  const filtered = useMemo(() => {
    const result = documents.filter(
      (document) => {
        const matchesSearch = document.filename
          .toLowerCase()
          .includes(search.toLowerCase().trim());

        const matchesType =
          fileType === "all" ||
          getFileType(document) === fileType;

        return matchesSearch && matchesType;
      },
    );

    return result.sort((a, b) => {
      if (sort === "name") {
        return a.filename.localeCompare(
          b.filename,
        );
      }

      if (sort === "chunks") {
        return b.chunk_count - a.chunk_count;
      }

      const dateA =
        Date.parse(a.created_at ?? "") || 0;

      const dateB =
        Date.parse(b.created_at ?? "") || 0;

      return sort === "newest"
        ? dateB - dateA
        : dateA - dateB;
    });
  }, [documents, search, fileType, sort]);

  function chatWithDocument(
    document: DocumentMetadata,
  ) {
    const params = new URLSearchParams({
      file_id: document.id,
      source: document.filename,
    });

    router.push(`/?${params.toString()}`);
  }

  return (
    <section className="overflow-hidden rounded-xl border border-border bg-surface">
      <div className="p-4 sm:p-6">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold">
              Document library
            </h2>

            <p className="mt-1 text-xs text-muted">
              {documents.length} documents in your
              knowledge base
            </p>
          </div>

          <button
            disabled={busy || loading}
            onClick={() => void onRefresh()}
            aria-label="Refresh documents"
            className="rounded-lg border border-border p-2.5 text-muted hover:bg-surface-hover"
          >
            <RefreshCw
              size={16}
              className={
                loading ? "animate-spin" : ""
              }
            />
          </button>
        </div>

        <div className="mt-5 flex flex-wrap gap-2">
          <div className="flex min-w-[180px] flex-1 items-center gap-2 rounded-lg border border-border bg-background px-3">
            <Search
              size={16}
              className="text-muted"
            />

            <input
              value={search}
              onChange={(event) =>
                setSearch(event.target.value)
              }
              placeholder="Search documents..."
              className="w-full bg-transparent py-2.5 text-xs outline-none placeholder:text-muted"
            />
          </div>

          <select
            aria-label="Filter file type"
            value={fileType}
            onChange={(event) =>
              setFileType(event.target.value)
            }
            className="rounded-lg border border-border bg-background px-3 py-2.5 text-xs"
          >
            <option value="all">All types</option>
            <option value="PDF">PDF</option>
            <option value="TXT">TXT</option>
            <option value="DOCX">DOCX</option>
          </select>

          <div className="flex items-center gap-2 rounded-lg border border-border bg-background px-3">
            <ArrowUpDown
              size={13}
              className="text-muted"
            />

            <select
              aria-label="Sort documents"
              value={sort}
              onChange={(event) =>
                setSort(
                  event.target.value as typeof sort,
                )
              }
              className="bg-transparent py-2.5 text-xs outline-none"
            >
              <option value="newest">
                Newest first
              </option>

              <option value="oldest">
                Oldest first
              </option>

              <option value="name">
                Name A–Z
              </option>

              <option value="chunks">
                Most chunks
              </option>
            </select>
          </div>
        </div>
      </div>

      {loading && documents.length === 0 ? (
        <div className="flex justify-center py-16">
          <LoaderCircle
            size={25}
            className="animate-spin text-accent"
          />
        </div>
      ) : filtered.length === 0 ? (
        <div className="flex flex-col items-center px-4 py-16">
          <FolderOpen
            size={38}
            className="mb-4 text-muted"
          />

          <p className="text-sm font-medium">
            {documents.length === 0
              ? "No documents yet"
              : "No matching documents"}
          </p>

          <p className="mt-2 text-center text-xs text-muted">
            {documents.length === 0
              ? "Upload your first document to get started."
              : "Try changing your search or filters."}
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[700px] text-left text-xs">
            <thead className="border-y border-border bg-background text-muted">
              <tr>
                <th className="px-5 py-3 font-medium">
                  Document
                </th>

                <th className="px-4 py-3 font-medium">
                  Size
                </th>

                <th className="px-4 py-3 font-medium">
                  Chunks
                </th>

                <th className="px-4 py-3 font-medium">
                  Added
                </th>

                <th className="px-4 py-3 font-medium">
                  Status
                </th>

                <th className="px-5 py-3 text-right font-medium">
                  Actions
                </th>
              </tr>
            </thead>

            <tbody>
              {filtered.map((document) => (
                <tr
                  key={document.id}
                  className="border-b border-border last:border-b-0 hover:bg-surface-hover/50"
                >
                  <td className="px-5 py-4">
                    <div className="flex items-center gap-3">
                      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-accent-soft text-accent-text">
                        <FileText size={19} />
                      </div>

                      <div className="min-w-0">
                        <p
                          title={document.filename}
                          className="max-w-[240px] truncate font-medium"
                        >
                          {document.filename}
                        </p>

                        <p className="mt-1 text-[10px] text-muted">
                          {getFileType(document)}
                        </p>
                      </div>
                    </div>
                  </td>

                  <td className="whitespace-nowrap px-4 py-4 text-muted">
                    {formatSize(
                      document.file_size,
                    )}
                  </td>

                  <td className="px-4 py-4 font-mono">
                    {document.chunk_count}
                  </td>

                  <td className="whitespace-nowrap px-4 py-4 text-muted">
                    {formatDate(
                      document.created_at,
                    )}
                  </td>

                  <td className="px-4 py-4">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[10px] ${
                        document.chunk_count > 0
                          ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                          : "bg-amber-500/10 text-amber-600 dark:text-amber-400"
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          document.chunk_count > 0
                            ? "bg-emerald-500"
                            : "bg-amber-500"
                        }`}
                      />

                      {document.chunk_count > 0
                        ? "Indexed"
                        : "No chunks"}
                    </span>
                  </td>

                  <td className="px-5 py-4">
                    <div className="flex justify-end gap-1">
                      <button
                        disabled={
                          busy ||
                          document.chunk_count === 0
                        }
                        onClick={() =>
                          chatWithDocument(document)
                        }
                        title="Chat with document"
                        aria-label={`Chat with ${document.filename}`}
                        className="rounded-lg p-2 text-muted hover:bg-accent-soft hover:text-accent-text"
                      >
                        <MessageSquare size={16} />
                      </button>

                      {canDelete && (
                        <button
                        disabled={busy}
                        onClick={() =>
                          setSelected(document)
                        }
                        title="Delete document"
                        aria-label={`Delete ${document.filename}`}
                        className="rounded-lg p-2 text-muted hover:bg-red-500/10 hover:text-red-500"
                      >
                        {deleting === document.id ? (
                          <LoaderCircle
                            size={16}
                            className="animate-spin"
                          />
                        ) : (
                          <Trash2 size={16} />
                        )}
                      </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="border-t border-border px-5 py-3 text-[11px] text-muted">
        Showing {filtered.length} of{" "}
        {documents.length} documents
      </div>

      {canDelete && selected && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
          <div
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="delete-title"
            className="animate-enter w-full max-w-md rounded-2xl border border-border bg-surface p-6 shadow-xl"
          >
            <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-xl bg-red-500/10 text-red-500">
              <AlertTriangle size={23} />
            </div>

            <h3
              id="delete-title"
              className="text-lg font-semibold"
            >
              Delete document?
            </h3>

            <p className="mt-3 break-all text-sm leading-relaxed text-muted">
              <strong className="text-foreground">
                {selected.filename}
              </strong>{" "}
              and its {selected.chunk_count} indexed
              chunks will be removed from the
              knowledge base.
            </p>

            <p className="mt-2 text-xs text-muted">
              This action cannot be undone.
            </p>

            <div className="mt-6 flex justify-end gap-2">
              <button
                onClick={() => setSelected(null)}
                className="rounded-lg border border-border px-4 py-2.5 text-xs hover:bg-surface-hover"
              >
                Cancel
              </button>

              <button
                disabled={busy}
                onClick={() => {
                  const document = selected;
                  setSelected(null);
                  void onDelete(document);
                }}
                className="rounded-lg bg-red-600 px-4 py-2.5 text-xs font-medium text-white hover:bg-red-700"
              >
                Delete document
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}