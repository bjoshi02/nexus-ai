"use client";

import { useState } from "react";

import {
  Menu,
  Database,
  AlertCircle,
  Trash2,
  AlertTriangle,
} from "lucide-react";

import { Sidebar } from "@/components/layout/sidebar";

import { KnowledgeStats } from "@/components/documents/knowledge-stats";

import { DocumentUpload } from "@/components/documents/document-upload";

import { DocumentTable } from "@/components/documents/document-table";

import { useDocuments } from "@/hooks/use-documents";

export default function DocumentsPage() {
  const knowledge = useDocuments();

  const canMutateDocuments =
    process.env.NODE_ENV !== "production";

  const [sidebarOpen, setSidebarOpen] =
    useState(false);

  const [showClear, setShowClear] =
    useState(false);

  const [confirmation, setConfirmation] =
    useState("");

  return (
    <div className="flex h-dvh overflow-hidden bg-background">
      <div className="hidden md:block">
        <Sidebar />
      </div>

      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <button
            aria-label="Close sidebar overlay"
            onClick={() => setSidebarOpen(false)}
            className="absolute inset-0 bg-black/50"
          />

          <div className="relative z-10 h-full">
            <Sidebar
              onClose={() =>
                setSidebarOpen(false)
              }
            />
          </div>
        </div>
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-16 shrink-0 items-center justify-between gap-3 border-b border-border px-4 sm:px-7">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
              className="rounded-lg p-2 text-muted hover:bg-surface-hover md:hidden"
            >
              <Menu size={21} />
            </button>

            <div>
              <h2 className="text-sm font-semibold">
                Knowledge Base
              </h2>

              <p className="mt-0.5 hidden text-[11px] text-muted sm:block">
                Document ingestion and vector storage
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-border bg-surface px-3 py-1.5 text-[10px] text-muted sm:text-xs">
            <Database
              size={14}
              className="text-accent-text"
            />
            Vector storage
          </div>
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto">
          <div className="animate-enter mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-8">
            <div>
              <p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.2em] text-accent-text">
                Knowledge management
              </p>

              <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">
                Your knowledge base
              </h1>

              <p className="mt-2 text-sm leading-relaxed text-muted">
                Manage the documents and embeddings
                powering your intelligent AI workspace.
              </p>
            </div>

            {knowledge.error && (
              <div className="flex items-center gap-3 rounded-xl border border-red-500/30 bg-red-500/5 p-4">
                <AlertCircle
                  size={20}
                  className="shrink-0 text-red-500"
                />

                <div className="min-w-0 flex-1">
                  <p className="text-sm font-medium">
                    Unable to load knowledge base
                  </p>

                  <p className="mt-1 text-xs text-muted">
                    {knowledge.error}
                  </p>
                </div>

                <button
                  disabled={knowledge.busy}
                  onClick={() =>
                    void knowledge.refresh()
                  }
                  className="rounded-lg border border-border px-3 py-2 text-xs"
                >
                  Retry
                </button>
              </div>
            )}

            <KnowledgeStats
              documentCount={
                knowledge.documents.length
              }
              stats={knowledge.stats}
              loading={knowledge.loading}
            />

            {canMutateDocuments ? (
              <DocumentUpload
                uploading={knowledge.uploading}
                disabled={knowledge.busy}
                progress={knowledge.progress}
                onUpload={knowledge.uploadFiles}
              />
            ) : (
              <div className="rounded-xl border border-border bg-surface p-5">
                <h2 className="text-sm font-semibold">
                  Knowledge base is read-only
                </h2>
                <p className="mt-2 text-xs leading-relaxed text-muted">
                  Document ingestion and deletion are disabled
                  in this production deployment. You can still
                  browse indexed documents and use them for AI queries.
                </p>
              </div>
            )}

            <DocumentTable
              documents={knowledge.documents}
              loading={knowledge.loading}
              busy={knowledge.busy}
              deleting={knowledge.deleting}
              onDelete={knowledge.deleteDocument}
              onRefresh={knowledge.refresh}
              canDelete={canMutateDocuments}
            />

            {canMutateDocuments && (
              <section className="rounded-xl border border-red-500/20 bg-surface p-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h3 className="text-sm font-medium text-red-500">
                    Danger zone
                  </h3>

                  <p className="mt-2 max-w-lg text-xs leading-relaxed text-muted">
                    Permanently remove the indexed
                    knowledge base. Existing chat
                    history is not affected.
                  </p>
                </div>

                <button
                  disabled={
                    knowledge.busy ||
                    knowledge.loading ||
                    knowledge.error !== null ||
                    (
                      knowledge.documents.length === 0 &&
                      !knowledge.stats?.total_vectors
                    )
                  }
                  onClick={() => {
                    setConfirmation("");
                    setShowClear(true);
                  }}
                  className="flex items-center gap-2 rounded-lg border border-red-500/30 px-4 py-2.5 text-xs font-medium text-red-500 hover:bg-red-500/10"
                >
                  <Trash2 size={15} />
                  Clear knowledge base
                </button>
              </div>
            </section>
            )}

            <p className="pb-4 text-center text-[10px] text-muted">
              NexusAI Knowledge Engine ·
              PostgreSQL + pgvector
            </p>
          </div>
        </div>
      </main>

      {canMutateDocuments && showClear && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
          <div
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="clear-title"
            className="animate-enter w-full max-w-md rounded-2xl border border-border bg-surface p-6"
          >
            <AlertTriangle
              size={28}
              className="mb-4 text-red-500"
            />

            <h2
              id="clear-title"
              className="text-lg font-semibold"
            >
              Clear knowledge base?
            </h2>

            <p className="mt-3 text-sm leading-relaxed text-muted">
              This will request permanent removal of
              all indexed knowledge. You will need
              to ingest documents again.
            </p>

            <label className="mt-5 block text-xs">
              Type{" "}
              <strong className="text-red-500">
                DELETE
              </strong>{" "}
              to confirm.
            </label>

            <input
              autoFocus
              value={confirmation}
              onChange={(event) =>
                setConfirmation(event.target.value)
              }
              placeholder="DELETE"
              className="mt-2 w-full rounded-lg border border-border bg-background px-3 py-3 text-sm outline-none focus:border-red-500"
            />

            <div className="mt-6 flex justify-end gap-2">
              <button
                onClick={() => setShowClear(false)}
                className="rounded-lg border border-border px-4 py-2.5 text-xs"
              >
                Cancel
              </button>

              <button
                disabled={
                  confirmation !== "DELETE" ||
                  knowledge.busy
                }
                onClick={() => {
                  setShowClear(false);

                  void knowledge.clearKnowledgeBase();
                }}
                className="rounded-lg bg-red-600 px-4 py-2.5 text-xs font-medium text-white hover:bg-red-700"
              >
                Clear everything
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}