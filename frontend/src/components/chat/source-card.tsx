"use client";

import { useState } from "react";

import {
  FileText,
  ChevronDown,
  ChevronRight,
} from "lucide-react";

import type { SourceReference } from "@/types/api";

export function SourceCard({
  source,
}: {
  source: SourceReference;
}) {
  const [expanded, setExpanded] = useState(false);

  const scores = [
    {
      label: "Similarity",
      value: source.similarity_score,
    },
    {
      label: "Lexical",
      value: source.lexical_score,
    },
    {
      label: "RRF",
      value: source.rrf_score,
    },
    {
      label: "Rerank",
      value: source.rerank_score,
    },
  ].filter(({ value }) => value != null);

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-surface">
      <button
        onClick={() => setExpanded(!expanded)}
        aria-expanded={expanded}
        className="flex w-full items-center gap-3 p-3 text-left transition hover:bg-surface-hover"
      >
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-accent-soft text-xs font-semibold text-accent-text">
          {String(source.reference_id).padStart(2, "0")}
        </div>

        <div className="min-w-0 flex-1">
          <p className="truncate text-xs font-medium">
            {source.source}
          </p>

          <p className="mt-1 flex items-center gap-1 text-[11px] text-muted">
            <FileText size={11} />

            {source.page_number != null
              ? `Page ${source.page_number}`
              : "Document chunk"}
          </p>
        </div>

        {expanded ? (
          <ChevronDown size={15} className="text-muted" />
        ) : (
          <ChevronRight size={15} className="text-muted" />
        )}
      </button>

      {expanded && (
        <div className="animate-enter space-y-4 border-t border-border p-4">
          <p className="whitespace-pre-wrap text-xs leading-relaxed">
            {source.content}
          </p>

          {scores.length > 0 && (
            <div className="grid grid-cols-2 gap-2">
              {scores.map(({ label, value }) => (
                <div
                  key={label}
                  className="rounded-lg bg-surface-hover p-2.5"
                >
                  <p className="text-[10px] text-muted">
                    {label}
                  </p>

                  <p className="mt-1 font-mono text-xs text-accent-text">
                    {value?.toFixed(4)}
                  </p>
                </div>
              ))}
            </div>
          )}

          {Object.keys(source.ranks).length > 0 && (
            <div className="flex flex-wrap gap-2">
              {Object.entries(source.ranks).map(
                ([name, rank]) => (
                  <span
                    key={name}
                    className="rounded-md border border-border px-2 py-1 text-[10px] text-muted"
                  >
                    {name}: #{rank}
                  </span>
                ),
              )}
            </div>
          )}

          <p className="break-all font-mono text-[10px] text-muted">
            Chunk: {source.chunk_id}
          </p>
        </div>
      )}
    </div>
  );
}