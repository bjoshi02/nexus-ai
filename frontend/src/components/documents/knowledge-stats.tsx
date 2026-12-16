import {
  Files,
  Layers,
  Database,
  Network,
} from "lucide-react";

import type {
  KnowledgeBaseStats,
} from "@/types/api";

interface KnowledgeStatsProps {
  documentCount: number;
  stats: KnowledgeBaseStats | null;
  loading: boolean;
}

export function KnowledgeStats({
  documentCount,
  stats,
  loading,
}: KnowledgeStatsProps) {
  const cards = [
    {
      label: "Total documents",
      value: documentCount.toLocaleString(),
      description: "Registered documents",
      icon: Files,
    },
    {
      label: "Indexed chunks",
      value:
        stats?.total_vectors.toLocaleString() ??
        "—",
      description: "Stored vector embeddings",
      icon: Layers,
    },
    {
      label: "Vector storage",
      value:
        stats?.storage_type ===
        "postgresql-pgvector"
          ? "pgvector"
          : stats?.storage_type ?? "—",
      description: "Storage engine",
      icon: Database,
    },
    {
      label: "Vector index",
      value:
        stats?.index_type.toUpperCase() ??
        "—",
      description: "Configured index type",
      icon: Network,
    },
  ];

  return (
    <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
      {cards.map(
        ({
          label,
          value,
          description,
          icon: Icon,
        }) => (
          <div
            key={label}
            className="rounded-xl border border-border bg-surface p-4 sm:p-5"
          >
            <div className="mb-5 flex items-center justify-between">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent-soft text-accent-text">
                <Icon size={20} />
              </div>
            </div>

            <p className="text-xs font-medium text-muted">
              {label}
            </p>

            {loading ? (
              <div className="my-2 h-8 w-20 animate-pulse rounded-md bg-surface-hover" />
            ) : (
              <p className="mt-2 break-all text-2xl font-semibold tracking-tight sm:text-3xl">
                {value}
              </p>
            )}

            <p className="mt-2 text-[11px] text-muted">
              {description}
            </p>
          </div>
        ),
      )}
    </div>
  );
}