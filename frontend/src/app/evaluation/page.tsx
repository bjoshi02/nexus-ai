"use client";

import {
  useState,
  useEffect,
  useRef,
} from "react";

import {
  Menu,
  ChartNoAxesCombined,
  Target,
  Layers,
  ShieldCheck,
  TrendingUp,
  Download,
  Upload,
  RotateCcw,
  FlaskConical,
  Info,
} from "lucide-react";

import { toast } from "sonner";

import { Sidebar } from "@/components/layout/sidebar";

import { MetricCard } from "@/components/evaluation/metric-card";

import { RetrievalEvaluation } from "@/components/evaluation/retrieval-evaluation";

import { ContextEvaluation } from "@/components/evaluation/context-evaluation";

import { AnswerEvaluation } from "@/components/evaluation/answer-evaluation";

import {
  defaultEvaluation,
  isEvaluationSnapshot,
} from "@/data/evaluation";

import type {
  EvaluationSnapshot,
} from "@/types/evaluation";

type EvaluationTab =
  | "retrieval"
  | "context"
  | "answers";

const STORAGE_KEY = "nexusai-evaluation-v1";

const tabs = [
  {
    id: "retrieval",
    label: "Retrieval",
    icon: ChartNoAxesCombined,
  },
  {
    id: "context",
    label: "Context optimization",
    icon: Layers,
  },
  {
    id: "answers",
    label: "Answer quality",
    icon: FlaskConical,
  },
] as const;

export default function EvaluationPage() {
  const [snapshot, setSnapshot] =
    useState<EvaluationSnapshot>(
      defaultEvaluation,
    );

  const [activeTab, setActiveTab] =
    useState<EvaluationTab>("retrieval");

  const [sidebarOpen, setSidebarOpen] =
    useState(false);

  const [ready, setReady] = useState(false);

  const inputRef =
    useRef<HTMLInputElement>(null);

  useEffect(() => {
    const timeoutId = window.setTimeout(() => {
      try {
        const stored =
          localStorage.getItem(STORAGE_KEY);

        if (stored) {
          const parsed: unknown =
            JSON.parse(stored);

          if (isEvaluationSnapshot(parsed)) {
            setSnapshot(parsed);
          }
        }
      } catch {
        // Fall back to the bundled snapshot.
      }

      setReady(true);
    }, 0);

    return () =>
      window.clearTimeout(timeoutId);
  }, []);

  function saveSnapshot(
    nextSnapshot: EvaluationSnapshot,
  ) {
    setSnapshot(nextSnapshot);

    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(nextSnapshot),
      );
    } catch {
      toast.warning(
        "Snapshot loaded but could not be saved locally",
      );
    }
  }

  async function importSnapshot(file: File) {
    try {
      if (file.size > 1024 * 1024) {
        throw new Error(
          "Snapshot must be smaller than 1 MB",
        );
      }

      const parsed: unknown = JSON.parse(
        await file.text(),
      );

      if (!isEvaluationSnapshot(parsed)) {
        throw new Error(
          "Invalid evaluation snapshot format",
        );
      }

      saveSnapshot(parsed);

      toast.success("Benchmark snapshot imported");
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : "Unable to import snapshot",
      );
    }
  }

  function exportSnapshot() {
    const blob = new Blob(
      [JSON.stringify(snapshot, null, 2)],
      {
        type: "application/json",
      },
    );

    const url = URL.createObjectURL(blob);

    const anchor =
      document.createElement("a");

    anchor.href = url;

    anchor.download =
      "nexusai-evaluation-snapshot.json";

    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();

    window.setTimeout(() => {
      URL.revokeObjectURL(url);
    }, 1000);

    toast.success("Benchmark snapshot exported");
  }

  function resetSnapshot() {
    saveSnapshot(defaultEvaluation);

    toast.success(
      "Default benchmark snapshot restored",
    );
  }

  const bestRecall =
    snapshot.retrieval.results.reduce<
      (typeof snapshot.retrieval.results)[number] | null
    >((best, current) => {
      if (current.recall === null) return best;

      if (
        best === null ||
        current.recall > (best.recall ?? -1)
      ) {
        return current;
      }

      return best;
    }, null);

  const bestNdcg =
    snapshot.retrieval.results.reduce<
      (typeof snapshot.retrieval.results)[number] | null
    >((best, current) => {
      if (current.ndcg === null) return best;

      if (
        best === null ||
        current.ndcg > (best.ndcg ?? -1)
      ) {
        return current;
      }

      return best;
    }, null);

  const compressed =
    snapshot.context.results.find(
      (result) =>
        result.name.toLowerCase() === "compressed",
    );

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
                Evaluation Studio
              </h2>

              <p className="mt-0.5 hidden text-[11px] text-muted sm:block">
                RAG performance and experimentation
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-border bg-surface px-3 py-1.5 text-[10px] text-muted sm:text-xs">
            <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
            Recorded snapshot
          </div>
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto">
          <div className="animate-enter mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-8">
            <div className="flex flex-wrap items-end justify-between gap-5">
              <div>
                <p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.2em] text-accent-text">
                  AI performance analytics
                </p>

                <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">
                  Measure what matters.
                </h1>

                <p className="mt-2 max-w-xl text-sm leading-relaxed text-muted">
                  Understand retrieval quality,
                  context efficiency and answer
                  correctness across RAG
                  configurations.
                </p>
              </div>

              <div className="flex flex-wrap gap-2">
                <input
                  ref={inputRef}
                  type="file"
                  accept=".json,application/json"
                  hidden
                  onChange={(event) => {
                    const file =
                      event.target.files?.[0];

                    if (file) {
                      void importSnapshot(file);
                    }

                    event.target.value = "";
                  }}
                />

                <button
                  disabled={!ready}
                  onClick={() =>
                    inputRef.current?.click()
                  }
                  className="flex items-center gap-2 rounded-lg border border-border bg-surface px-3 py-2.5 text-xs hover:bg-surface-hover"
                >
                  <Upload size={15} />
                  Import
                </button>

                <button
                  disabled={!ready}
                  onClick={exportSnapshot}
                  className="flex items-center gap-2 rounded-lg bg-accent px-3 py-2.5 text-xs font-medium text-white hover:bg-accent-hover"
                >
                  <Download size={15} />
                  Export JSON
                </button>

                <button
                  disabled={!ready}
                  onClick={resetSnapshot}
                  aria-label="Restore default snapshot"
                  title="Restore default snapshot"
                  className="rounded-lg border border-border bg-surface p-2.5 text-muted hover:bg-surface-hover"
                >
                  <RotateCcw size={16} />
                </button>
              </div>
            </div>

            <div className="flex items-start gap-3 rounded-xl border border-border bg-surface p-4">
              <Info
                size={18}
                className="mt-0.5 shrink-0 text-accent-text"
              />

              <div>
                <p className="text-xs font-medium">
                  {snapshot.name}
                </p>

                <p className="mt-1 text-xs leading-relaxed text-muted">
                  Historical benchmark results.
                  These metrics do not automatically
                  change when documents are added
                  or removed from the knowledge base.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
              <MetricCard
                label="Best recorded recall"
                value={
                  bestRecall?.recall != null
                    ? `${(
                        bestRecall.recall * 100
                      ).toFixed(2)}%`
                    : "—"
                }
                description={
                  bestRecall?.name ??
                  "No recorded result"
                }
                icon={Target}
              />

              <MetricCard
                label="Best recorded NDCG"
                value={
                  bestNdcg?.ndcg != null
                    ? bestNdcg.ndcg.toFixed(4)
                    : "—"
                }
                description={
                  bestNdcg?.name ??
                  "No recorded result"
                }
                icon={TrendingUp}
              />

              <MetricCard
                label="Context reduction"
                value={
                  compressed
                    ? `${compressed.reduction.toFixed(0)}%`
                    : "—"
                }
                description="Compressed configuration"
                icon={Layers}
              />

              <MetricCard
                label="Budget violations"
                value={
                  compressed
                    ? compressed.violations.toString()
                    : "—"
                }
                description="Compressed configuration"
                icon={ShieldCheck}
              />
            </div>

            <div className="flex gap-1 overflow-x-auto rounded-xl border border-border bg-surface p-1.5">
              {tabs.map((tab) => {
                const Icon = tab.icon;

                return (
                  <button
                    key={tab.id}
                    aria-pressed={
                      activeTab === tab.id
                    }
                    onClick={() =>
                      setActiveTab(tab.id)
                    }
                    className={`flex flex-1 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-4 py-3 text-xs transition ${
                      activeTab === tab.id
                        ? "bg-accent-soft font-medium text-accent-text"
                        : "text-muted hover:bg-surface-hover"
                    }`}
                  >
                    <Icon size={16} />
                    {tab.label}
                  </button>
                );
              })}
            </div>

            {activeTab === "retrieval" && (
              <RetrievalEvaluation
                data={snapshot.retrieval}
              />
            )}

            {activeTab === "context" && (
              <ContextEvaluation
                data={snapshot.context}
              />
            )}

            {activeTab === "answers" && (
              <AnswerEvaluation
                data={snapshot.answers}
              />
            )}

            <p className="pb-4 text-center text-[10px] text-muted">
              NexusAI Evaluation Engine ·
              Measure · Compare · Improve
            </p>
          </div>
        </div>
      </main>
    </div>
  );
}