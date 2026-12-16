"use client";

import { useState } from "react";

import {
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

import {
  ChartNoAxesCombined,
  Timer,
  Info,
} from "lucide-react";

import type {
  EvaluationSnapshot,
} from "@/types/evaluation";

interface RetrievalEvaluationProps {
  data: EvaluationSnapshot["retrieval"];
}

const tooltipStyle = {
  backgroundColor: "var(--surface)",
  border: "1px solid var(--border)",
  borderRadius: "10px",
  color: "var(--foreground)",
  fontSize: "12px",
};

function formatMetric(value: number | null) {
  return value === null
    ? "—"
    : value.toFixed(4);
}

function formatLatency(value: number | null) {
  return value === null
    ? "—"
    : `${value.toFixed(2)} ms`;
}

export function RetrievalEvaluation({
  data,
}: RetrievalEvaluationProps) {
  const [metric, setMetric] = useState<
    "all" | "precision" | "recall" | "mrr" | "ndcg"
  >("all");

  const metrics = [
    {
      key: "precision",
      label: "Precision",
      color: "#8874ed",
    },
    {
      key: "recall",
      label: "Recall",
      color: "#38bdf8",
    },
    {
      key: "mrr",
      label: "MRR",
      color: "#34d399",
    },
    {
      key: "ndcg",
      label: "NDCG",
      color: "#f59e0b",
    },
  ];

  const latencyData = data.results.filter(
    (result) => result.avgLatencyMs !== null,
  );

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-border bg-surface p-5 sm:p-6">
        <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <ChartNoAxesCombined
              size={21}
              className="text-accent-text"
            />

            <div>
              <h2 className="text-base font-semibold">
                Retrieval quality
              </h2>

              <p className="mt-1 text-xs text-muted">
                {data.indexedChunks} indexed chunks
                {" · "}
                {data.date}
              </p>
            </div>
          </div>

          <select
            aria-label="Select retrieval metric"
            value={metric}
            onChange={(event) =>
              setMetric(
                event.target.value as typeof metric,
              )
            }
            className="rounded-lg border border-border bg-background px-3 py-2 text-xs"
          >
            <option value="all">
              All metrics
            </option>
            <option value="precision">
              Precision
            </option>
            <option value="recall">
              Recall
            </option>
            <option value="mrr">MRR</option>
            <option value="ndcg">NDCG</option>
          </select>
        </div>

        <div className="h-[320px] w-full min-w-0">
          <ResponsiveContainer
            width="100%"
            height="100%"
          >
            <BarChart
              data={data.results}
              barCategoryGap="20%"
            >
              <CartesianGrid
                stroke="var(--border)"
                strokeDasharray="3 3"
                vertical={false}
              />

              <XAxis
                dataKey="name"
                tick={{
                  fill: "var(--muted)",
                  fontSize: 11,
                }}
                axisLine={false}
                tickLine={false}
              />

              <YAxis
                domain={[0, 1]}
                tick={{
                  fill: "var(--muted)",
                  fontSize: 11,
                }}
                axisLine={false}
                tickLine={false}
                width={35}
              />

              <Tooltip
                contentStyle={tooltipStyle}
                cursor={{
                  fill: "var(--surface-hover)",
                }}
              />

              <Legend
                wrapperStyle={{
                  fontSize: "11px",
                  paddingTop: "15px",
                }}
              />

              {metrics
                .filter(
                  (item) =>
                    metric === "all" ||
                    metric === item.key,
                )
                .map((item) => (
                  <Bar
                    key={item.key}
                    dataKey={item.key}
                    name={item.label}
                    fill={item.color}
                    radius={[4, 4, 0, 0]}
                    maxBarSize={36}
                  />
                ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-4 flex items-start gap-2 rounded-lg bg-background p-3">
          <Info
            size={15}
            className="mt-0.5 shrink-0 text-accent-text"
          />

          <p className="text-xs leading-relaxed text-muted">
            Higher values indicate better retrieval
            quality. Missing measurements are
            omitted rather than treated as zero.
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-border bg-surface p-5 sm:p-6">
        <div className="mb-6 flex items-center gap-3">
          <Timer
            size={21}
            className="text-accent-text"
          />

          <div>
            <h2 className="text-base font-semibold">
              Retrieval latency
            </h2>

            <p className="mt-1 text-xs text-muted">
              Average and percentile latency in
              milliseconds
            </p>
          </div>
        </div>

        <div className="h-[280px] w-full min-w-0">
          <ResponsiveContainer
            width="100%"
            height="100%"
          >
            <BarChart
              data={latencyData}
              layout="vertical"
              barCategoryGap="20%"
            >
              <CartesianGrid
                stroke="var(--border)"
                strokeDasharray="3 3"
                horizontal={false}
              />

              <XAxis
                type="number"
                tick={{
                  fill: "var(--muted)",
                  fontSize: 11,
                }}
                axisLine={false}
                tickLine={false}
                unit=" ms"
              />

              <YAxis
                type="category"
                dataKey="name"
                width={80}
                tick={{
                  fill: "var(--muted)",
                  fontSize: 11,
                }}
                axisLine={false}
                tickLine={false}
              />

              <Tooltip
                contentStyle={tooltipStyle}
                cursor={{
                  fill: "var(--surface-hover)",
                }}
              />

              <Legend
                wrapperStyle={{
                  fontSize: "11px",
                }}
              />

              <Bar
                dataKey="avgLatencyMs"
                name="Average"
                fill="#8874ed"
                radius={[0, 4, 4, 0]}
                maxBarSize={20}
              />

              <Bar
                dataKey="p95LatencyMs"
                name="P95"
                fill="#38bdf8"
                radius={[0, 4, 4, 0]}
                maxBarSize={20}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="overflow-hidden rounded-xl border border-border bg-surface">
        <div className="p-5">
          <h2 className="text-base font-semibold">
            Detailed retrieval results
          </h2>

          <p className="mt-1 text-xs text-muted">
            Recorded benchmark measurements
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[850px] text-left text-xs">
            <thead className="border-y border-border bg-background text-muted">
              <tr>
                {[
                  "Retriever",
                  "Precision",
                  "Recall",
                  "MRR",
                  "NDCG",
                  "Average",
                  "P50",
                  "P95",
                ].map((header) => (
                  <th
                    key={header}
                    className="whitespace-nowrap px-4 py-3 font-medium"
                  >
                    {header}
                  </th>
                ))}
              </tr>
            </thead>

            <tbody>
              {data.results.map((result) => (
                <tr
                  key={result.name}
                  className="border-b border-border last:border-b-0 hover:bg-surface-hover/50"
                >
                  <td className="px-4 py-4 font-medium">
                    {result.name}
                  </td>

                  {[
                    result.precision,
                    result.recall,
                    result.mrr,
                    result.ndcg,
                  ].map((value, index) => (
                    <td
                      key={index}
                      className="px-4 py-4 font-mono"
                    >
                      {formatMetric(value)}
                    </td>
                  ))}

                  {[
                    result.avgLatencyMs,
                    result.p50LatencyMs,
                    result.p95LatencyMs,
                  ].map((value, index) => (
                    <td
                      key={index}
                      className="whitespace-nowrap px-4 py-4 font-mono text-muted"
                    >
                      {formatLatency(value)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}