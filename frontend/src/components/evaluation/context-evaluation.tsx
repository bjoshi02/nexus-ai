"use client";

import {
  BarChart,
  Bar,
  Cell,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
} from "recharts";

import {
  Layers,
  ShieldCheck,
} from "lucide-react";

import type {
  EvaluationSnapshot,
} from "@/types/evaluation";

interface ContextEvaluationProps {
  data: EvaluationSnapshot["context"];
}

const tooltipStyle = {
  backgroundColor: "var(--surface)",
  border: "1px solid var(--border)",
  borderRadius: "10px",
  color: "var(--foreground)",
  fontSize: "12px",
};

export function ContextEvaluation({
  data,
}: ContextEvaluationProps) {
  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-border bg-surface p-5 sm:p-6">
        <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <Layers
              size={21}
              className="text-accent-text"
            />

            <div>
              <h2 className="text-base font-semibold">
                Context token consumption
              </h2>

              <p className="mt-1 text-xs text-muted">
                Top-K: {data.topK}
                {" · "}
                {data.date}
              </p>
            </div>
          </div>

          <span className="rounded-full bg-accent-soft px-3 py-1.5 text-xs text-accent-text">
            Budget:{" "}
            {data.tokenBudget.toLocaleString()} tokens
          </span>
        </div>

        <div className="h-[320px] w-full min-w-0">
          <ResponsiveContainer
            width="100%"
            height="100%"
          >
            <BarChart data={data.results}>
              <CartesianGrid
                stroke="var(--border)"
                strokeDasharray="3 3"
                vertical={false}
              />

              <XAxis
                dataKey="name"
                tick={{
                  fill: "var(--muted)",
                  fontSize: 10,
                }}
                axisLine={false}
                tickLine={false}
              />

              <YAxis
                tick={{
                  fill: "var(--muted)",
                  fontSize: 11,
                }}
                axisLine={false}
                tickLine={false}
                width={45}
              />

              <Tooltip
                contentStyle={tooltipStyle}
                cursor={{
                  fill: "var(--surface-hover)",
                }}
              />

              <ReferenceLine
                y={data.tokenBudget}
                stroke="#f59e0b"
                strokeDasharray="6 4"
                ifOverflow="extendDomain"
                label={{
                  value: "Token budget",
                  position: "insideTopRight",
                  fill: "#f59e0b",
                  fontSize: 11,
                }}
              />

              <Bar
                dataKey="avgTokens"
                name="Average tokens"
                radius={[5, 5, 0, 0]}
                maxBarSize={75}
              >
                {data.results.map((result) => (
                  <Cell
                    key={result.name}
                    fill={
                      result.avgTokens >
                      data.tokenBudget
                        ? "#f59e0b"
                        : "#8874ed"
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="rounded-xl border border-border bg-surface p-5 sm:p-6">
        <div className="mb-6 flex items-center gap-3">
          <ShieldCheck
            size={21}
            className="text-accent-text"
          />

          <div>
            <h2 className="text-base font-semibold">
              Evidence preservation
            </h2>

            <p className="mt-1 text-xs text-muted">
              Quality retained after optimization
            </p>
          </div>
        </div>

        <div className="h-[300px] w-full min-w-0">
          <ResponsiveContainer
            width="100%"
            height="100%"
          >
            <BarChart data={data.results}>
              <CartesianGrid
                stroke="var(--border)"
                strokeDasharray="3 3"
                vertical={false}
              />

              <XAxis
                dataKey="name"
                tick={{
                  fill: "var(--muted)",
                  fontSize: 10,
                }}
                axisLine={false}
                tickLine={false}
              />

              <YAxis
                domain={[0, 100]}
                unit="%"
                tick={{
                  fill: "var(--muted)",
                  fontSize: 11,
                }}
                axisLine={false}
                tickLine={false}
                width={45}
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
                  paddingTop: "12px",
                }}
              />

              <Bar
                dataKey="retention"
                name="Retention (%)"
                fill="#8874ed"
                radius={[4, 4, 0, 0]}
                maxBarSize={36}
              />

              <Bar
                dataKey="evidence"
                name="Evidence (%)"
                fill="#34d399"
                radius={[4, 4, 0, 0]}
                maxBarSize={36}
              />

              <Bar
                dataKey="coverage"
                name="Coverage (%)"
                fill="#38bdf8"
                radius={[4, 4, 0, 0]}
                maxBarSize={36}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="overflow-hidden rounded-xl border border-border bg-surface">
        <div className="p-5">
          <h2 className="text-base font-semibold">
            Context optimization results
          </h2>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[800px] text-left text-xs">
            <thead className="border-y border-border bg-background text-muted">
              <tr>
                {[
                  "Configuration",
                  "Avg tokens",
                  "Reduction",
                  "Retention",
                  "Evidence",
                  "Coverage",
                  "Violations",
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

                  <td className="px-4 py-4 font-mono">
                    {result.avgTokens.toFixed(2)}
                  </td>

                  {[
                    result.reduction,
                    result.retention,
                    result.evidence,
                    result.coverage,
                  ].map((value, index) => (
                    <td
                      key={index}
                      className="px-4 py-4 font-mono"
                    >
                      {value.toFixed(2)}%
                    </td>
                  ))}

                  <td
                    className={`px-4 py-4 font-mono ${
                      result.violations === 0
                        ? "text-emerald-500"
                        : "text-amber-500"
                    }`}
                  >
                    {result.violations}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}