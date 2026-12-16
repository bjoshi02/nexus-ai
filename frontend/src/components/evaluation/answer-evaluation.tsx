"use client";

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
  FlaskConical,
  Info,
} from "lucide-react";

import type {
  EvaluationSnapshot,
} from "@/types/evaluation";

interface AnswerEvaluationProps {
  data: EvaluationSnapshot["answers"];
}

export function AnswerEvaluation({
  data,
}: AnswerEvaluationProps) {
  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-border bg-surface p-5 sm:p-6">
        <div className="mb-6 flex items-center gap-3">
          <FlaskConical
            size={21}
            className="text-accent-text"
          />

          <div>
            <h2 className="text-base font-semibold">
              End-to-end answer evaluation
            </h2>

            <p className="mt-1 text-xs text-muted">
              Recorded experiment · {data.date}
            </p>
          </div>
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
                  fontSize: 12,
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
                contentStyle={{
                  backgroundColor: "var(--surface)",
                  border: "1px solid var(--border)",
                  borderRadius: "10px",
                  color: "var(--foreground)",
                  fontSize: "12px",
                }}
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
                dataKey="correctness"
                name="Correctness (%)"
                fill="#8874ed"
                radius={[5, 5, 0, 0]}
                maxBarSize={65}
              />

              <Bar
                dataKey="comparisonScore"
                name="Comparison score (%)"
                fill="#38bdf8"
                radius={[5, 5, 0, 0]}
                maxBarSize={65}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="overflow-hidden rounded-xl border border-border bg-surface">
        <div className="p-5">
          <h2 className="text-base font-semibold">
            Experiment results
          </h2>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[450px] text-left text-xs">
            <thead className="border-y border-border bg-background text-muted">
              <tr>
                <th className="px-5 py-3 font-medium">
                  Configuration
                </th>

                <th className="px-5 py-3 font-medium">
                  Correctness
                </th>

                <th className="px-5 py-3 font-medium">
                  Comparison score
                </th>
              </tr>
            </thead>

            <tbody>
              {data.results.map((result) => (
                <tr
                  key={result.name}
                  className="border-b border-border last:border-b-0"
                >
                  <td className="px-5 py-4 font-medium">
                    {result.name}
                  </td>

                  <td className="px-5 py-4 font-mono">
                    {result.correctness.toFixed(2)}%
                  </td>

                  <td className="px-5 py-4 font-mono">
                    {result.comparisonScore.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-xl border border-border bg-surface p-5">
        <div className="flex items-start gap-3">
          <Info
            size={20}
            className="mt-0.5 shrink-0 text-accent-text"
          />

          <div>
            <h3 className="text-sm font-semibold">
              Evaluation limitations
            </h3>

            <p className="mt-2 text-xs leading-relaxed text-muted">
              These are experimental evaluation
              results, not guaranteed production
              accuracy. LLM-based judging may
              introduce variability and bias.
              Additional deterministic checks,
              larger datasets and repeated
              experiments are required before
              drawing strong conclusions.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}