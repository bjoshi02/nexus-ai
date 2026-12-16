import type {
  EvaluationSnapshot,
} from "@/types/evaluation";

export const defaultEvaluation: EvaluationSnapshot = {
  schemaVersion: 1,

  name: "NexusAI — Week 3 benchmark snapshot",

  retrieval: {
    date: "2026-12-11",
    indexedChunks: 45,

    results: [
      {
        name: "Dense",
        precision: 0.5467,
        recall: 0.8378,
        mrr: 0.8722,
        ndcg: 0.8198,
        avgLatencyMs: 23.51,
        p50LatencyMs: 22.98,
        p95LatencyMs: 26.37,
      },
      {
        name: "Sparse",
        precision: 0.5133,
        recall: 0.7989,
        mrr: 0.8678,
        ndcg: 0.8025,
        avgLatencyMs: 2.45,
        p50LatencyMs: 2.31,
        p95LatencyMs: 3.20,
      },
      {
        name: "Hybrid",
        precision: 0.5200,
        recall: 0.8044,
        mrr: 0.9111,
        ndcg: 0.8400,
        avgLatencyMs: 22.51,
        p50LatencyMs: 21.41,
        p95LatencyMs: 23.84,
      },
      {
        name: "Reranked",
        precision: 0.5600,
        recall: 0.8544,
        mrr: 0.9000,
        ndcg: 0.8711,
        avgLatencyMs: 222.76,
        p50LatencyMs: 221.16,
        p95LatencyMs: 249.13,
      },
      {
        name: "Rewritten",
        precision: 0.5933,
        recall: 0.9222,
        mrr: null,
        ndcg: null,
        avgLatencyMs: null,
        p50LatencyMs: null,
        p95LatencyMs: null,
      },
    ],
  },

  context: {
    date: "2026-12-14",
    topK: 10,
    tokenBudget: 2048,

    results: [
      {
        name: "Baseline",
        avgTokens: 3359.78,
        reduction: 0,
        retention: 100,
        evidence: 100,
        coverage: 93.33,
        violations: 45,
      },
      {
        name: "Deduplicated",
        avgTokens: 3359.78,
        reduction: 0,
        retention: 100,
        evidence: 100,
        coverage: 93.33,
        violations: 45,
      },
      {
        name: "Budgeted",
        avgTokens: 1877.93,
        reduction: 44.11,
        retention: 58.67,
        evidence: 89.33,
        coverage: 87.78,
        violations: 0,
      },
      {
        name: "Compressed",
        avgTokens: 1276.60,
        reduction: 62,
        retention: 96.67,
        evidence: 100,
        coverage: 93.33,
        violations: 0,
      },
    ],
  },

  answers: {
    date: "2026-12-16",

    results: [
      {
        name: "Baseline",
        correctness: 96,
        comparisonScore: 80,
      },
      {
        name: "Decomposed",
        correctness: 93,
        comparisonScore: 75,
      },
    ],
  },
};

function isRecord(
  value: unknown,
): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  );
}

function isNumber(
  value: unknown,
  min = 0,
  max = Infinity,
): value is number {
  return (
    typeof value === "number" &&
    Number.isFinite(value) &&
    value >= min &&
    value <= max
  );
}

function isNullableNumber(
  value: unknown,
  max = Infinity,
) {
  return value === null || isNumber(value, 0, max);
}

function isNamedRecord(
  value: unknown,
): value is Record<string, unknown> {
  return (
    isRecord(value) &&
    typeof value.name === "string" &&
    value.name.trim().length > 0
  );
}

function hasUniqueNames(
  values: Record<string, unknown>[],
) {
  return (
    new Set(values.map((value) => value.name))
      .size === values.length
  );
}

export function isEvaluationSnapshot(
  value: unknown,
): value is EvaluationSnapshot {
  if (!isNamedRecord(value)) return false;

  if (value.schemaVersion !== 1) return false;

  const { retrieval, context, answers } = value;

  if (
    !isRecord(retrieval) ||
    !isRecord(context) ||
    !isRecord(answers)
  ) {
    return false;
  }

  if (
    typeof retrieval.date !== "string" ||
    typeof context.date !== "string" ||
    typeof answers.date !== "string"
  ) {
    return false;
  }

  if (
    !isNumber(retrieval.indexedChunks) ||
    !Number.isInteger(retrieval.indexedChunks) ||
    !isNumber(context.topK, 1) ||
    !Number.isInteger(context.topK) ||
    !isNumber(context.tokenBudget, 1) ||
    !Number.isInteger(context.tokenBudget)
  ) {
    return false;
  }

  if (
    !Array.isArray(retrieval.results) ||
    !Array.isArray(context.results) ||
    !Array.isArray(answers.results)
  ) {
    return false;
  }

  if (
    !retrieval.results.length ||
    !context.results.length ||
    !answers.results.length
  ) {
    return false;
  }

  const validRetrieval = retrieval.results.every(
    (result: unknown) =>
      isNamedRecord(result) &&
      isNullableNumber(result.precision, 1) &&
      isNullableNumber(result.recall, 1) &&
      isNullableNumber(result.mrr, 1) &&
      isNullableNumber(result.ndcg, 1) &&
      isNullableNumber(result.avgLatencyMs) &&
      isNullableNumber(result.p50LatencyMs) &&
      isNullableNumber(result.p95LatencyMs),
  );

  const validContext = context.results.every(
    (result: unknown) =>
      isNamedRecord(result) &&
      isNumber(result.avgTokens) &&
      isNumber(result.reduction, -Infinity, 100) &&
      isNumber(result.retention, 0, 100) &&
      isNumber(result.evidence, 0, 100) &&
      isNumber(result.coverage, 0, 100) &&
      isNumber(result.violations) &&
      Number.isInteger(result.violations),
  );

  const validAnswers = answers.results.every(
    (result: unknown) =>
      isNamedRecord(result) &&
      isNumber(result.correctness, 0, 100) &&
      isNumber(result.comparisonScore, 0, 100),
  );

  return (
    validRetrieval &&
    validContext &&
    validAnswers &&
    hasUniqueNames(retrieval.results) &&
    hasUniqueNames(context.results) &&
    hasUniqueNames(answers.results)
  );
}