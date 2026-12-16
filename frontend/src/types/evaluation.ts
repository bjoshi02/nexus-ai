export interface RetrievalMetric {
  name: string;
  precision: number | null;
  recall: number | null;
  mrr: number | null;
  ndcg: number | null;
  avgLatencyMs: number | null;
  p50LatencyMs: number | null;
  p95LatencyMs: number | null;
}

export interface ContextMetric {
  name: string;
  avgTokens: number;
  reduction: number;
  retention: number;
  evidence: number;
  coverage: number;
  violations: number;
}

export interface AnswerMetric {
  name: string;
  correctness: number;
  comparisonScore: number;
}

export interface EvaluationSnapshot {
  schemaVersion: 1;
  name: string;
  retrieval: {
    date: string;
    indexedChunks: number;
    results: RetrievalMetric[];
  };
  context: {
    date: string;
    topK: number;
    tokenBudget: number;
    results: ContextMetric[];
  };
  answers: {
    date: string;
    results: AnswerMetric[];
  };
}