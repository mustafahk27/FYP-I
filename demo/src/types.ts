export type Kind = "base" | "raw" | "helper";
export type Triple = [number, number, number];

export interface Student {
  id: string;
  label: string;
  note: string;
  trainsOn: string;
  kind: Kind;
  seeds: Triple;
  mean: number;
}

export interface Comparison {
  name: string;
  role: string;
  reads: string;
  seeds: Triple;
  mean: number;
  ci: [number, number];
}

export interface ModelRow {
  role: string;
  model: string;
  job: string;
}

export interface CheckRow {
  label: string;
  A: string;
  B: string;
  C: string;
}

export interface Phase1Row {
  label: string;
  value: number;
  chosen?: boolean;
}

export interface NextStep {
  title: string;
  detail: string;
  cost: string;
}

export interface Results {
  source: string;
  setup: string;
  verdict: string;
  question: string;
  hypothesis: string;
  pipeline: string[];
  models: ModelRow[];
  students: Student[];
  comparisons: Comparison[];
  phase1: { title: string; rows: Phase1Row[] };
  checks: CheckRow[];
  whyNoEffect: string[];
  limits: string[];
  nextSteps: NextStep[];
}
