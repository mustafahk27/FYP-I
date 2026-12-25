import type { Kind, Triple } from "./types";

export type Mode = "mean" | 0 | 1 | 2;

export const MODES: { value: Mode; label: string }[] = [
  { value: "mean", label: "Mean" },
  { value: 0, label: "Seed 0" },
  { value: 1, label: "Seed 1" },
  { value: 2, label: "Seed 2" },
];

export function pick(seeds: Triple, mean: number, mode: Mode): number {
  return mode === "mean" ? mean : seeds[mode];
}

export function fmt(n: number, digits = 2, signed = false): string {
  const s = Math.abs(n).toFixed(digits);
  if (!signed) return s;
  return (n < 0 ? "\u2212" : "+") + s;
}

export function kindColor(kind: Kind): string {
  if (kind === "raw") return "var(--raw)";
  if (kind === "helper") return "var(--helper)";
  return "var(--base)";
}
