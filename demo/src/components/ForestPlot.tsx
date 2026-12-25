import type { Comparison } from "../types";
import { fmt, pick, type Mode } from "../lib";

interface Props {
  comparisons: Comparison[];
  mode: Mode;
}

const LO = -14;
const HI = 26;
const X0 = 170;
const X1 = 640;
const ROW = 38;
const TOP = 28;
const TICKS = [-10, 0, 10, 20];

const x = (v: number) => X0 + ((v - LO) / (HI - LO)) * (X1 - X0);

export default function ForestPlot({ comparisons, mode }: Props) {
  const height = TOP + comparisons.length * ROW + 28;
  const label = comparisons
    .map((c) => `${c.name} ${fmt(pick(c.seeds, c.mean, mode), 1, true)}`)
    .join(", ");

  return (
    <svg
      className="forest"
      viewBox={`0 0 680 ${height}`}
      role="img"
      aria-label={`Differences in accuracy points: ${label}`}
    >
      {TICKS.map((t) => (
        <g key={t}>
          <line className="grid" x1={x(t)} x2={x(t)} y1={12} y2={height - 28} />
          <text className="tick" x={x(t)} y={height - 8} textAnchor="middle">
            {t > 0 ? `+${t}` : t}
          </text>
        </g>
      ))}
      <line className="zero" x1={x(0)} x2={x(0)} y1={12} y2={height - 28} />
      {comparisons.map((c, i) => {
        const y = TOP + i * ROW;
        const v = pick(c.seeds, c.mean, mode);
        const right = mode === "mean" ? Math.max(x(v), x(c.ci[1])) : x(v);
        return (
          <g key={c.name}>
            <text className="name" x={0} y={y + 4}>
              {c.name}
            </text>
            {mode === "mean" && (
              <line
                className="ci"
                x1={x(c.ci[0])}
                x2={x(c.ci[1])}
                y1={y}
                y2={y}
              />
            )}
            <circle className="pt" cx={x(v)} cy={y} r={5} />
            <text className="val" x={right + 10} y={y + 4}>
              {fmt(v, 1, true)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
