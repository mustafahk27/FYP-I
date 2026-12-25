import type { Student } from "../types";
import { fmt, kindColor, pick, type Mode } from "../lib";

interface Props {
  students: Student[];
  mode: Mode;
}

export default function AccuracyBars({ students, mode }: Props) {
  return (
    <div className="bars">
      {students.map((s) => {
        const v = pick(s.seeds, s.mean, mode);
        return (
          <div className="row" key={s.id}>
            <div className="lab">
              {s.label}
              <small>{s.note}</small>
            </div>
            <div
              className="track"
              role="img"
              aria-label={`${s.label}: ${fmt(v)} percent`}
            >
              <div
                className="fill"
                style={{ width: `${v}%`, background: kindColor(s.kind) }}
              />
              {mode === "mean" &&
                s.seeds.map((x, i) => (
                  <span key={i} className="seed" style={{ left: `${x}%` }} />
                ))}
            </div>
            <div className="num">{fmt(v)}</div>
          </div>
        );
      })}
    </div>
  );
}
