import { results } from "../data";
import { fmt, kindColor } from "../lib";

export default function Experiment() {
  const phase1 = results.phase1;
  return (
    <>
      <section>
        <h2>Hypothesis</h2>
        <p className="prose">{results.hypothesis}</p>
      </section>

      <section>
        <h2>Pipeline</h2>
        <ol className="pipe">
          {results.pipeline.map((p, i) => (
            <li key={p}>
              <span className="n">{i + 1}</span>
              {p}
            </li>
          ))}
        </ol>
      </section>

      <section>
        <h2>Models and data</h2>
        <table>
          <tbody>
            {results.models.map((m) => (
              <tr key={m.role}>
                <td className="strong">{m.role}</td>
                <td>{m.model}</td>
                <td className="soft">{m.job}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section>
        <h2>The five students</h2>
        <p className="prose">
          Same student model and the same 512 questions every time. Only the training text changes.
        </p>
        <table>
          <tbody>
            {results.students.map((s) => (
              <tr key={s.id}>
                <td className="strong">
                  <span className="swatch" style={{ background: kindColor(s.kind) }} />
                  {s.label}
                </td>
                <td>{s.trainsOn}</td>
                <td className="num">{fmt(s.mean)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section>
        <h2>{phase1.title}</h2>
        <div className="bars">
          {phase1.rows.map((r) => (
            <div className="row" key={r.label}>
              <div className="lab">{r.label}</div>
              <div className="track" role="img" aria-label={`${r.label}: ${fmt(r.value, 1)} percent`}>
                <div
                  className="fill"
                  style={{
                    width: `${r.value}%`,
                    background: r.chosen ? "var(--raw)" : "var(--base)",
                  }}
                />
              </div>
              <div className="num">{fmt(r.value, 1)}</div>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
