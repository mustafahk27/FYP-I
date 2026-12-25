import { results } from "../data";

export default function Checks() {
  return (
    <>
      <section>
        <h2>What the helper wrote</h2>
        <table>
          <thead>
            <tr>
              <th>Check</th>
              <th className="num">A</th>
              <th className="num">B</th>
              <th className="num">C</th>
            </tr>
          </thead>
          <tbody>
            {results.checks.map((c) => (
              <tr key={c.label}>
                <td>{c.label}</td>
                <td className="num">{c.A}</td>
                <td className="num">{c.B}</td>
                <td className="num">{c.C}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="prose small">
          The helper read both drafts (B and C overlap the teacher's wording far more than A) and copied none of BLADE-R's hidden characters.
        </p>
      </section>

      <section>
        <h2>Why there is no effect</h2>
        <ul>
          {results.whyNoEffect.map((t) => (
            <li key={t}>{t}</li>
          ))}
        </ul>
      </section>

      <section>
        <h2>Read with care</h2>
        <ul>
          {results.limits.map((t) => (
            <li key={t}>{t}</li>
          ))}
        </ul>
      </section>
    </>
  );
}
