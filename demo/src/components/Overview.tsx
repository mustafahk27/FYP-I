import { useState } from "react";
import { results } from "../data";
import { fmt, pick, type Mode } from "../lib";
import SeedSwitch from "./SeedSwitch";
import AccuracyBars from "./AccuracyBars";
import ForestPlot from "./ForestPlot";

function readout(mode: Mode): string {
  const ba = results.comparisons[0];
  if (mode === "mean") {
    return "B vs A is negative in all 3 seeds and its 95% range includes zero: the protected draft adds nothing beyond the helper alone.";
  }
  const d = pick(ba.seeds, ba.mean, mode);
  const dir = d < 0 ? "below" : "above";
  return `Seed ${mode} alone: B is ${fmt(Math.abs(d), 1)} points ${dir} A.`;
}

export default function Overview() {
  const [mode, setMode] = useState<Mode>("mean");

  return (
    <>
      <p className="verdict">{results.verdict}</p>

      <section>
        <div className="head">
          <h2>Accuracy (%)</h2>
          <SeedSwitch value={mode} onChange={setMode} />
        </div>
        <AccuracyBars students={results.students} mode={mode} />
        {mode === "mean" && (
          <p className="legend">
            <span className="dot" /> one dot per seed. Bars start at 0.
          </p>
        )}
      </section>

      <section>
        <div className="head">
          <h2>
            Difference in points
            <span className="muted">
              {mode === "mean"
                ? " (mean of 3 seeds, line is the 95% range)"
                : ` (seed ${mode} only)`}
            </span>
          </h2>
        </div>
        <ForestPlot comparisons={results.comparisons} mode={mode} />
        <p className="read" aria-live="polite" aria-atomic="true">
          {readout(mode)}
        </p>
      </section>

      <section>
        <h2>Comparisons in detail</h2>
        <table>
          <thead>
            <tr>
              <th>Comparison</th>
              <th className="num">Seed 0</th>
              <th className="num">Seed 1</th>
              <th className="num">Seed 2</th>
              <th className="num">Mean</th>
              <th className="num">95% range</th>
            </tr>
          </thead>
          <tbody>
            {results.comparisons.map((c) => (
              <tr key={c.name}>
                <td>
                  {c.name}
                  <small>{c.role}</small>
                </td>
                {c.seeds.map((s, i) => (
                  <td className="num" key={i}>
                    {fmt(s, 2, true)}
                  </td>
                ))}
                <td className="num">{fmt(c.mean, 2, true)}</td>
                <td className="num">
                  {fmt(c.ci[0], 2, true)} to {fmt(c.ci[1], 2, true)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
