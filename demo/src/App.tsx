import { useState } from "react";
import { results } from "./data";
import Overview from "./components/Overview";
import Experiment from "./components/Experiment";
import Checks from "./components/Checks";
import NextSteps from "./components/NextSteps";

const TABS = ["Overview", "Experiment", "Checks", "Next steps"] as const;
type Tab = (typeof TABS)[number];

export default function App() {
  const [tab, setTab] = useState<Tab>("Overview");

  return (
    <main>
      <header>
        <p className="eyebrow">FYP-I</p>
        <h1>{results.question}</h1>
        <p className="sub">{results.setup}</p>
        <nav aria-label="Sections">
          {TABS.map((t) => (
            <button
              key={t}
              type="button"
              className={t === tab ? "on" : ""}
              aria-current={t === tab ? "page" : undefined}
              onClick={() => setTab(t)}
            >
              {t}
            </button>
          ))}
        </nav>
      </header>

      {tab === "Overview" && <Overview />}
      {tab === "Experiment" && <Experiment />}
      {tab === "Checks" && <Checks />}
      {tab === "Next steps" && <NextSteps />}

      <footer>
        Numbers copied from {results.source}. If the results change, edit src/data/results.json.
      </footer>
    </main>
  );
}
