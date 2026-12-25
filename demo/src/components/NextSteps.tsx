import { results } from "../data";

export default function NextSteps() {
  return (
    <section>
      <h2>What would make the experiment able to see an effect</h2>
      <ol className="steps">
        {results.nextSteps.map((s) => (
          <li key={s.title}>
            <p className="title">{s.title}</p>
            <p className="prose">{s.detail}</p>
            <p className="cost">{s.cost}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
