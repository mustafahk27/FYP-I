import { MODES, type Mode } from "../lib";

interface Props {
  value: Mode;
  onChange: (m: Mode) => void;
}

export default function SeedSwitch({ value, onChange }: Props) {
  return (
    <div className="seg" role="group" aria-label="Show mean or a single seed">
      {MODES.map((m) => (
        <button
          key={String(m.value)}
          type="button"
          aria-pressed={value === m.value}
          className={value === m.value ? "on" : ""}
          onClick={() => onChange(m.value)}
        >
          {m.label}
        </button>
      ))}
    </div>
  );
}
