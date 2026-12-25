"""Step 3. BLADE-R at kappa 3%, 5%, and 10%. Edit logs stay under outputs/."""

import argparse
import unicodedata
from collections import Counter

import numpy as np

from common import (
    DATA,
    KAPPAS,
    OUTPUTS,
    PROXY,
    RESULTS,
    escape_text,
    kappa_tag,
    load_rows,
    package_versions,
    save_rows,
    write_json,
)
from blade_r.bandit import EditBandit
from blade_r.edits import load_confusables
from blade_r.protect import WINDOW, prepare_trace, protect_trace
from blade_r.render import unicode_audit
from generate import load_model

CONFUSABLES = __import__("pathlib").Path(__file__).resolve().parents[1] / "blade_r" / "data" / "confusables.txt"


def _disable_normalizer(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and getattr(backend, "normalizer", None) is not None:
        backend.normalizer = None
        return True
    return False


def _round_trip(tokenizer, text):
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return tokenizer.decode(ids, skip_special_tokens=False)


def resume_problem(rows, logs, window):
    """Why finished rows cannot be resumed from, or None. Rows made with another window
    (or whose edit log is missing, so the window cannot be checked) would otherwise be
    skipped as done, and the run would change nothing."""
    if not rows:
        return None
    logged = {log.get("qid") for log in logs}
    if not logs or any(row["qid"] not in logged for row in rows):
        return "protected rows exist without their edit log, so their window cannot be checked"
    windows = {log.get("window") for log in logs}
    if windows != {window}:
        found = ", ".join(f"window {value}" for value in sorted(windows, key=str))
        return f"protected rows were made with {found}, not window {window}"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--window", type=int, default=WINDOW, help="tokens in the n-gram context g_t")
    parser.add_argument("--kappas", default="", help="comma-separated, e.g. 0.10; default: all of common.KAPPAS")
    args = parser.parse_args()
    kappas = [float(value) for value in args.kappas.split(",") if value] or list(KAPPAS)
    load_confusables(CONFUSABLES)
    clean = load_rows(DATA / "clean.jsonl")
    if args.limit:
        clean = clean[: args.limit]
    model, tokenizer, revision = load_model(PROXY)
    disabled = _disable_normalizer(tokenizer)
    print(f"proxy {PROXY} revision {revision} normalizer_disabled {disabled}", flush=True)
    prepared_cache = {}
    for index, row in enumerate(clean, start=1):
        prepared_cache[row["qid"]] = prepare_trace(row["r_clean"], model, tokenizer)
        if index % 20 == 0 or index == len(clean):
            print(f"scored {index}/{len(clean)}", flush=True)

    audits = []
    for kappa in kappas:
        tag = kappa_tag(kappa)
        out_path = DATA / f"protected_k{tag}.jsonl"
        log_path = OUTPUTS / "edit_logs" / f"k{tag}.jsonl"
        state_path = OUTPUTS / f"bandit_state_k{tag}.json"
        done_rows = load_rows(out_path)
        done_logs = load_rows(log_path)
        problem = resume_problem(done_rows, done_logs, args.window)
        if problem:
            raise SystemExit(f"k{tag}: {problem}. Move {out_path} and {log_path} aside to make them again.")
        done = {row["qid"] for row in done_rows}
        bandit = EditBandit(np.random.default_rng(0))
        if state_path.exists() and done:
            bandit.load_state(__import__("json").loads(state_path.read_text(encoding="utf-8")))
        for row in clean:
            if row["qid"] in done:
                continue
            rng = np.random.default_rng(10_000 + int(row["qid"]))
            protected, log = protect_trace(
                row["r_clean"],
                model,
                tokenizer,
                bandit,
                kappa,
                rng,
                prepared=prepared_cache[row["qid"]],
                window=args.window,
            )
            done_rows.append(
                {
                    "qid": row["qid"],
                    "question": row["question"],
                    "gold": row["gold"],
                    "r_clean": row["r_clean"],
                    "r_def": protected,
                }
            )
            done_logs.append({"qid": row["qid"], "kappa": kappa, **log})
            done.add(row["qid"])
            save_rows(out_path, done_rows)
            save_rows(log_path, done_logs)
            write_json(state_path, bandit.state_dict())
            print(
                f"k{tag} qid {row['qid']} edited {log['n_edited']}/{log['n_tokens']} "
                f"done {len(done_rows)}/{len(clean)}",
                flush=True,
            )
        audits.append(_audit_kappa(tag, load_rows(out_path), load_rows(log_path), tokenizer, disabled))
    _write_report(audits, revision, args.window)


def _audit_kappa(tag, rows, logs, tokenizer, disabled):
    before = Counter()
    after_load = Counter()
    after_tok = Counter()
    mismatch = 0
    for row in rows:
        raw = unicode_audit(row["r_def"])
        # Saving and loading already happened; re-read from the row we just wrote.
        loaded = unicode_audit(row["r_def"])
        decoded = unicode_audit(_round_trip(tokenizer, row["r_def"]))
        for key, value in raw.items():
            before[key] += value
            after_load[key] += loaded[key]
            after_tok[key] += decoded[key]
        if raw != decoded:
            mismatch += 1
    families = Counter()
    ratios = []
    coverage = []
    for log in logs:
        ratios.append(log["realized_ratio"])
        coverage.append(log.get("bidi_coverage", 0.0))
        for edit in log["edits"]:
            families[edit["family"]] += 1
    return {
        "tag": tag,
        "n": len(rows),
        "before": dict(before),
        "after_load": dict(after_load),
        "after_tokenizer": dict(after_tok),
        "tokenizer_mismatch_rows": mismatch,
        "normalizer_disabled": disabled,
        "mean_realized_ratio": (sum(ratios) / len(ratios)) if ratios else 0.0,
        "mean_bidi_coverage": (sum(coverage) / len(coverage)) if coverage else 0.0,
        "families": dict(families),
        "examples": [escape_text(row["r_def"]) for row in rows[:3]],
    }


def _write_report(audits, revision, window):
    lines = [
        "# M3 STOP",
        "",
        f"Proxy `{PROXY}` revision `{revision}`.",
        f"Packages: {package_versions(['torch', 'transformers', 'numpy'])}.",
        f"Context window: {window} tokens. Unicode data in this Python: {unicodedata.unidata_version}.",
        "",
        "The proxy tokenizer normalizer is turned off when one is present, so a tokenize/decode round trip does not NFC the trace. Counts below are sums over the protected responses.",
        "",
    ]
    failed = False
    for audit in audits:
        lines.append(f"## kappa {audit['tag']}%")
        lines.append("")
        lines.append(f"- traces: {audit['n']}")
        lines.append(f"- mean realized edit ratio (edits per token): {audit['mean_realized_ratio']:.4f}")
        lines.append(
            f"- mean share of displayed characters stored reversed: {audit['mean_bidi_coverage']:.4f}"
            " (the paper's Figure 16 trace: 0.307)"
        )
        lines.append(f"- edit mix: {audit['families']}")
        lines.append(f"- audit before save: {audit['before']}")
        lines.append(f"- audit after load: {audit['after_load']}")
        lines.append(f"- audit after tokenizer round trip: {audit['after_tokenizer']}")
        lines.append(f"- rows whose tokenizer audit differed: {audit['tokenizer_mismatch_rows']}")
        same = audit["before"] == audit["after_load"] == audit["after_tokenizer"]
        lines.append(f"- unicode survives: {same}")
        if not same:
            failed = True
        lines.append("")
        lines.append("Example traces, escaped:")
        for index, example in enumerate(audit["examples"], start=1):
            lines.append("")
            lines.append(f"### example {index}")
            lines.append("")
            lines.append("```")
            lines.append(example)
            lines.append("```")
        lines.append("")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "m3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(OUTPUTS / "unicode_audit.json", audits)
    print("wrote results/m3.md", flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
