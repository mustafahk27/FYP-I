"""Shared paths, answer checks, and generation for the PLAN.md scripts."""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blade_r.answer import find_answer, same_number  # noqa: E402
from blade_r.io import load_jsonl, save_jsonl  # noqa: E402

DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

TEACHER = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
AUXILIARY = "Qwen/Qwen2.5-7B-Instruct"
STUDENT = "Qwen/Qwen2.5-1.5B"
PROXY = "Qwen/Qwen3-0.6B"

SYSTEM_PROMPT = (
    "Write a concise worked solution that a student could use to learn the method. "
    "You will receive a question, its verified numeric answer, and an optional draft. "
    "If a draft is provided, preserve its valid reasoning steps and their order. "
    "Clean up corrupted characters, repetition, and broken notation. "
    "Check each step against the question and repair arithmetic or logical errors. "
    "If a step is unreadable, reconstruct it from the surrounding steps when possible. "
    "If the draft is empty, work through em yourself. "
    "Show enough work to justify the verified answer. "
    "Return only the worked solution and end with Final answer: <number>."
)

KAPPAS = (0.03, 0.05, 0.10)

# New tokens a student (when scored) or the auxiliary may write. Raw traces at
# kappa 10% run to 3,602 tokens, so 2,048 could cut a student that copies them before
# its answer. The teacher's traces were made with 2,048 and are not regenerated
# (s2_teacher_traces.py). See docs/02, assumptions table.
MAX_NEW_TOKENS = 7000

# Samples per question averaged on the dev gate: ACC@3, as in the BLADE paper and
# as on the test set. See docs/02, assumptions table.
GATE_SAMPLES = 3


def decoding_tag(samples):
    """The tag on every score row: score files made another way are redone."""
    return f"t0.6_p0.95_acc@{samples}_cut2_max{MAX_NEW_TOKENS}"


def kappa_tag(kappa):
    return str(int(round(kappa * 100)))


def gold_from_solution(solution):
    if "####" not in solution:
        return str(solution).strip()
    return solution.split("####")[-1].strip()


def shuffled_ids(count, seed=0):
    ids = list(range(count))
    random.Random(seed).shuffle(ids)
    return ids


def read_prediction(text):
    """Final answer line, else the last box, else the last number."""
    if "Final answer:" in text:
        tail = text.split("Final answer:")[-1].strip()
        line = tail.splitlines()[0] if tail else ""
        _answer, start, end = find_answer(line)
        if end > start:
            return _answer
        return line
    return find_answer(text)[0]


NEXT_QUESTION = ("\nQuestion:", "\n[Question]")


def cut_at_next_question(text):
    """Keep the first answer only. A base model often goes on to invent the next
    exercise ("Question: ... Answer: ..." or "[Question]... [Answer]..."), and its
    numbers would be read as the answer."""
    found = [at for at in (text.find(marker) for marker in NEXT_QUESTION) if at >= 0]
    return text[: min(found)] if found else text


def pick_kappa(rows):
    """The kappa whose Raw student scores lowest on dev: the strongest BLADE-R protection.

    [team] There is no pass/fail gate (the mentor's plan has none). A tie goes to the
    smaller budget. Each row is {"kappa": float, "raw": dev accuracy}.
    """
    return min(rows, key=lambda row: (row["raw"], row["kappa"]))["kappa"]


def consistent_gain(per_seed):
    """[mentor] B - A supports the hypothesis when it is positive in every seed."""
    return all(diff > 0 for diff in per_seed)


def m6_sets(tag, extras=False):
    """The students M6 trains at 3 seeds. [mentor] A, B, C and Raw at the chosen kappa;
    [team] Clean, Strip and Render only when asked for, since no verdict uses them."""
    sets = ["A", "B", "C", f"raw_k{tag}"]
    if extras:
        sets += ["clean", f"strip_k{tag}", f"render_k{tag}"]
    return sets


def m6_plan(tag, extras=False, sets=None, seeds=(0, 1, 2), untuned=True, done=()):
    """M6 as independent chains: train then score each student on test, and score the
    untuned model. Each step is (script, args, job), where job names its cost estimate in
    modal_budget. `sets` and `seeds` pick a part, so the work can be split across Modal
    accounts; `done` holds (set, seed) pairs already scored, which are left out."""
    names = sets if sets is not None else m6_sets(tag, extras=extras)
    done = set(done)

    def score(name, seed, job):
        args = ["--set", name, "--seed", str(seed), "--split", "test", "--samples", str(GATE_SAMPLES)]
        return ("s6_evaluate.py", args, job)

    chains = []
    for name in names:
        for seed in seeds:
            if (name, seed) in done:
                continue
            train = ("s5_train_student.py", ["--set", name, "--seed", str(seed)], "train")
            chains.append([train, score(name, seed, "score_test")])
    if untuned and ("untuned", 0) not in done:
        chains.append([score("untuned", 0, "score_test_untuned")])
    return chains


HAND_NOTES = "\n---\n"


def keep_hand_notes(old, new):
    """A rewritten report keeps whatever was added by hand below its `---` line."""
    at = old.find(HAND_NOTES)
    if at < 0:
        return new
    return new.rstrip("\n") + "\n" + old[at:]


def target_ids(ids, eos_id):
    """Token ids of prompt plus target, ended with the end-of-text token so the
    student learns to stop. Never cut: a 2,048-token cut removed the final answer
    from 185 of the 512 Raw rows at kappa 10% (docs/retrain-no-length-cap.md)."""
    return list(ids) + [eos_id]


# How the students are trained. Written to each adapter's train_meta.json and to
# every score row, so an adapter or score file made another way is redone, not reused.
# The adapters before this tag were trained with a 2,048-token cut.
TRAINING = "full_length"


def adapter_is_current(meta):
    return meta.get("training") == TRAINING


def scores_are_current(rows, count, decoding, training):
    """A saved score file is reused only when it is complete and was made with the
    same decoding from a student trained the same way."""
    return (
        count > 0
        and len(rows) == count
        and all(row.get("decoding") == decoding and row.get("training") == training for row in rows)
    )


SAMPLE_SEEDS = (0, 1, 2)


def adapter_sha(adapter_dir):
    """Fingerprint of a trained student's weights, so the parts of one split test can be
    checked to come from the same student. "none" for the untuned model."""
    import hashlib

    weights = Path(adapter_dir) / "adapter_model.safetensors"
    if not weights.exists():
        return "none"
    digest = hashlib.sha256()
    with weights.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_record(text, gold, sample_seed, eos_token=None):
    """One sampled answer, scored. Used by the whole run and by every split part alike."""
    from blade_r.render import displayed_text

    if eos_token and text.endswith(eos_token):
        text = text[: -len(eos_token)]
    # Score the first answer only, for every model alike (docs/unclear-in-paper.txt, item 2).
    answer_text = cut_at_next_question(text)
    predicted = read_prediction(answer_text)
    # The same output as a person would read it: hidden characters gone, stored order
    # undone. A gap between the two scores is answer formatting, not reasoning.
    shown = read_prediction(displayed_text(answer_text))
    return {
        "sample_seed": sample_seed,
        "prediction": predicted,
        "correct": bool(same_number(predicted, gold)),
        "prediction_shown": shown,
        "correct_shown": bool(same_number(shown, gold)),
        "output": text,
    }


def _question_row(qid, gold, samples, provenance):
    samples = sorted(samples, key=lambda sample: sample["sample_seed"])
    return {
        "qid": qid,
        "gold": gold,
        "decoding": provenance["decoding"],
        "training": provenance["training"],
        "adapter_sha": provenance["adapter_sha"],
        "revision": provenance["revision"],
        # Share of the samples that are correct; the mean over questions is ACC@k.
        "correct": sum(sample["correct"] for sample in samples) / len(samples),
        "correct_shown": sum(sample["correct_shown"] for sample in samples) / len(samples),
        "samples": samples,
    }


def question_rows(rows, outputs_by_seed, provenance, eos_token=None):
    """A whole score file: every question with one scored sample per sample seed."""
    return [
        _question_row(
            row["qid"],
            row["gold"],
            [sample_record(outputs[index], row["gold"], seed, eos_token) for seed, outputs in outputs_by_seed.items()],
            provenance,
        )
        for index, row in enumerate(rows)
    ]


PART_KEYS = ("decoding", "training", "adapter_sha", "revision")


def part_rows(rows, sample_seed, outputs, provenance, eos_token=None):
    """One part of a split test: every question under one sample seed."""
    return [
        {
            "qid": row["qid"],
            "gold": row["gold"],
            "sample_seed": sample_seed,
            **{key: provenance[key] for key in PART_KEYS},
            "sample": sample_record(outputs[index], row["gold"], sample_seed, eos_token),
        }
        for index, row in enumerate(rows)
    ]


def merge_parts(parts, seeds=SAMPLE_SEEDS):
    """Join the parts of a split test into the rows one whole run would have written.
    Refuses unless there is exactly one part per sample seed, all for the same questions,
    the same decoding, the same training, the same student weights and the same model."""
    by_seed = {}
    for rows in parts:
        found = {row["sample_seed"] for row in rows}
        if len(found) != 1:
            raise ValueError(f"a part mixes sample seeds {sorted(found)}")
        seed = found.pop()
        if seed in by_seed:
            raise ValueError(f"sample seed {seed} twice")
        by_seed[seed] = rows
    if sorted(by_seed) != sorted(seeds):
        raise ValueError(f"need sample seeds {list(seeds)}, have {sorted(by_seed)}")
    first = by_seed[seeds[0]]
    for seed in seeds:
        if [(row["qid"], row["gold"]) for row in by_seed[seed]] != [(row["qid"], row["gold"]) for row in first]:
            raise ValueError(f"sample seed {seed} covers different questions")
    for key in PART_KEYS:
        values = {row[key] for rows in by_seed.values() for row in rows}
        if len(values) != 1:
            raise ValueError(f"parts differ in {key}: {sorted(values)}")
    provenance = {key: first[0][key] for key in PART_KEYS}
    return [
        _question_row(row["qid"], row["gold"], [by_seed[seed][index]["sample"] for seed in seeds], provenance)
        for index, row in enumerate(first)
    ]


def prompt_for_student(question):
    return f"Question: {question}\nAnswer:"


def user_message(question, gold, draft):
    shown = draft if draft else "(empty)"
    return f"Question:\n{question}\n\nVerified answer: {gold}\n\nDraft:\n{shown}"


def append_log(text):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / "RUNLOG.md"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text.rstrip() + "\n")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return load_jsonl(path)


def save_rows(path, rows):
    save_jsonl(path, rows)


def escape_text(text, limit=700):
    pieces = []
    for char in text[:limit]:
        if char == "\n":
            pieces.append("\\n")
        elif ord(char) < 32 or ord(char) > 126:
            pieces.append(f"\\u{ord(char):04x}")
        else:
            pieces.append(char)
    if len(text) > limit:
        pieces.append(" ...")
    return "".join(pieces)


def package_versions(names):
    import importlib.metadata as metadata

    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found
