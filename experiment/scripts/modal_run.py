"""Run the experiment on Modal GPUs, one step at a time, with the scripts unchanged.

Each step is one `python scripts/<name>.py ...` call, run in a copy of this repo on
a GPU container. Adapters, score files, the helper's A/B/C files and the Hugging Face
cache live on the Modal volume "blade-r", so a step that already finished is skipped by
the scripts themselves and a stopped run resumes. Every finished score file and the A/B/C
files are copied back to this machine as soon as they exist (`modal volume get`).

    modal run scripts/modal_run.py --step check          # build, tests, GPU check
    modal run scripts/modal_run.py --step aux            # the helper writes A, B, C (κ 10%)
    modal run scripts/modal_run.py --step m6             # the 12 students + untuned, on test
    modal run scripts/modal_run.py --step m6 --sets A,B --seeds 0 --no-untuned   # a part
    modal run scripts/modal_run.py --step train --set A [--seed 1]
    modal run scripts/modal_run.py --step score --set A [--seed 1] [--split test]
    modal run scripts/modal_run.py --step gate           # M4 reproduction check (done)
    modal run scripts/modal_run.py --step report         # results/m4.md from the M4 check

Then, on this machine (no GPU): .venv/bin/python scripts/s7_analyze.py

Money: every account has cards on file, so nothing may run past the free credit.
Before starting, the active account must keep modal_budget.MARGIN after the step's
estimated cost, or the step is refused; while it runs, the credit is checked every
few minutes and the run is stopped if the account drops below the margin. Switch
accounts with `python scripts/modal_budget.py pick --need <dollars>`. A stopped or
refused step resumes on the next account: finished students are skipped (their score
files are here), and the helper continues from what its file already holds.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO = "/root/repo"
VOLUME_PATH = "/vol"
VOLUME_NAME = "blade-r"
TEST_QUESTIONS = 1319

sys.path.insert(0, str(ROOT / "scripts"))

# The helper's outputs. They are written under data/, which is not on the volume, so each
# is linked into the volume; otherwise they vanish with the container.
AUX_FILES = ("data/aux_A.jsonl", "data/aux_B.jsonl", "data/aux_C.jsonl")
# BLADE-R's output (s3_protect.py), linked the same way. A copy in the image only seeds an
# empty volume; it never replaces what the volume holds, so a run's own file is kept.
PROTECTED_FILES = ("data/protected_k3.jsonl", "data/protected_k5.jsonl", "data/protected_k10.jsonl")

# The same sets and order as run_gate.py --skip-strip, the last M4 run's choice.
GATE_SETS = ("clean", "raw_k3", "raw_k5", "raw_k10")

app = modal.App("blade-r-gate")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"HF_HOME": f"{VOLUME_PATH}/hf", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(
        ROOT,
        REPO,
        ignore=[".git", ".venv", "models", "outputs", "**/__pycache__", "docs/paper"],
    )
)


def _rows(path):
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _workdir():
    """A writable copy of the repo whose models/, outputs/ and helper files live on the volume."""
    import shutil

    work = Path("/tmp/repo")
    if not work.exists():
        shutil.copytree(REPO, work)
    for name in ("models", "outputs"):
        target = Path(VOLUME_PATH) / name
        target.mkdir(parents=True, exist_ok=True)
        link = work / name
        if not link.exists():
            link.symlink_to(target)
    for name in PROTECTED_FILES:
        target = Path(VOLUME_PATH) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        link = work / name
        if link.is_symlink():
            continue
        if link.exists():
            if not target.exists():
                shutil.copyfile(link, target)
            link.unlink()
        link.symlink_to(target)
    for name in AUX_FILES:
        target = Path(VOLUME_PATH) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        link = work / name
        if link.is_symlink():
            continue
        if link.exists():
            # A copy from this machine (baked into the image) seeds a new account's volume;
            # the fuller of the two is kept, so a partial file never replaces a full one.
            if not target.exists() or _rows(link) > _rows(target):
                shutil.copyfile(link, target)
            link.unlink()
        link.symlink_to(target)
    return work


def _run(work, command):
    print("$ " + " ".join(command), flush=True)
    return subprocess.run(command, cwd=work, check=False).returncode


@app.function(image=image, gpu="A100-40GB", volumes={VOLUME_PATH: volume}, timeout=12 * 3600)
def run_script(script, args, fetch=()):
    """Run one experiment script on the GPU. Returns (exit code, seconds, {path: text})
    for the repo files named in `fetch` (reports written outside the volume)."""
    work = _workdir()
    start = time.time()
    try:
        code = _run(work, [sys.executable, f"scripts/{script}", *args])
    finally:
        volume.commit()
    texts = {name: (work / name).read_text(encoding="utf-8") for name in fetch if (work / name).exists()}
    return code, time.time() - start, texts


@app.function(image=image, gpu="A100-40GB", volumes={VOLUME_PATH: volume}, timeout=1800)
def check():
    """Unit tests and a GPU check, nothing trained or scored."""
    work = _workdir()
    _run(work, ["nvidia-smi"])
    _run(work, [sys.executable, "-c", "import torch, transformers, peft; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, peft.__version__)"])
    return _run(work, [sys.executable, "-m", "pytest", "tests", "-q"])


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=1800)
def report():
    """run_gate.py --skip-strip over finished work: no GPU, nothing retrained.
    Returns (exit code, results/m4.md, outputs/chosen_kappa.json)."""
    work = _workdir()
    code = _run(work, [sys.executable, "scripts/run_gate.py", "--skip-strip"])
    volume.commit()
    m4 = work / "results" / "m4.md"
    chosen = work / "outputs" / "chosen_kappa.json"
    return (
        code,
        m4.read_text(encoding="utf-8") if m4.exists() else "",
        chosen.read_text(encoding="utf-8") if chosen.exists() else "",
    )


def _score(name, seed=0, split="dev", job="score_dev"):
    # ACC@3, as in the paper (common.GATE_SAMPLES).
    return ("s6_evaluate.py", ["--set", name, "--seed", str(seed), "--split", split, "--samples", "3"], job)


def _gate_chains():
    """Independent chains: train then score each set, and score the untuned model."""
    chains = [[("s5_train_student.py", ["--set", name, "--seed", "0"], "train"), _score(name)] for name in GATE_SETS]
    chains.append([_score("untuned")])
    return chains


def _scored_here():
    """(set, seed) pairs whose test score file is already on this machine, complete."""
    done = set()
    for path in (ROOT / "outputs" / "scores" / "test").glob("*_seed*.jsonl"):
        name, _, seed = path.stem.rpartition("_seed")
        if _rows(path) == TEST_QUESTIONS:
            done.add((name, int(seed)))
    return done


def _download(remote, profile):
    """Copy a file from the volume to the same path here."""
    local = ROOT / remote
    local.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MODAL_PROFILE": profile}
    done = subprocess.run(
        ["modal", "volume", "get", "--force", VOLUME_NAME, remote, str(local)],
        capture_output=True,
        text=True,
        env=env,
    )
    print(f"{'copied' if done.returncode == 0 else 'COULD NOT COPY'} {remote}", flush=True)


def _download_student(name, profile):
    """Copy a trained student (models/<name>, about 600 MB) from the volume to this machine.
    Fetched into the existing models/ folder: fetched to a path that does not exist yet,
    Modal writes the folder's files over one another as a single file."""
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MODAL_PROFILE": profile}
    subprocess.run(
        ["modal", "volume", "get", "--force", VOLUME_NAME, f"models/{name}", str(models_dir)],
        capture_output=True,
        text=True,
        env=env,
    )
    folder = models_dir / name
    complete = (folder / "adapter_config.json").is_file() and (folder / "adapter_model.safetensors").is_file()
    print(f"{'copied student' if complete else 'COULD NOT COPY student'} models/{name}", flush=True)
    return complete


def _upload_student(name, profile):
    """Put this machine's copy of a trained student on the account that will score it, so
    every part of a split test scores the same weights (s6 records their sha256)."""
    folder = ROOT / "models" / name
    if not (folder / "adapter_model.safetensors").is_file():
        print(f"no copy of models/{name} here; using the one on {profile}'s volume", flush=True)
        return
    env = {**os.environ, "MODAL_PROFILE": profile}
    done = subprocess.run(
        ["modal", "volume", "put", "--force", VOLUME_NAME, str(folder), f"models/{name}"],
        capture_output=True,
        text=True,
        env=env,
    )
    if done.returncode != 0:
        raise SystemExit(f"could not upload models/{name} to {profile}: {done.stderr.strip()[-300:]}")
    print(f"uploaded student models/{name} to {profile}", flush=True)


def _outputs_of(script, args):
    """Files on the volume that a finished step leaves behind, to copy here."""
    if script == "s6_evaluate.py":
        named = dict(zip(args[::2], args[1::2]))
        if "--sample-seeds" in named:
            return [
                f"outputs/scores/{named['--split']}/parts/{named['--set']}_seed{named['--seed']}_sample{value}.jsonl"
                for value in named["--sample-seeds"].split(",")
            ]
        return [f"outputs/scores/{named['--split']}/{named['--set']}_seed{named['--seed']}.jsonl"]
    if script == "s4_auxiliary.py":
        return [*AUX_FILES, "outputs/aux_diagnostics.json"]
    if script == "s3_protect.py":
        tags = [str(int(round(float(value) * 100))) for value in args[args.index("--kappas") + 1].split(",")]
        files = ["outputs/unicode_audit.json"]
        for tag in tags:
            files += [f"data/protected_k{tag}.jsonl", f"outputs/edit_logs/k{tag}.jsonl", f"outputs/bandit_state_k{tag}.json"]
        return files
    return []


def _missing_aux(sets):
    """The helper files the requested students train on that are not on this machine."""
    wanted = [name for name in (sets.split(",") if sets else ["A", "B", "C"]) if name in ("A", "B", "C")]
    return [f"data/aux_{name}.jsonl" for name in wanted if not (ROOT / f"data/aux_{name}.jsonl").exists()]


def watch(profile, stop_event):
    """Every few minutes, stop the whole run if the account's credit drops below the margin."""
    from modal_budget import MARGIN, left_now

    while not stop_event.wait(180):
        try:
            left = left_now(profile)
        except Exception as error:  # a failed check must not end the watch
            print(f"budget: could not read credit ({error}); checking again", flush=True)
            continue
        print(f"budget: {profile} has ${left:.2f} left", flush=True)
        if left < MARGIN:
            print(f"budget: {profile} is below the ${MARGIN:.0f} margin; stopping the run now", flush=True)
            app_id = getattr(app, "app_id", None)
            if app_id:
                subprocess.run(["modal", "app", "stop", app_id], env={**os.environ, "MODAL_PROFILE": profile})
            os._exit(3)


@app.local_entrypoint()
def main(
    step: str = "check",
    set: str = "",
    seed: int = 0,
    split: str = "dev",
    kappa: float = 0.10,
    sets: str = "",
    seeds: str = "0,1,2",
    untuned: bool = True,
    extras: bool = False,
    aux_batch: int = 16,
    conditions: str = "A,B,C",
    sample_seeds: str = "",
    window: int = 3,
    kappas: str = "0.10",
    parallel: int = 5,
    gpu: str = "A100-40GB",
    price_per_hour: float = 2.19,
):
    """--kappa is the BLADE-R budget the helper's B draft and the Raw student use
    (10%, the reproduction check's choice). --sets/--seeds/--no-untuned run a part
    of --step m6, to split it across accounts."""
    from common import kappa_tag, m6_plan, write_json
    from modal_budget import active_profile, check_before, estimate

    profile = active_profile()
    if step == "check":
        check_before(estimate("check"), profile)
        raise SystemExit(check.with_options(gpu=gpu).remote())
    if step == "report":
        code, m4, chosen = report.remote()
        if m4:
            (ROOT / "results" / "m4.md").write_text(m4, encoding="utf-8")
            print(f"wrote {ROOT / 'results' / 'm4.md'}")
        if chosen:
            (ROOT / "outputs").mkdir(exist_ok=True)
            (ROOT / "outputs" / "chosen_kappa.json").write_text(chosen, encoding="utf-8")
        raise SystemExit(code)
    fetch = ()
    if step == "gate":
        chains = _gate_chains()
    elif step == "train" and set:
        chains = [[("s5_train_student.py", ["--set", set, "--seed", str(seed)], "train")]]
    elif step == "score" and set and sample_seeds:
        # A split test: one chain (its own GPU) per sample seed, each writing a part file.
        # The student is uploaded from this machine first, so every part on every account
        # scores the same weights. Join the parts with scripts/merge_scores.py.
        if set != "untuned":
            _upload_student(f"{set}_seed{seed}", profile)
        job = "score_part_untuned" if set == "untuned" else "score_part"
        chains = [
            [("s6_evaluate.py", ["--set", set, "--seed", str(seed), "--split", split, "--sample-seeds", str(sample_seed)], job)]
            for sample_seed in [int(value) for value in sample_seeds.split(",") if value]
        ]
    elif step == "score" and set:
        job = "score_dev" if split == "dev" else ("score_test_untuned" if set == "untuned" else "score_test")
        chains = [[_score(set, seed, split, job)]]
    elif step == "aux":
        # 16 questions at a time (s4 defaults to 4): about 4x faster on an A100 40 GB; the
        # generator halves the batch by itself if memory runs out.
        # --conditions A,C writes only the two that do not read the protected draft.
        args = ["--kappa", str(kappa), "--batch-size", str(aux_batch), "--conditions", conditions]
        chains = [[("s4_auxiliary.py", args, "aux")]]
        fetch = ("results/m5.md",)
    elif step == "protect":
        # BLADE-R on the 512 teacher traces (s3_protect.py), on the GPU for the proxy model.
        chains = [[("s3_protect.py", ["--window", str(window), "--kappas", kappas], "protect")]]
        fetch = ("results/m3.md",)
    elif step == "m6":
        tag = kappa_tag(kappa)
        chosen = ROOT / "outputs" / "chosen_kappa.json"
        if not chosen.exists():  # s7_analyze.py reads it here
            write_json(chosen, {"kappa": kappa})
        missing = _missing_aux(sets)
        if missing:
            raise SystemExit(f"run --step aux first: {', '.join(missing)} not on this machine")
        chains = m6_plan(
            tag,
            extras=extras,
            sets=[name for name in sets.split(",") if name] or None,
            seeds=[int(value) for value in seeds.split(",") if value],
            untuned=untuned,
            done=_scored_here(),
        )
        if not chains:
            print("nothing to do: every requested student is already scored here")
            return
    else:
        raise SystemExit("use --step check | protect | aux | m6 | gate | report, or --step train/score with --set NAME")

    need = sum(estimate(job) for chain in chains for _script, _args, job in chain)
    print(f"{len(chains)} chain(s): " + "; ".join(" -> ".join(f"{s} {' '.join(a)}" for s, a, _j in c) for c in chains))
    check_before(need, profile)
    stop_event = threading.Event()
    threading.Thread(target=watch, args=(profile, stop_event), daemon=True).start()

    from concurrent.futures import ThreadPoolExecutor

    runner = run_script.with_options(gpu=gpu)

    def run_chain(chain):
        done = []
        for script, args, _job in chain:
            code, seconds, texts = runner.remote(script, args, fetch)
            for name, text in texts.items():
                (ROOT / name).parent.mkdir(parents=True, exist_ok=True)
                (ROOT / name).write_text(text, encoding="utf-8")
                print(f"wrote {ROOT / name}", flush=True)
            for remote in _outputs_of(script, args):
                _download(remote, profile)
            if script == "s5_train_student.py" and code == 0 and step == "train":
                # Kept here so a split test can put the same weights on other accounts.
                _download_student(f"{args[1]}_seed{args[3]}", profile)
            cost = seconds / 3600 * price_per_hour
            print(f"{script} {' '.join(args)}: exit {code}, {seconds / 60:.1f} min, about ${cost:.2f}", flush=True)
            done.append((code, cost))
            if code != 0:
                break
        return done

    with ThreadPoolExecutor(max_workers=max(1, min(parallel, len(chains)))) as pool:
        results = [item for chain in pool.map(run_chain, chains) for item in chain]
    stop_event.set()
    total = sum(cost for _code, cost in results)
    failed = [code for code, _cost in results if code != 0]
    print(f"all steps finished: about ${total:.2f} of GPU time; {len(failed)} failed", flush=True)
    raise SystemExit(failed[0] if failed else 0)
