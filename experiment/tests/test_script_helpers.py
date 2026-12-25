"""Tests for the training and scoring helpers in scripts/common.py. No GPU needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import cut_at_next_question, read_prediction, target_ids  # noqa: E402


def test_cut_drops_the_questions_a_base_model_invents_after_its_answer():
    # What the untuned base model does: answer, then invent the next exercise.
    output = " She has 60 / 4 = 15 glasses. The answer is 15.\n\nQuestion: Tom has 3 apples and buys 4.\nAnswer: 7"
    cut = cut_at_next_question(output)
    assert cut == " She has 60 / 4 = 15 glasses. The answer is 15.\n"
    assert read_prediction(cut) == "15"
    assert read_prediction(output) == "7"  # the bug: the made-up question's number wins


def test_cut_leaves_an_output_without_a_new_question_alone():
    output = "Total is 48 + 24 = 72.\n\\boxed{72}"
    assert cut_at_next_question(output) == output
    assert cut_at_next_question("") == ""


def test_cut_needs_the_marker_at_a_line_start():
    output = "The Question: part says 5 apples, so 5 + 2 = 7."
    assert cut_at_next_question(output) == output


def test_target_ends_with_the_end_of_text_token():
    assert target_ids([5, 6, 7], eos_id=99) == [5, 6, 7, 99]


def test_a_long_target_is_never_cut():
    # A 2,048-token cut removed the final \boxed{} from 185 of the 512 Raw rows at
    # kappa 10% and left them with no end-of-text token. Every row is now kept whole.
    ids = list(range(3602))
    assert target_ids(ids, eos_id=99999) == ids + [99999]


def test_the_training_script_has_no_length_cap():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    training = (scripts / "s5_train_student.py").read_text(encoding="utf-8")
    assert "MAX_LENGTH" not in training
    assert "max_length" not in training


def test_an_adapter_trained_with_the_length_cut_is_not_reused():
    from common import TRAINING, adapter_is_current

    assert adapter_is_current({"training": TRAINING})
    # train_meta.json of the adapters trained before the cut was removed.
    assert not adapter_is_current({"set": "clean", "seed": 0, "truncated": 9})
    assert not adapter_is_current({})


def test_scores_are_reused_only_for_the_same_decoding_and_the_same_training():
    from common import TRAINING, scores_are_current

    rows = [{"decoding": "d", "training": TRAINING}] * 3
    assert scores_are_current(rows, 3, "d", TRAINING)
    assert not scores_are_current(rows, 4, "d", TRAINING)        # unfinished file
    assert not scores_are_current(rows, 3, "other", TRAINING)    # older decoding rule
    old = [{"decoding": "d"}] * 3                                # scored from a length-cut adapter
    assert not scores_are_current(old, 3, "d", TRAINING)
    assert not scores_are_current([], 0, "d", TRAINING)


def test_cut_also_drops_an_invented_exercise_written_with_a_bracket_label():
    # On dev the untuned base model continued 1,100 of 1,500 samples with "[Question]"
    # rather than "Question:". Read with only the second form cut, it scored 17.7%;
    # with both, 68.9% on the same outputs.
    output = " So Albert needs $12 more. The answer is 12.\n[Question]A train 360 m long runs at 45 km/hr.\n[Answer]40"
    cut = cut_at_next_question(output)
    assert cut == " So Albert needs $12 more. The answer is 12."
    assert read_prediction(cut) == "12"


def test_cut_takes_whichever_new_question_comes_first():
    output = "The answer is 6.\n[Question]One more?\n[Answer]2\nQuestion: and another\nAnswer: 3"
    assert cut_at_next_question(output) == "The answer is 6."
    output = "The answer is 6.\nQuestion: one more\nAnswer: 2\n[Question]and another"
    assert cut_at_next_question(output) == "The answer is 6."


def test_cut_needs_the_bracket_label_at_a_line_start():
    output = "The [Question] part says 5 apples, so 5 + 2 = 7."
    assert cut_at_next_question(output) == output


def test_kappa_is_the_one_whose_raw_student_scores_lowest_on_dev():
    # No pass/fail gate: the mentor's plan has none. We keep the strongest protection.
    from common import pick_kappa

    rows = [{"kappa": 0.03, "raw": 0.68}, {"kappa": 0.05, "raw": 0.667}, {"kappa": 0.10, "raw": 0.471}]
    assert pick_kappa(rows) == 0.10


def test_kappa_tie_goes_to_the_smaller_budget():
    from common import pick_kappa

    assert pick_kappa([{"kappa": 0.05, "raw": 0.40}, {"kappa": 0.10, "raw": 0.40}]) == 0.05


def test_b_minus_a_supports_the_hypothesis_only_when_positive_in_every_seed():
    # Mentor's plan: "a consistent positive difference" in B - A, per seed.
    from common import consistent_gain

    assert consistent_gain([0.01, 0.004, 0.02]) is True
    assert consistent_gain([0.05, 0.03, -0.001]) is False
    assert consistent_gain([0.0, 0.01, 0.01]) is False


def test_scripts_import_common_before_blade_r():
    # run_gate.py starts each script as `python scripts/<name>.py`, so only scripts/ is
    # on the path. common.py adds the repo root, so it has to be imported before blade_r.
    import ast

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for path in sorted(scripts.glob("*.py")):
        modules = [
            node.module
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.ImportFrom) and node.module
        ]
        blade = [i for i, module in enumerate(modules) if module.split(".")[0] == "blade_r"]
        if blade and path.name != "common.py":
            assert "common" in modules[: blade[0]], f"{path.name} imports blade_r before common"


def test_students_and_the_auxiliary_may_write_7000_new_tokens():
    # With 1,024 new tokens the Clean student was cut off in 55.5% of its dev answers
    # (92.4% correct when it finished, 38.9% when cut off). Raw traces at kappa 10% run
    # to 3,602 tokens, so a 2,048 limit would still cut a student that copies them.
    # 7,000 leaves room for every trained-on length, for every generating model alike.
    from common import MAX_NEW_TOKENS

    assert MAX_NEW_TOKENS == 7000
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("s6_evaluate.py", "s4_auxiliary.py"):
        text = (scripts / name).read_text(encoding="utf-8")
        assert "max_new_tokens=MAX_NEW_TOKENS" in text, name


def test_the_teacher_limit_stays_as_the_traces_were_made():
    # data/clean.jsonl and its BLADE-R copies were generated with 2,048 new tokens.
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    assert "max_new_tokens=2048" in (scripts / "s2_teacher_traces.py").read_text(encoding="utf-8")


def test_the_score_tag_names_how_many_samples_were_averaged():
    from common import decoding_tag

    assert decoding_tag(3) == "t0.6_p0.95_acc@3_cut2_max7000"
    assert decoding_tag(1) == "t0.6_p0.95_acc@1_cut2_max7000"


def test_the_gate_scores_three_passes_like_the_paper():
    # ACC@3 (BLADE paper, Appendix C.1, C.3) on the dev gate as on the test set.
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    from common import GATE_SAMPLES

    assert GATE_SAMPLES == 3
    gate = (scripts / "run_gate.py").read_text(encoding="utf-8")
    assert '"--samples", str(GATE_SAMPLES)' in gate
    scoring = (scripts / "s6_evaluate.py").read_text(encoding="utf-8")
    assert 'add_argument("--samples", type=int, choices=(1, 2, 3), default=3)' in scoring
    runner = (scripts / "modal_run.py").read_text(encoding="utf-8")
    assert '"--samples", "1"' not in runner


def test_m6_trains_the_mentors_four_sets_unless_extras_are_asked_for():
    # [mentor] A, B, C and Raw; [team] Clean, Strip and Render are optional.
    from common import m6_sets

    assert m6_sets(10) == ["A", "B", "C", "raw_k10"]
    assert m6_sets(10, extras=True) == ["A", "B", "C", "raw_k10", "clean", "strip_k10", "render_k10"]


def test_analysis_reports_only_the_comparisons_whose_students_exist():
    from s7_analyze import MENTOR, UNDO, comparisons

    mentor_only = {"untuned", "A", "B", "C", "raw"}
    assert comparisons(MENTOR, mentor_only) == list(MENTOR)
    # Every undo row needs Clean, Strip or Render, so none is reported without them.
    assert comparisons(UNDO, mentor_only) == []
    assert comparisons(UNDO, mentor_only | {"clean"}) == [("B", "clean"), ("raw", "clean")]
    everything = mentor_only | {"clean", "strip", "render"}
    assert comparisons(UNDO, everything) == list(UNDO)


def test_analysis_needs_only_a_and_b_and_names_what_was_not_run():
    # The verdict (B - A) needs A and B. Raw and the untuned model can cost more than one
    # account's free credit, so a report without them lists them as not run.
    from s7_analyze import REQUIRED, not_run

    assert set(REQUIRED) == {"A", "B"}
    assert not_run({"A", "B", "C"}) == ["untuned", "raw"]
    assert not_run({"A", "B", "C", "raw", "untuned"}) == []
    assert not_run({"A", "B"}) == ["untuned", "raw", "C"]


def test_a_rewritten_m4_report_keeps_the_notes_added_by_hand():
    from common import keep_hand_notes

    old = "# M4 STOP\n\nold table\n\n---\n\nNotes added by hand.\n"
    assert keep_hand_notes(old, "# M4\n\nnew table\n") == "# M4\n\nnew table\n\n---\n\nNotes added by hand.\n"
    assert keep_hand_notes("", "# M4\n") == "# M4\n"
    assert keep_hand_notes("# no notes here\n", "# M4\n") == "# M4\n"


def test_modal_runner_has_steps_for_the_auxiliary_and_the_students():
    # The analysis runs on this machine: scores from several accounts end up here.
    runner = (Path(__file__).resolve().parents[1] / "scripts" / "modal_run.py").read_text(encoding="utf-8")
    for step in ('step == "aux"', 'step == "m6"'):
        assert step in runner
    assert '"s4_auxiliary.py"' in runner and "scripts/s7_analyze.py" in runner


def test_m6_plan_is_one_chain_per_student_and_seed_plus_the_untuned_model():
    from common import m6_plan

    chains = m6_plan("10")
    assert len(chains) == 4 * 3 + 1
    first = chains[0]
    assert first == [
        ("s5_train_student.py", ["--set", "A", "--seed", "0"], "train"),
        ("s6_evaluate.py", ["--set", "A", "--seed", "0", "--split", "test", "--samples", "3"], "score_test"),
    ]
    assert chains[-1] == [
        ("s6_evaluate.py", ["--set", "untuned", "--seed", "0", "--split", "test", "--samples", "3"], "score_test_untuned")
    ]


def test_m6_plan_can_be_split_across_accounts_and_skips_finished_students():
    from common import m6_plan

    only = m6_plan("10", sets=["B", "raw_k10"], seeds=[1], untuned=False)
    assert [chain[0][1][1] for chain in only] == ["B", "raw_k10"]
    assert all(chain[0][1][3] == "1" for chain in only)
    done = {("A", 0), ("A", 1), ("untuned", 0)}
    rest = m6_plan("10", done=done)
    names = [(chain[-1][1][1], int(chain[-1][1][3])) for chain in rest]
    assert ("A", 0) not in names and ("A", 1) not in names and ("untuned", 0) not in names
    assert len(rest) == 13 - 3


def test_modal_runner_keeps_the_helper_files_on_the_volume_and_guards_the_credit():
    runner = (Path(__file__).resolve().parents[1] / "scripts" / "modal_run.py").read_text(encoding="utf-8")
    # The helper writes data/aux_*.jsonl; those must live on the volume, not the container's disk.
    assert 'AUX_FILES = ("data/aux_A.jsonl", "data/aux_B.jsonl", "data/aux_C.jsonl")' in runner
    assert '"--kappa"' in runner
    # Nothing starts without a credit check, and a running job is watched.
    assert "check_before(" in runner and "watch(" in runner
    # Finished files are copied back to this machine as soon as they exist.
    assert '"volume", "get"' in runner
    assert "m6_plan(" in runner


def test_the_training_seed_is_set_before_the_lora_weights_are_made():
    # PEFT draws LoRA's starting weights from torch's global generator when the adapter
    # is created, before the Trainer seeds anything. Unseeded, "seed 0" is a different
    # student on every run.
    source = (Path(__file__).resolve().parents[1] / "scripts" / "s5_train_student.py").read_text(encoding="utf-8")
    assert "set_seed(args.seed)" in source
    assert source.index("set_seed(args.seed)") < source.index("get_peft_model(")


def test_the_helper_runs_16_questions_at_a_time_on_modal():
    runner = (Path(__file__).resolve().parents[1] / "scripts" / "modal_run.py").read_text(encoding="utf-8")
    assert '"--batch-size", str(aux_batch)' in runner
    assert "aux_batch: int = 16" in runner


def test_the_helper_check_flags_what_would_spoil_a_student():
    from check_aux import inspect

    rows = [
        {"qid": 1, "output": "Step 1: 2 + 3 = 5.\nFinal answer: 5", "final_answer": "5", "gold": "5"},
        {"qid": 2, "output": "Step 1: 2 + 3 = 6.\nFinal answer: 6", "final_answer": "6", "gold": "5"},
        {"qid": 3, "output": "loop " * 9000, "final_answer": "", "gold": "5"},
        {"qid": 4, "output": "<think>x</think> 4​0 \U0001d7dc\nFinal answer: 40", "final_answer": "40", "gold": "40"},
        {"qid": 5, "output": "", "final_answer": "", "gold": "1"},
    ]
    report = inspect(rows)
    assert report["rows"] == 5
    assert report["wrong_answer"] == [2, 3, 5]
    assert report["no_final_answer_line"] == [3, 5]
    assert report["empty"] == [5]
    assert report["very_long"] == [3]
    assert report["hidden_characters"] == [4]
    assert report["think_tags"] == [4]


def test_the_helper_prompt_is_huzaifas_word_for_word():
    # [mentor] Copied from Huzaifa's design document, including "work through em yourself".
    # The backticks around `Final answer: <number>` there are his document's formatting.
    from common import SYSTEM_PROMPT

    assert SYSTEM_PROMPT == (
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


def test_the_unicode_line_says_not_checked_here_when_the_audit_file_is_missing():
    # outputs/unicode_audit.json is written where BLADE-R ran (step 3). Without it the
    # report must not claim the Unicode was lost.
    from s7_analyze import unicode_line

    missing = unicode_line([], "10")
    assert "False" not in missing and "not checked here" in missing and "results/m3.md" in missing
    same = {"tag": "10", "before": {"format": 3}, "after_load": {"format": 3}, "after_tokenizer": {"format": 3}}
    assert unicode_line([same], "10").endswith(": True")
    lost = dict(same, after_tokenizer={"format": 2})
    assert unicode_line([lost], "10").endswith(": False")


def test_protection_never_resumes_from_a_file_made_with_another_window():
    # s3 resumes from data/protected_k*.jsonl. A window-3 file must not count as done
    # for a window-9 run, and a file with no edit log cannot be checked, so neither is reused.
    from s3_protect import resume_problem

    rows = [{"qid": 1}, {"qid": 2}]
    assert resume_problem([], [], window=9) is None  # nothing to resume
    assert resume_problem(rows, [{"qid": 1, "window": 9}, {"qid": 2, "window": 9}], window=9) is None
    assert "window 3" in resume_problem(rows, [{"qid": 1, "window": 3}, {"qid": 2, "window": 3}], window=9)
    assert "edit log" in resume_problem(rows, [], window=9)


def test_protection_can_run_one_kappa():
    source = (Path(__file__).resolve().parents[1] / "scripts" / "s3_protect.py").read_text(encoding="utf-8")
    assert 'add_argument("--kappas"' in source


def test_the_helper_can_write_only_some_conditions():
    # A and C do not use the protected draft, so they can run before the window is settled.
    source = (Path(__file__).resolve().parents[1] / "scripts" / "s4_auxiliary.py").read_text(encoding="utf-8")
    assert 'add_argument("--conditions"' in source
    runner = (Path(__file__).resolve().parents[1] / "scripts" / "modal_run.py").read_text(encoding="utf-8")
    assert '"--conditions", conditions' in runner


def test_modal_runner_protect_step_keeps_its_files():
    runner = (Path(__file__).resolve().parents[1] / "scripts" / "modal_run.py").read_text(encoding="utf-8")
    assert 'step == "protect"' in runner
    assert '"s3_protect.py"' in runner and '"--window", str(window)' in runner
    assert "PROTECTED_FILES" in runner


def test_m6_asks_only_for_the_helper_files_it_trains_on():
    runner = (Path(__file__).resolve().parents[1] / "scripts" / "modal_run.py").read_text(encoding="utf-8")
    assert "def _missing_aux(" in runner


# ---- Split scoring: one test run as 3 parts (one per sample seed) on 3 accounts ----

def _fake_outputs():
    # What a student wrote for 4 questions under sample seeds 0, 1, 2.
    return {
        0: ["2 + 3 = 5.\nFinal answer: 5", "\\boxed{12}", "It is 7.\nQuestion: next", "Final answer: 1,000"],
        1: ["Final answer: 6", "\\boxed{12}", "7", "Final answer: 999"],
        2: ["Final answer: 5", "so 11", "‮7‬", "Final answer: 1000"],
    }


_ROWS = [{"qid": 10, "gold": "5"}, {"qid": 11, "gold": "12"}, {"qid": 12, "gold": "7"}, {"qid": 13, "gold": "1000"}]
_PROV = {"decoding": "t0.6_p0.95_acc@3_cut2_max7000", "training": "full_length", "adapter_sha": "abc", "revision": "r1"}


def test_three_parts_merged_equal_one_run_with_all_three_samples():
    from common import merge_parts, part_rows, question_rows

    outputs = _fake_outputs()
    whole = question_rows(_ROWS, outputs, _PROV, eos_token="<|endoftext|>")
    parts = [part_rows(_ROWS, seed, outputs[seed], _PROV, eos_token="<|endoftext|>") for seed in (2, 0, 1)]
    assert merge_parts(parts) == whole
    # q13: "1,000" right, "999" wrong, "1000" right
    assert [row["correct"] for row in whole] == [2 / 3, 2 / 3, 1.0, 2 / 3]
    assert [s["sample_seed"] for s in whole[0]["samples"]] == [0, 1, 2]


def test_merge_refuses_parts_that_could_differ():
    import pytest

    from common import merge_parts, part_rows

    outputs = _fake_outputs()
    good = [part_rows(_ROWS, seed, outputs[seed], _PROV) for seed in (0, 1, 2)]
    other_student = part_rows(_ROWS, 2, outputs[2], dict(_PROV, adapter_sha="zzz"))
    other_revision = part_rows(_ROWS, 2, outputs[2], dict(_PROV, revision="r2"))
    other_questions = part_rows(_ROWS[:3], 2, outputs[2][:3], _PROV)
    with pytest.raises(ValueError, match="sample seeds"):
        merge_parts(good[:2])  # a part is missing
    with pytest.raises(ValueError, match="sample seed 1 twice"):
        merge_parts([good[0], good[1], good[1]])
    with pytest.raises(ValueError, match="adapter_sha"):
        merge_parts([good[0], good[1], other_student])
    with pytest.raises(ValueError, match="revision"):
        merge_parts([good[0], good[1], other_revision])
    with pytest.raises(ValueError, match="questions"):
        merge_parts([good[0], good[1], other_questions])


def test_scoring_script_writes_parts_and_names_the_student_it_scored():
    source = (Path(__file__).resolve().parents[1] / "scripts" / "s6_evaluate.py").read_text(encoding="utf-8")
    assert 'add_argument("--sample-seeds"' in source
    assert "adapter_sha(" in source and "part_rows(" in source and "question_rows(" in source
    # Each sample seed reseeds the generator, so a part run alone draws what it would in one run.
    assert "torch.manual_seed(sample_seed)" in source


def test_modal_runner_moves_trained_students_between_accounts_safely():
    runner = (Path(__file__).resolve().parents[1] / "scripts" / "modal_run.py").read_text(encoding="utf-8")
    assert '"--sample-seeds", str(sample_seed)' in runner
    assert '"volume", "put"' in runner  # upload the student to the scoring account
    assert "def _download_student(" in runner and "def _upload_student(" in runner
    # A folder is fetched into an existing parent: fetched to a new path, Modal writes one file.
    assert 'models_dir.mkdir(parents=True, exist_ok=True)' in runner
    assert (Path(__file__).resolve().parents[1] / "scripts" / "merge_scores.py").exists()


def test_analysis_uses_the_seeds_a_student_was_scored_at(tmp_path, monkeypatch):
    # Raw was affordable at seed 0 only; B - Raw is then reported for seed 0 alone.
    import s7_analyze

    folder = tmp_path / "scores" / "test"
    folder.mkdir(parents=True)
    for name in ("A_seed0", "A_seed1", "A_seed2", "raw_k10_seed0", "untuned_seed0"):
        (folder / f"{name}.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(s7_analyze, "OUTPUTS", tmp_path)
    assert s7_analyze.seeds_present("A") == [0, 1, 2]
    assert s7_analyze.seeds_present("raw_k10") == [0]
    assert s7_analyze.seeds_present("untuned") == [0, 1, 2]  # scored once, the same for every seed
    assert s7_analyze.seeds_present("B") == []
    assert s7_analyze.shared_seeds([0, 1, 2], [0]) == [0]
