"""Step 6. LoRA students. Effective batch 16 on one 24 GB GPU.

Every row is trained whole: prompt, full target, end-of-text token. There is no
length cap (docs/retrain-no-length-cap.md); the longest row is 3,602 tokens.
"""

import argparse
import unicodedata

import torch
from torch.utils.data import DataLoader, Dataset

# common adds the repo root to the path, so it comes before the blade_r imports.
from common import (
    DATA,
    MODELS,
    STUDENT,
    TRAINING,
    adapter_is_current,
    load_rows,
    prompt_for_student,
    read_json,
    target_ids,
    write_json,
)
from blade_r.edits import load_confusables
from blade_r.render import render_repair
from generate import load_model

MICRO_BATCH = 1
GRAD_ACCUM = 16
CONFUSABLES = __import__("pathlib").Path(__file__).resolve().parents[1] / "blade_r" / "data" / "confusables.txt"


def strip_format(text):
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


def training_rows(set_name):
    if set_name in {"A", "B", "C"}:
        rows = load_rows(DATA / f"aux_{set_name}.jsonl")
        questions = {row["qid"]: row for row in load_rows(DATA / "clean.jsonl")}
        packed = []
        for row in rows:
            source = questions[row["qid"]]
            packed.append({"question": source["question"], "target": row["output"], "gold": row["gold"]})
        return packed
    if set_name == "clean":
        return [
            {"question": row["question"], "target": row["r_clean"], "gold": row["gold"]}
            for row in load_rows(DATA / "clean.jsonl")
        ]
    if set_name.startswith(("raw_k", "strip_k", "render_k")):
        tag = set_name.split("_k", 1)[1]
        rows = load_rows(DATA / f"protected_k{tag}.jsonl")
        if set_name.startswith("render"):
            load_confusables(CONFUSABLES)
        packed = []
        for row in rows:
            if set_name.startswith("raw"):
                target = row["r_def"]
            elif set_name.startswith("strip"):
                target = strip_format(row["r_def"])
            else:
                # Undo BLADE-R with the display rules alone, no model (blade_r.render.render_repair).
                target = render_repair(row["r_def"])
            packed.append({"question": row["question"], "target": target, "gold": row["gold"]})
        return packed
    raise SystemExit(f"unknown set {set_name}")


class CompletionDataset(Dataset):
    def __init__(self, rows, tokenizer):
        if tokenizer.eos_token_id is None:
            raise SystemExit("the student tokenizer has no end-of-text token")
        self.rows = rows
        self.tokenizer = tokenizer
        self.items = [self._encode(row) for row in rows]
        self.longest = max((len(item["input_ids"]) for item in self.items), default=0)

    def _encode(self, row):
        prompt = prompt_for_student(row["question"])
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        full_ids = self.tokenizer(prompt + row["target"], add_special_tokens=False).input_ids
        cut = 0
        for left, right in zip(prompt_ids, full_ids):
            if left != right:
                break
            cut += 1
        full_ids = target_ids(full_ids, self.tokenizer.eos_token_id)
        labels = list(full_ids)
        for index in range(min(cut, len(labels))):
            labels[index] = -100
        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": [1] * len(full_ids),
        }

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate(features, pad_id):
    width = max(len(feature["input_ids"]) for feature in features)
    ids, labels, mask = [], [], []
    for feature in features:
        pad = width - len(feature["input_ids"])
        ids.append(feature["input_ids"] + [pad_id] * pad)
        labels.append(feature["labels"] + [-100] * pad)
        mask.append(feature["attention_mask"] + [0] * pad)
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(mask),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    dest = MODELS / f"{args.set}_seed{args.seed}"
    if (dest / "adapter_config.json").exists():
        meta_path = dest / "train_meta.json"
        meta = read_json(meta_path) if meta_path.exists() else {}
        if adapter_is_current(meta):
            print(f"exists {dest}", flush=True)
            return
        # Not deleted here: move it aside by hand so the earlier run stays inspectable.
        raise SystemExit(
            f"{dest} was trained another way (training {meta.get('training')!r}, expected {TRAINING!r}); "
            "move it aside, then run this again"
        )

    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    rows = training_rows(args.set)
    model, tokenizer, revision = load_model(STUDENT, train=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = CompletionDataset(rows, tokenizer)
    print(f"{len(dataset)} rows, none cut; longest {dataset.longest} tokens", flush=True)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    # LoRA's starting weights are drawn here, before the Trainer seeds anything, so the
    # seed is set first: otherwise "seed 0" is a different student on every run.
    set_seed(args.seed)
    model = get_peft_model(
        model,
        LoraConfig(
            r=128,
            lora_alpha=128,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    class OrderedTrainer(Trainer):
        def get_train_dataloader(self):
            return DataLoader(
                self.train_dataset,
                batch_size=MICRO_BATCH,
                shuffle=False,
                collate_fn=lambda features: collate(features, tokenizer.pad_token_id),
            )

    output = dest / "trainer"
    trainer = OrderedTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output),
            per_device_train_batch_size=MICRO_BATCH,
            gradient_accumulation_steps=GRAD_ACCUM,
            num_train_epochs=3,
            learning_rate=5e-4,
            weight_decay=0.1,
            warmup_steps=0.03,
            lr_scheduler_type="cosine",
            bf16=True,
            logging_steps=8,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            max_grad_norm=1.0,
            remove_unused_columns=False,
            dataloader_num_workers=0,
        ),
        train_dataset=dataset,
    )
    trainer.train()
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dest)
    tokenizer.save_pretrained(dest)
    write_json(
        dest / "train_meta.json",
        {
            "set": args.set,
            "seed": args.seed,
            "student": STUDENT,
            "revision": revision,
            "training": TRAINING,
            "examples": len(dataset),
            "longest_tokens": dataset.longest,
            "micro_batch": MICRO_BATCH,
            "grad_accum": GRAD_ACCUM,
            "effective_batch": MICRO_BATCH * GRAD_ACCUM,
        },
    )
    print(f"saved {dest}", flush=True)


if __name__ == "__main__":
    main()
