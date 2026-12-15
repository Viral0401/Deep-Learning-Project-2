"""Train/replay/GRPO on train.csv ONLY. This module is never used for prediction."""
import ast
import csv
import gc
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from trl import GRPOConfig, GRPOTrainer

from baseline import load_base
from reward import parse_answer
from run3_prompt import worked_messages
from run3_common import (
    ROOT, SEED, N_PARAMS, HARD_PER_FORM, GROUP, SCREEN_GROUP, REFINE_STEPS,
    adapter_ok, adapter_hash, assert_trainable, latest_checkpoint,
    recovery_zip, stage_done, write_json,
)

ANCHOR = ROOT / "anchor_grpo" / "adapter"
REPLAY = ROOT / "replay_sft" / "adapter"
TEMPERATURE = 1.10


def build_training_trace(expression, supplied_answer):
    """Exactly the winning notebook's training-only worked-solution builder."""
    equations = []

    def calculate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if not isinstance(node, ast.BinOp):
            raise ValueError(f"Unsupported training expression: {expression!r}")
        left, right = calculate(node.left), calculate(node.right)
        if isinstance(node.op, ast.Add):
            value = left + right
            equations.append(f"{left} + {right} = {value}")
        elif isinstance(node.op, ast.Sub):
            value = left - right
            equations.append(f"{left} - {right} = {value}")
        elif isinstance(node.op, ast.Mult):
            value = left * right
            if 10 <= right <= 99:
                tens, ones = divmod(right, 10)
                tens *= 10
                first, second = left * tens, left * ones
                equations.extend([
                    f"{left} * {tens} = {first}",
                    f"{left} * {ones} = {second}",
                    f"{first} + {second} = {value}",
                ])
            else:
                equations.append(f"{left} * {right} = {value}")
        else:
            raise ValueError(f"Unsupported operation: {expression!r}")
        return value

    actual = calculate(ast.parse(expression, mode="eval").body)
    assert actual == supplied_answer, f"Training label mismatch: {expression}"
    completion = "\n".join([*equations, f"FINAL: {supplied_answer}"])
    assert parse_answer(completion) == supplied_answer
    return completion


def training_rows():
    # No validation or test rows are loaded by the training code.
    with (ROOT / "train.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1800 and len({r["id"] for r in rows}) == 1800
    for row in rows:
        row["answer"] = int(row["answer"])
        row["form"] = re.sub(r"\d+", "n", row["expression"])
        row["trace"] = build_training_trace(row["expression"], row["answer"])
    return rows


def load_policy(adapter=None, trainable=True):
    set_seed(SEED)
    model, tokenizer, bf16 = load_base()
    if model.device.type != "cuda":
        model.to("cuda")
    revision = getattr(model.config, "_commit_hash", None)
    if not (ROOT / "model_provenance.json").exists():
        write_json(ROOT / "model_provenance.json", {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "base_commit": revision,
            "base_dtype": str(model.dtype), "gpu": torch.cuda.get_device_name(),
        })
    if adapter is None:
        assert trainable
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=12, lora_alpha=24,
            target_modules=["q_proj", "v_proj"], lora_dropout=0.0, bias="none",
        ))
    else:
        assert adapter_ok(adapter), f"Invalid adapter: {adapter}"
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    if trainable:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        print(f"Trainable parameters: {assert_trainable(model):,}", flush=True)
    else:
        model.requires_grad_(False)
        model.eval()
    return model, tokenizer, bf16


def tokenize_rows(rows, tokenizer):
    examples = []
    for row in rows:
        prompt_ids = tokenizer.apply_chat_template(
            worked_messages(row["expression"]), tokenize=True, add_generation_prompt=True,
        )
        if not isinstance(prompt_ids, (list, tuple)):
            prompt_ids = prompt_ids["input_ids"]
        if hasattr(prompt_ids, "tolist"):
            prompt_ids = prompt_ids.tolist()
        if prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]
        # Mark numeric RESULTS (after '=' or 'FINAL:'), not copied input digits.
        trace = row["trace"]
        nums = [m.span(1) for m in re.finditer(r"(?:=|FINAL:)\s*(-?\d+)", trace)]
        enc = tokenizer(trace, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"]) + [tokenizer.eos_token_id]
        mask = [any(a < y and b > x for x, y in nums) for a, b in enc["offset_mapping"]] + [False]
        assert any(mask) and len(mask) == len(ids)
        assert len(prompt_ids) <= 256 and len(ids) <= 128
        examples.append({
            "input_ids": list(prompt_ids) + ids,
            "labels": [-100] * len(prompt_ids) + ids,
            "numeric_mask": [False] * len(prompt_ids) + mask,
        })
    return examples


def make_collator(tokenizer, numeric=False):
    def collate(batch):
        width = max(len(item["input_ids"]) for item in batch)
        ids, attention, labels, masks = [], [], [], []
        for item in batch:
            n = len(item["input_ids"])
            pad = width - n
            ids.append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
            attention.append([1] * n + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
            if numeric:
                masks.append(item["numeric_mask"] + [False] * pad)
        result = dict(input_ids=torch.tensor(ids), attention_mask=torch.tensor(attention),
                      labels=torch.tensor(labels))
        if numeric:
            result["numeric_mask"] = torch.tensor(masks, dtype=torch.bool)
        return result
    return collate


class NumericReplayTrainer(Trainer):
    """Same completion-only SFT, with result digits weighted 1.8x during repair."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        numeric = inputs.pop("numeric_mask")
        outputs = model(**inputs, use_cache=False)
        active = labels[:, 1:] != -100
        per_token = F.cross_entropy(outputs.logits[:, :-1, :][active].float(),
                                    labels[:, 1:][active], reduction="none")
        weights = 1.0 + 0.8 * numeric[:, 1:][active].float()
        loss = (per_token * weights).sum() / weights.sum()
        return (loss, outputs) if return_outputs else loss


class LocalCheckpoints(TrainerCallback):
    """Full optimizer/scheduler/RNG checkpoints and a local recovery zip."""
    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()
        self.directory = Path(args.output_dir)
        clock = self.directory / "clock.json"
        import json
        self.prior = json.loads(clock.read_text())["seconds"] if clock.exists() else 0.0

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in (1, state.max_steps):
            control.should_save = True
        return control

    def record(self, state):
        write_json(self.directory / "clock.json", {"seconds": self.prior + time.monotonic() - self.started})
        write_json(self.directory / "history.json", state.log_history)

    def on_save(self, args, state, control, **kwargs):
        checkpoint = self.directory / f"checkpoint-{state.global_step}"
        assert adapter_ok(checkpoint), f"Adapter was not saved in {checkpoint}"
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
            assert (checkpoint / name).is_file(), f"Missing resumable state: {checkpoint / name}"
        write_json(checkpoint / "_complete.json", {"step": state.global_step})
        self.record(state)
        recovery_zip()

    def on_train_end(self, args, state, control, **kwargs):
        self.record(state)


def finalize_trainer(trainer, tokenizer, directory, settings):
    import json
    directory = Path(directory)
    # Only LoRA weights/tokenizer are saved here, not merged model weights.
    trainer.save_model(str(directory / "adapter"))
    tokenizer.save_pretrained(str(directory / "adapter"))
    assert adapter_ok(directory / "adapter")
    write_json(directory / "history.json", trainer.state.log_history)
    seconds = json.loads((directory / "clock.json").read_text())["seconds"]
    write_json(directory / "stats.json", {
        "stage": directory.name, "trainable_parameters": assert_trainable(trainer.model),
        "seconds": seconds, "gpu": torch.cuda.get_device_name(),
        "optimizer_steps": trainer.state.global_step, "settings": settings,
        "training_arguments": trainer.args.to_dict(),
    })
    write_json(directory / "complete.json", {"adapter_sha256": adapter_hash(directory / "adapter")})
    recovery_zip()


def checkpointed_grpo_config(*args, **kwargs):
    # The original anchor uses the starter kit's exact GRPO settings.
    # Alter saving/logging only, not the training objective or sampling.
    kwargs.update(save_strategy="steps", save_steps=25, save_total_limit=3,
                  save_only_model=False, report_to="none")
    from dataclasses import fields
    if "max_prompt_length" not in {f.name for f in fields(GRPOConfig)}:
        kwargs.pop("max_prompt_length", None)
    return GRPOConfig(*args, **kwargs)


class AnchorGRPOTrainer(GRPOTrainer):
    """Adds resume/saving to the winning notebook's original starter trainer."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert_trainable(self.model)
        self.add_callback(LocalCheckpoints())

    def train(self, *args, **kwargs):
        directory = Path(self.args.output_dir)
        checkpoint = latest_checkpoint(directory)
        print("Anchor GRPO resume:", checkpoint or "new training", flush=True)
        kwargs["resume_from_checkpoint"] = checkpoint
        result = super().train(*args, **kwargs)
        tokenizer = getattr(self, "processing_class", None)
        if tokenizer is None:
            tokenizer = self.tokenizer
        finalize_trainer(self, tokenizer, directory, {"parent": "anchor_sft", "steps": 100})
        return result


def sft(stage, parent=None, replay=False):
    if stage_done(stage):
        print(stage, "already complete", flush=True)
        return
    directory = ROOT / stage
    directory.mkdir(exist_ok=True)
    rows = training_rows()
    model, tokenizer, bf16 = load_policy(parent)
    tokenizer.padding_side = "right"
    model.config.use_cache = False
    examples = tokenize_rows(rows, tokenizer)
    epochs, lr = (2, 3e-5) if replay else (12, 2e-4)
    ids = list(range(len(rows)))
    if replay:
        scores = pd.read_csv(ROOT / "reports" / "anchor_training_mining.csv", dtype={"id": str})
        assert scores["id"].tolist() == [row["id"] for row in rows]
        hard = set(scores.loc[scores["hard"], "id"])
        missed = set(scores.loc[~scores["correct"], "id"])
        # Replay ALL rows, plus 2x extra for each high-risk row and 4x for misses.
        ids += [i for i, r in enumerate(rows) if r["id"] in hard for _ in range(2)]
        ids += [i for i, r in enumerate(rows) if r["id"] in missed for _ in range(4)]
        # Keep exact replay indices in the archive for reproducibility.
        write_json(directory / "replay_ids.json", [rows[i]["id"] for i in ids])
        print(f"Replay: {len(rows)} original + {len(ids)-len(rows)} repeated training rows; "
              f"{len(hard)} high-risk, {len(missed)} greedy misses", flush=True)
    samples = [examples[i] for i in ids]
    if not replay:
        # Match the winning SFT dataset (no extra mask column).
        samples = [{k: v for k, v in e.items() if k != "numeric_mask"} for e in samples]
    args = TrainingArguments(
        output_dir=str(directory), num_train_epochs=epochs,
        per_device_train_batch_size=8, gradient_accumulation_steps=4,
        learning_rate=lr, warmup_ratio=0.05, fp16=not bf16, bf16=bf16,
        label_names=["labels"], logging_steps=25,
        save_strategy="steps", save_steps=25 if replay else 50,
        save_total_limit=3, save_only_model=False,
        remove_unused_columns=not replay, report_to="none", seed=SEED,
    )
    trainer_class = NumericReplayTrainer if replay else Trainer
    trainer = trainer_class(
        model=model, args=args, train_dataset=Dataset.from_list(samples),
        data_collator=make_collator(tokenizer, numeric=replay),
        callbacks=[LocalCheckpoints()],
    )
    cp = latest_checkpoint(directory)
    print(f"{stage}: {epochs} epochs, lr {lr:g}; resume={cp or 'new'}", flush=True)
    trainer.train(resume_from_checkpoint=cp)
    finalize_trainer(trainer, tokenizer, directory, {
        "parent": str(parent) if parent else "frozen base", "epochs": epochs,
        "rows_per_epoch": len(ids), "lr": lr, "numeric_result_weight": 1.8 if replay else 1.0,
    })
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


def anchor():
    if stage_done("anchor_grpo"):
        print("Using saved winning GRPO adapter:", ANCHOR, flush=True)
        return
    sft("anchor_sft")
    subprocess.run(
        [sys.executable, "-u", str(ROOT / "anchor_grpo.py"), "train", "--data", "train.csv",
         "--steps", "100", "--lr", "2e-5", "--output", str(ROOT / "anchor_grpo")],
        cwd=ROOT, check=True,
    )
    # Some starter releases put Trainer checkpoints in a subdirectory of
    # --output while saving the deployable adapter at --output/adapter.
    # Accept that layout without changing the original training settings.
    if not stage_done("anchor_grpo"):
        import shutil
        directory = ROOT / "anchor_grpo"
        assert adapter_ok(ANCHOR), "The starter did not save the winning adapter."
        for name in ("history.json", "stats.json", "clock.json"):
            if not (directory / name).exists():
                found = next(iter(directory.glob(f"*/{name}")), None)
                if found:
                    shutil.copy2(found, directory / name)
        write_json(directory / "complete.json", {"adapter_sha256": adapter_hash(ANCHOR)})
        recovery_zip()
    assert stage_done("anchor_grpo"), "Anchor GRPO did not finish correctly."


@torch.inference_mode()
def numeric_surprisal(model, tokenizer, rows):
    """Gold-completion teacher-forced loss, only on training answer/step digits."""
    tokenizer.padding_side = "right"
    examples = tokenize_rows(rows, tokenizer)
    collate = make_collator(tokenizer, numeric=True)
    out = []
    model.eval()
    for start in range(0, len(rows), 8):
        batch = {k: v.to(model.device) for k, v in collate(examples[start:start+8]).items()}
        labels, mask = batch.pop("labels"), batch.pop("numeric_mask")[:, 1:]
        logits = model(**batch, use_cache=False).logits[:, :-1, :]
        losses = F.cross_entropy(logits[mask].float(), labels[:, 1:][mask], reduction="none")
        counts = mask.sum(dim=1).tolist()
        for values in losses.split(counts):
            mean, worst = values.mean().item(), values.max().item()
            out.append((mean, worst, 0.4 * mean + 0.6 * worst))
        if start % 400 == 0:
            print(f"Numeric loss: {start}/{len(rows)}", flush=True)
    return out


@torch.inference_mode()
def generate_training(model, tokenizer, rows, samples=1, sampling=False):
    """Batched rollouts for TRAINING ONLY, never used on validation/test."""
    tokenizer.padding_side = "left"
    model.eval()
    size = 16 if samples == 1 else 6
    for start in range(0, len(rows), size):
        batch = rows[start:start+size]
        prompts = [tokenizer.apply_chat_template(
            worked_messages(r["expression"]), tokenize=False, add_generation_prompt=True,
        ) for r in batch]
        tokens = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        options = dict(do_sample=sampling, num_beams=1, num_return_sequences=samples,
                       max_new_tokens=128, use_cache=True, pad_token_id=tokenizer.pad_token_id)
        if sampling:
            options.update(temperature=TEMPERATURE, top_p=1.0, top_k=0)
        generated = model.generate(**tokens, **options)
        texts = tokenizer.batch_decode(generated[:, tokens["input_ids"].shape[1]:], skip_special_tokens=True)
        assert len(texts) == len(batch) * samples
        for i, r in enumerate(batch):
            yield r, texts[i*samples:(i+1)*samples]
        if start % (size * 20) == 0:
            print(f"Training rollouts: {start}/{len(rows)} prompts x {samples}", flush=True)


def top_per_form(df):
    return set(df.sort_values(["risk", "id"], ascending=[False, True]).groupby(
        "form", sort=True).head(HARD_PER_FORM)["id"])


def mine():
    import json
    directory = ROOT / "reports"
    directory.mkdir(exist_ok=True)
    path = directory / "anchor_training_mining.csv"
    marker = directory / "mining_complete.json"
    if path.exists() and marker.exists() and json.loads(marker.read_text())["anchor_sha256"] == adapter_hash(ANCHOR):
        print("Training mining already complete", flush=True)
        return
    started = time.monotonic()
    rows = training_rows()
    model, tokenizer, _ = load_policy(ANCHOR, trainable=False)
    print("Mining the weakest numeric tokens on all 1,800 training rows...", flush=True)
    scores = numeric_surprisal(model, tokenizer, rows)
    records = []
    for (r, texts), (mean, worst, risk) in zip(generate_training(model, tokenizer, rows), scores):
        pred = parse_answer(texts[0])
        records.append(dict(id=r["id"], expression=r["expression"], difficulty=r["difficulty"],
                            form=r["form"], answer=r["answer"], predicted=pred,
                            correct=pred == r["answer"], mean_numeric_nll=mean,
                            worst_numeric_nll=worst, risk=risk, completion=texts[0]))
    df = pd.DataFrame(records)
    assert len(df) == 1800
    df["hard"] = df["id"].isin(top_per_form(df))
    df.to_csv(path, index=False)
    write_json(marker, {"anchor_sha256": adapter_hash(ANCHOR), "seconds": time.monotonic()-started,
                        "greedy_correct": int(df["correct"].sum()), "high_risk": int(df["hard"].sum())})
    print(df.groupby("form")[["correct", "hard"]].sum().to_string(), flush=True)
    recovery_zip()


EQ = re.compile(r"^\s*(-?\d+)\s*([+*\-])\s*(-?\d+)\s*=\s*(-?\d+)\s*$")


def equations(text):
    # Normalize whitespace, and compare integer triples to the provided training trace.
    result = []
    for line in text.splitlines():
        m = EQ.fullmatch(line)
        if m:
            a, op, b, c = m.groups()
            result.append((int(a), op, int(b), int(c)))
    return result


def process_score(completion, trace):
    expected, actual = equations(trace), equations(completion)
    prefix = 0
    for a, b in zip(expected, actual):
        if a != b:
            break
        prefix += 1
    return 0.15 * prefix / max(1, len(expected))


def completion_text(c):
    return c if isinstance(c, str) else c[0]["content"]


def answer_reward(completions, answer, **kwargs):
    rewards = []
    for c, target in zip(completions, answer):
        pred = parse_answer(completion_text(c))
        rewards.append(1.0 if pred == int(target) else (0.1 if pred not in (None, -999999) else 0.0))
    return rewards


def process_reward(completions, trace, **kwargs):
    return [process_score(completion_text(c), t) for c, t in zip(completions, trace)]


def screen():
    """Post-replay screening: sample only training prompts to find mixed rewards."""
    import json
    directory = ROOT / "reports"
    marker = directory / "screen_complete.json"
    pool = ROOT / "grpo_training_ids.json"
    if marker.exists() and pool.exists() and json.loads(marker.read_text())["replay_sha256"] == adapter_hash(REPLAY):
        print("Training rollout screening already complete", flush=True)
        return
    started = time.monotonic()
    rows = training_rows()
    old = pd.read_csv(directory / "anchor_training_mining.csv", dtype={"id": str})
    old_misses = set(old.loc[~old["correct"], "id"])
    model, tokenizer, _ = load_policy(REPLAY, trainable=False)
    scores = numeric_surprisal(model, tokenizer, rows)
    df = pd.DataFrame([dict(id=r["id"], form=r["form"], risk=s[2],
                            mean_numeric_nll=s[0], worst_numeric_nll=s[1])
                       for r, s in zip(rows, scores)])
    hard = top_per_form(df)
    # Balanced non-hard retention; use a fixed seed and only train rows.
    rng = random.Random(SEED)
    retention = set()
    for _, group in df.groupby("form"):
        remaining = sorted(set(group["id"]) - hard)
        retention.update(rng.sample(remaining, min(40, len(remaining))))
    candidate_ids = hard | retention | old_misses
    candidates = [r for r in rows if r["id"] in candidate_ids]
    records, sample_records = [], []
    print(f"Screening {len(candidates)} training prompts, {SCREEN_GROUP} sampled completions each", flush=True)
    for r, texts in generate_training(model, tokenizer, candidates, SCREEN_GROUP, sampling=True):
        predictions = [parse_answer(t) for t in texts]
        n_correct = sum(p == r["answer"] for p in predictions)
        scores = [a + p for a, p in zip(answer_reward(texts, [r["answer"]]*len(texts)),
                                         process_reward(texts, [r["trace"]]*len(texts)))]
        records.append(dict(id=r["id"], expression=r["expression"], form=r["form"],
                            correct_rollouts=n_correct, group_size=SCREEN_GROUP,
                            mixed_exact=0 < n_correct < SCREEN_GROUP, reward_std=float(np.std(scores)),
                            in_high_risk_pool=r["id"] in hard))
        for n, (pred, text, score) in enumerate(zip(predictions, texts, scores)):
            sample_records.append(dict(id=r["id"], sample=n, predicted=pred, reward=score, completion=text))
    pd.DataFrame(records).to_csv(directory / "grpo_training_screen.csv", index=False)
    pd.DataFrame(sample_records).to_csv(directory / "grpo_screen_completions.csv", index=False)
    df.to_csv(directory / "post_replay_numeric_loss.csv", index=False)
    # Keep every screened prompt once. Prioritize useful mixed-reward groups
    # while retaining lower-risk and all-wrong examples.
    ids = [r["id"] for r in candidates]
    for r in records:
        repeats = 8 if r["mixed_exact"] else (4 if r["correct_rollouts"] == 0 else 0)
        if r["id"] in old_misses:
            repeats += 4
        ids.extend([r["id"]] * repeats)
    rng.shuffle(ids)
    write_json(pool, ids)
    mixed = sum(r["mixed_exact"] for r in records)
    write_json(marker, {"replay_sha256": adapter_hash(REPLAY), "seconds": time.monotonic()-started,
                        "candidate_prompts": len(candidates), "screen_group": SCREEN_GROUP,
                        "mixed_exact_groups": mixed, "weighted_grpo_rows": len(ids)})
    print(f"Mixed exact-reward groups: {mixed}/{len(candidates)}; GRPO pool: {len(ids)} rows", flush=True)
    recovery_zip()


def refine_settings(directory, bf16):
    from dataclasses import fields
    # Low LR, standard group-normalized policy-gradient updates. No penalty
    # toward the *unadapted* base (TRL's default reference for PEFT).
    settings = dict(
        output_dir=str(directory), max_steps=REFINE_STEPS,
        per_device_train_batch_size=GROUP, gradient_accumulation_steps=2,
        num_generations=GROUP, max_prompt_length=256, max_completion_length=128,
        learning_rate=1e-5, warmup_ratio=0.05, max_grad_norm=0.5,
        temperature=TEMPERATURE, beta=0.0, epsilon=0.2,
        fp16=not bf16, bf16=bf16, seed=SEED, report_to="none",
        logging_steps=5, logging_first_step=True,
        save_strategy="steps", save_steps=30, save_total_limit=3, save_only_model=False,
        remove_unused_columns=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # Optional knobs vary across starter-kit TRL releases; do not change the
    # core GRPO settings based on validation or the leaderboard.
    optional = dict(top_p=1.0, top_k=0, num_iterations=1, scale_rewards=True,
                    loss_type="grpo", use_vllm=False, log_completions=False)
    supported = {f.name for f in fields(GRPOConfig)}
    settings.update({k: v for k, v in optional.items() if k in supported})
    # Recent TRL releases removed max_prompt_length; all actual prompts are
    # independently checked <=256 tokens by tokenize_rows.
    if "max_prompt_length" not in supported:
        settings.pop("max_prompt_length")
    return settings


def refine_grpo():
    import inspect
    import json
    from dataclasses import fields
    if stage_done("refine_grpo"):
        print("Refined GRPO already complete", flush=True)
        return
    directory = ROOT / "refine_grpo"
    directory.mkdir(exist_ok=True)
    rows = {r["id"]: r for r in training_rows()}
    pool = json.loads((ROOT / "grpo_training_ids.json").read_text())
    assert all(i in rows for i in pool)
    dataset = Dataset.from_list([{
        "prompt": worked_messages(rows[i]["expression"]), "answer": rows[i]["answer"],
        "trace": rows[i]["trace"],
    } for i in pool])
    model, tokenizer, bf16 = load_policy(REPLAY)
    tokenizer.padding_side = "left"
    settings = refine_settings(directory, bf16)
    args = GRPOConfig(**settings)
    param = "processing_class" if "processing_class" in inspect.signature(GRPOTrainer).parameters else "tokenizer"
    trainer = GRPOTrainer(model=model, args=args, train_dataset=dataset,
                          reward_funcs=[answer_reward, process_reward],
                          callbacks=[LocalCheckpoints()], **{param: tokenizer})
    checkpoint = latest_checkpoint(directory)
    print(f"Refined GRPO: {REFINE_STEPS} steps, groups of {GROUP}, resume={checkpoint or 'new'}", flush=True)
    trainer.train(resume_from_checkpoint=checkpoint)
    finalize_trainer(trainer, tokenizer, directory, settings)


def preflight():
    import importlib
    import inspect
    import json
    import tempfile
    from run3_common import sha256
    stamp = ROOT / "preflight_complete.json"
    fingerprint = {name: sha256(ROOT / name) for name in (
        "run3_common.py", "run3_train.py", "run3_report.py", "run3_prompt.py",
        "anchor_grpo.py", "predict_run3.py", "baseline.py", "reward.py",
        "train.csv", "package_versions.json",
    )}
    fingerprint["gpu"] = torch.cuda.get_device_name()
    if stamp.exists() and json.loads(stamp.read_text()) == fingerprint:
        print("Runtime preflight already passed on this configuration.", flush=True)
        return
    print("Preflight: checking the installed starter, tokenizer and GRPO API.", flush=True)
    for module in ("anchor_grpo", "predict_run3", "run3_report"):
        importlib.import_module(module)
    rows = training_rows()
    model, tokenizer, bf16 = load_policy()
    examples = tokenize_rows(rows, tokenizer)
    assert len(examples) == 1800
    tokenizer.padding_side = "right"
    with tempfile.TemporaryDirectory(prefix="run3_preflight_") as temp:
        # Check the real trainable LoRA adapter's save/load format.
        model.save_pretrained(temp)
        assert adapter_ok(temp), "The PEFT version produced an incompatible adapter configuration."
        # Check actual completion-only loss, numerical stability and backward.
        trainer = NumericReplayTrainer(
            model=model, args=TrainingArguments(output_dir=temp, report_to="none",
                fp16=not bf16, bf16=bf16, per_device_train_batch_size=2,
                remove_unused_columns=False, label_names=["labels"]),
            train_dataset=Dataset.from_list(examples[:2]),
            data_collator=make_collator(tokenizer, numeric=True),
        )
        batch = {k: v.to(model.device) for k, v in make_collator(tokenizer, True)(examples[:2]).items()}
        loss = trainer.compute_loss(model, batch)
        assert torch.isfinite(loss), "Non-finite SFT loss during preflight."
        loss.backward()
        model.zero_grad(set_to_none=True)
        del trainer, loss, batch
        gc.collect()
        torch.cuda.empty_cache()
        # A single disposable GRPO optimizer step exercises actual generation,
        # reward evaluation, loss and backwards with the installed TRL version.
        # It is not a candidate model and no smoke-test weights are retained.
        tokenizer.padding_side = "left"
        settings = refine_settings(temp, bf16)
        settings.update(max_steps=1, save_strategy="no", logging_steps=1)
        dataset = Dataset.from_list([
            {"prompt": worked_messages(r["expression"]), "answer": r["answer"], "trace": r["trace"]}
            for r in rows[:8]
        ])
        param = "processing_class" if "processing_class" in inspect.signature(GRPOTrainer).parameters else "tokenizer"
        grpo = GRPOTrainer(model=model, args=GRPOConfig(**settings), train_dataset=dataset,
                           reward_funcs=[answer_reward, process_reward], **{param: tokenizer})
        print("Preflight: one disposable training-only GRPO step.", flush=True)
        grpo.train()
        del grpo
    write_json(stamp, fingerprint)
    print("Preflight passed: imports, 1,800 traces, tokenizer, SFT backward and GRPO smoke step.", flush=True)


if __name__ == "__main__":
    assert torch.cuda.is_available(), "Use a CUDA GPU runtime."
    operation = sys.argv[1]
    {
        "preflight": preflight,
        "anchor": anchor,
        "mine": mine,
        "replay": lambda: sft("replay_sft", parent=ANCHOR, replay=True),
        "screen": screen,
        "grpo": refine_grpo,
    }[operation]()
