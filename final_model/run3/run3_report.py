"""Validation-only checkpoint selection, one greedy test pass, and report assets."""
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from run3_common import ROOT, N_PARAMS, adapter_ok, adapter_hash, copy_adapter, sha256, write_json, stage_done, complete_checkpoint

REPORT = ROOT / "reports"
REPORT.mkdir(exist_ok=True)
FINAL = ROOT / "final_adapter"
HISTORICAL = [
    ("Frozen base", 95, 42, 3),
    ("Supplied GRPO baseline (100 steps)", 96, 42, 2),
    ("Supplied GRPO baseline (300 steps)", 97, 44, 3),
    ("Previous worked SFT (12 epochs)", 99, 99, 99),
    ("Previous worked SFT + GRPO (100 steps)", 99, 100, 99),
]


def prediction_command(adapter, data, output):
    cmd = [sys.executable, "-u", str(ROOT / "predict_run3.py"), "predict",
           "--data", str(data), "--adapter", str(adapter), "--output", str(output)]
    subprocess.run(cmd, cwd=ROOT, check=True)


def verified_predictions(path, expected_ids):
    pred = pd.read_csv(path, dtype={"id": str})
    assert list(pred.columns) == ["id", "answer"], f"Unexpected prediction schema: {path}"
    assert len(pred) == len(expected_ids) and pred["id"].is_unique
    assert set(pred["id"]) == set(expected_ids)
    values = pd.to_numeric(pred["answer"], errors="raise")
    assert values.notna().all() and values.mod(1).eq(0).all()
    pred["answer"] = values.astype("int64")
    return pred


def evaluate(name, adapter):
    assert adapter_ok(adapter), adapter
    # Validation is read ONLY here, never in the training module.
    labels = pd.read_csv(ROOT / "validation.csv", dtype={"id": str}).rename(columns={"answer": "expected"})
    assert len(labels) == 300 and labels["id"].is_unique
    path = REPORT / f"{name}_validation.csv"
    stamp = REPORT / f"{name}_validation_stamp.json"
    signature = {
        "adapter_sha256": adapter_hash(adapter),
        "validation_sha256": sha256(ROOT / "validation.csv"),
        "predictor_sha256": sha256(ROOT / "predict_run3.py"),
        "prompt_sha256": sha256(ROOT / "run3_prompt.py"),
        "parser_sha256": sha256(ROOT / "reward.py"),
    }
    if not (path.exists() and stamp.exists() and json.loads(stamp.read_text()) == signature):
        prediction_command(adapter, ROOT / "validation.csv", path)
        verified_predictions(path, labels["id"])
        write_json(stamp, signature)
    pred = verified_predictions(path, labels["id"])
    result = labels.merge(pred.rename(columns={"answer": "predicted"}), on="id", validate="one_to_one")
    result["correct"] = result["predicted"].ne(-999999) & result["predicted"].eq(result["expected"])
    result["form"] = result["expression"].str.replace(r"\d+", "n", regex=True)
    # Preserve the starter's raw completion file; attach text to the analysis
    # table when its field names are present.
    trace_path = path.with_suffix(".jsonl")
    if trace_path.exists():
        traces = pd.read_json(trace_path, lines=True, dtype={"id": str})
        text_col = next((c for c in ("completion", "response", "text", "output", "generated_text") if c in traces), None)
        if "id" in traces and text_col and traces["id"].is_unique:
            result = result.merge(traces[["id", text_col]].rename(columns={text_col: "completion"}),
                                  on="id", how="left", validate="one_to_one")
    result.to_csv(REPORT / f"{name}_validation_details.csv", index=False)
    result.loc[~result["correct"]].to_csv(REPORT / f"{name}_validation_errors.csv", index=False)
    print(f"\n{name}: {int(result['correct'].sum())}/300 ({result['correct'].mean():.2%})")
    print(result.groupby(["difficulty", "form"])["correct"].agg(["sum", "count"]).to_string())
    return result


def benchmark_rows(name, result, eligible):
    records = []
    for difficulty in ["overall", "easy", "medium", "hard"]:
        group = result if difficulty == "overall" else result[result["difficulty"] == difficulty]
        records.append(dict(stage=name, split=difficulty, correct=int(group["correct"].sum()),
                            total=len(group), accuracy=float(group["correct"].mean()), eligible=eligible,
                            source="Run 3 measured validation"))
    return records


def select():
    evaluated = []
    # History and supervised-only checkpoints are report comparisons, not
    # final-candidate eligibility. All eligible adapters have completed GRPO.
    paths = [
        ("anchor_sft", ROOT / "anchor_sft" / "adapter", False),
        ("anchor_grpo", ROOT / "anchor_grpo" / "adapter", True),
        ("replay_sft", ROOT / "replay_sft" / "adapter", False),
        ("refine_grpo_step60", ROOT / "refine_grpo" / "checkpoint-60", True),
        ("refine_grpo_final", ROOT / "refine_grpo" / "adapter", True),
    ]
    for name, path, eligible in paths:
        if adapter_ok(path):
            evaluated.append((name, path, eligible, evaluate(name, path)))
    assert any(name == "anchor_grpo" for name, *_ in evaluated)
    assert any(name == "refine_grpo_final" for name, *_ in evaluated)
    assert any(name == "replay_sft" for name, *_ in evaluated)

    # Select exactly ONE complete adapter before loading any test question.
    # Stable order: on a validation tie, retain the earlier GRPO checkpoint.
    candidates = [item for item in evaluated if item[2]]
    name, path, _, results = max(candidates, key=lambda item: int(item[3]["correct"].sum()))
    signature = adapter_hash(path)
    old_test_stamp = REPORT / "test_stamp.json"
    if old_test_stamp.exists():
        assert json.loads(old_test_stamp.read_text())["adapter_sha256"] == signature, (
            "Test predictions already exist for a different selection. Do not retune using the test."
        )
    if not adapter_ok(FINAL) or adapter_hash(FINAL) != signature:
        copy_adapter(path, FINAL)
    write_json(ROOT / "selected_model.json", {
        "stage": name, "source_path": str(path.relative_to(ROOT)),
        "adapter_sha256": signature, "validation_correct": int(results["correct"].sum()),
        "validation_total": 300, "validation_accuracy": float(results["correct"].mean()),
        "trainable_parameters": N_PARAMS,
        "selection": "Highest overall validation exact match among GRPO-trained checkpoints; earlier checkpoint on tie.",
        "test_inference": "One fixed-prompt greedy completion, at most 128 new tokens; starter answer parser.",
    })
    summary, forms = [], []
    for stage, _, eligible, result in evaluated:
        summary.extend(benchmark_rows(stage, result, eligible))
        for (difficulty, form), group in result.groupby(["difficulty", "form"]):
            forms.append(dict(stage=stage, difficulty=difficulty, form=form,
                              correct=int(group["correct"].sum()), total=len(group),
                              accuracy=float(group["correct"].mean())))
    pd.DataFrame(summary).to_csv(REPORT / "validation_benchmarks.csv", index=False)
    pd.DataFrame(forms).to_csv(REPORT / "validation_by_expression.csv", index=False)
    old_rows = []
    for stage, easy, medium, hard in HISTORICAL:
        for split, n, total in [("overall", easy+medium+hard, 300), ("easy", easy, 100),
                                 ("medium", medium, 100), ("hard", hard, 100)]:
            old_rows.append(dict(stage=stage, split=split, correct=n, total=total, accuracy=n/total,
                                 source="Executed attached project2 DL notebook (Tesla T4); historical, not rerun"))
    pd.DataFrame(old_rows).to_csv(REPORT / "historical_benchmarks.csv", index=False)
    results.to_csv(REPORT / "selected_validation_details.csv", index=False)
    results.loc[~results["correct"]].to_csv(REPORT / "selected_validation_failures.csv", index=False)
    results.loc[results["correct"]].groupby("form").head(2).to_csv(
        REPORT / "representative_validation_successes.csv", index=False)
    print("\nValidation-selected adapter:", name)
    print(pd.DataFrame(summary).pivot(index="stage", columns="split", values="accuracy").to_string())
    print(f"Selected {int(results['correct'].sum())}/300 = {results['correct'].mean():.2%}")
    return name


def submit():
    selection = json.loads((ROOT / "selected_model.json").read_text())
    assert adapter_hash(FINAL) == selection["adapter_sha256"]
    sample = pd.read_csv(ROOT / "sample_submission.csv", dtype={"id": str})
    assert list(sample.columns) == ["id", "answer"] and len(sample) == 600 and sample["id"].is_unique
    prediction_path = REPORT / "test_predictions.csv"
    stamp_path = REPORT / "test_stamp.json"
    signature = {
        "adapter_sha256": adapter_hash(FINAL),
        "test_sha256": sha256(ROOT / "test.csv"),
        "predictor_sha256": sha256(ROOT / "predict_run3.py"),
        "prompt_sha256": sha256(ROOT / "run3_prompt.py"),
        "parser_sha256": sha256(ROOT / "reward.py"),
    }
    if stamp_path.exists():
        assert json.loads(stamp_path.read_text()) == signature, "Refusing to reuse a different test model."
        predictions = verified_predictions(prediction_path, sample["id"])
    else:
        # This is the ONLY test-generation call. The starter inference code,
        # fixed prompt and fixed parser are the same for every test row.
        prediction_command(FINAL, ROOT / "test.csv", prediction_path)
        predictions = verified_predictions(prediction_path, sample["id"])
        write_json(stamp_path, signature)
    submission = sample[["id"]].merge(predictions, on="id", how="left", validate="one_to_one")
    submission[["id", "answer"]].to_csv(ROOT / "Run 3.csv", index=False)
    print("Run 3.csv:", len(submission), "rows")
    print("Unparsed outputs:", int(submission["answer"].eq(-999999).sum()))


def plots_and_summary():
    stages = ["anchor_sft", "anchor_grpo", "replay_sft", "refine_grpo"]
    stats = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for stage in stages:
        p = ROOT / stage
        if (p / "stats.json").exists():
            stats[stage] = json.loads((p / "stats.json").read_text())
        if not (p / "history.json").exists():
            continue
        history = pd.DataFrame(json.loads((p / "history.json").read_text()))
        history.to_csv(REPORT / f"{stage}_training_history.csv", index=False)
        if "step" not in history:
            continue
        if "sft" in stage and "loss" in history:
            rows = history.dropna(subset=["loss", "step"])
            axes[0].plot(rows["step"], rows["loss"], label=stage)
        if "grpo" in stage:
            key = next((x for x in ("reward", "rewards/answer_reward/mean", "rewards/answer_reward", "mean_reward")
                        if x in history and history[x].notna().any()), None)
            if key:
                rows = history.dropna(subset=[key, "step"])
                axes[1].plot(rows["step"], rows[key], label=f"{stage} ({key})")
    axes[0].set(title="Supervised training loss", xlabel="Optimizer step", ylabel="Loss")
    axes[1].set(title="GRPO training reward", xlabel="Optimizer step", ylabel="Mean training reward")
    for ax in axes:
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend(fontsize=8)
    if not axes[1].lines:
        axes[1].text(0.5, 0.5, "See raw trainer logs (reward key unavailable)", ha="center", transform=axes[1].transAxes)
    fig.tight_layout()
    fig.savefig(REPORT / "training_curves.png", dpi=180, bbox_inches="tight")
    axes[1].figure.savefig(REPORT / "training_reward.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    benches = pd.read_csv(REPORT / "validation_benchmarks.csv")
    by_stage = benches.pivot(index="stage", columns="split", values="accuracy")
    cols = ["overall", "easy", "medium", "hard"]
    ax = (100 * by_stage[cols]).plot.bar(figsize=(11, 4.5), width=0.8, rot=20)
    ax.set_ylabel("Validation exact-match accuracy (%)")
    ax.set_ylim(0, 104)
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    ax.figure.savefig(REPORT / "validation_accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(ax.figure)
    scores = by_stage["overall"]
    selection = json.loads((ROOT / "selected_model.json").read_text())
    write_json(REPORT / "run_summary.json", {
        **selection,
        "parent_validation_accuracy": float(scores["anchor_grpo"]),
        "post_replay_accuracy": float(scores["replay_sft"]),
        "refined_grpo_accuracy": float(scores["refine_grpo_final"]),
        "GRPO_delta_after_replay_percentage_points":
            float(100 * (scores["refine_grpo_final"] - scores["replay_sft"])),
        "selected_delta_vs_parent_percentage_points":
            float(100 * (selection["validation_accuracy"] - scores["anchor_grpo"])),
        "actual_stage_stats": stats,
        "training_seconds_this_run": sum(s.get("seconds", 0) for s in stats.values()),
        "historical_metrics_file": "reports/historical_benchmarks.csv",
        "training_and_screening_only_from": "train.csv",
        "inference_max_new_tokens": 128,
    })


def package():
    assert (ROOT / "Run 3.csv").is_file()
    plots_and_summary()
    # Bundle actual artifacts, all scripts, exact supplied data, latest full
    # checkpoints, training logs, validation analyses, and selected adapter.
    output = ROOT.parent.parent / "Run 3.zip"
    tmp = output.with_name("Run 3.tmp.zip")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".tmp":
                continue
            cp = next((q for q in p.parents if q.name.startswith("checkpoint-")), None)
            if cp is not None and not complete_checkpoint(cp):
                continue
            z.write(p, Path("Run 3") / p.relative_to(ROOT))
    tmp.replace(output)
    print(f"Full results archive: {output} ({output.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "validate_anchor":
        evaluate("anchor_grpo", ROOT / "anchor_grpo" / "adapter")
        if stage_done("anchor_sft"):
            evaluate("anchor_sft", ROOT / "anchor_sft" / "adapter")
    elif action == "validate_replay":
        evaluate("replay_sft", ROOT / "replay_sft" / "adapter")
    else:
        {"select": select, "submit": submit, "package": package}[action]()
