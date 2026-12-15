"""Local checkpointing, reproducibility and starter-kit integration."""
import ast
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

ROOT = Path(__file__).resolve().parent
RUN_NAME = "Run 3"
SEED = 42
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
N_PARAMS = 811_008
HARD_PER_FORM = 75
GROUP = 8
SCREEN_GROUP = 4
REFINE_STEPS = 120
RESUME_ZIP = ROOT.parent.parent / "Run 3 - resume.zip"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_ok(directory):
    p = Path(directory)
    try:
        c = json.loads((p / "adapter_config.json").read_text())
    except (OSError, ValueError):
        return False
    weights = [p / "adapter_model.safetensors", p / "adapter_model.bin"]
    return (
        any(w.is_file() and w.stat().st_size > 0 for w in weights)
        and c.get("base_model_name_or_path") == MODEL_ID
        and c.get("peft_type") == "LORA"
        and c.get("r") == 12
        and c.get("lora_alpha") == 24
        and set(c.get("target_modules", [])) == {"q_proj", "v_proj"}
        and c.get("bias", "none") == "none"
        and c.get("lora_dropout", 0) == 0
        and not c.get("modules_to_save")
    )


def adapter_hash(directory):
    p = Path(directory)
    assert adapter_ok(p), f"Invalid or incomplete rank-12 adapter: {p}"
    w = p / "adapter_model.safetensors"
    if not w.is_file():
        w = p / "adapter_model.bin"
    return sha256(w)


def assert_trainable(model):
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    count = sum(p.numel() for _, p in trainable)
    assert count == N_PARAMS, f"Expected {N_PARAMS:,} trainable parameters, got {count:,}"
    assert all(".lora_A." in n or ".lora_B." in n for n, _ in trainable), (
        "A non-LoRA parameter is trainable."
    )
    return count


def stage_done(stage):
    p = ROOT / stage
    return (p / "complete.json").is_file() and adapter_ok(p / "adapter")


def copy_adapter(source, destination):
    source, destination = Path(source), Path(destination)
    assert adapter_ok(source), f"Invalid rank-12 Q/V adapter: {source}"
    tmp = destination.with_name(destination.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(source, tmp, ignore=shutil.ignore_patterns(
        "optimizer.pt", "scheduler.pt", "rng_state*.pth", "scaler.pt",
        "trainer_state.json", "training_args.bin", "_complete.json",
    ))
    if destination.exists():
        shutil.rmtree(destination)
    tmp.replace(destination)


def complete_checkpoint(p):
    return (
        p.is_dir() and (p / "_complete.json").is_file()
        and adapter_ok(p)
        and all((p / f).is_file() for f in
                ["optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"])
    )


def latest_checkpoint(directory):
    checkpoints = [
        p for p in Path(directory).glob("checkpoint-*")
        if p.name.removeprefix("checkpoint-").isdigit() and complete_checkpoint(p)
    ]
    return str(max(checkpoints, key=lambda p: int(p.name.split("-")[-1]))) if checkpoints else None


def recovery_zip():
    # No Drive mount. A portable snapshot is atomically refreshed after every save.
    # Include completed checkpoints only; skip the half-written one after a crash.
    tmp = RESUME_ZIP.with_name("Run 3 - resume.tmp.zip")
    with ZipFile(tmp, "w", ZIP_STORED) as z:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file() or p.suffix == ".tmp" or "__pycache__" in p.parts:
                continue
            if any(q.name.endswith("_tmp") for q in p.parents if q != ROOT):
                continue
            cp = next((q for q in p.parents if q.name.startswith("checkpoint-")), None)
            if cp is not None and not complete_checkpoint(cp):
                continue
            z.write(p, p.relative_to(ROOT))
    tmp.replace(RESUME_ZIP)
    print(f"Recovery saved: {RESUME_ZIP} ({RESUME_ZIP.stat().st_size / 2**20:.1f} MiB)", flush=True)


class StarterTransform(ast.NodeTransformer):
    """Modify syntax nodes, not source text; preserves local import scope."""
    def __init__(self, anchor=False):
        self.anchor = anchor
        self.counts = dict(prompt=0, inference_cap=0, warm_start=0,
                           config=0, trainer=0, prompt_cap=0, completion_cap=0)

    def visit_ImportFrom(self, node):
        if node.module == "reward":
            aliases = [a for a in node.names if a.name == "messages"]
            if aliases:
                self.counts["prompt"] += len(aliases)
                remaining = [a for a in node.names if a.name != "messages"]
                replacements = []
                if remaining:
                    replacements.append(ast.ImportFrom(module="reward", names=remaining, level=node.level))
                for a in aliases:
                    replacements.append(ast.ImportFrom(module="run3_prompt",
                        names=[ast.alias(name="worked_messages", asname=a.asname or "messages")], level=0))
                return [ast.copy_location(n, node) for n in replacements]
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        name = node.func.id if isinstance(node.func, ast.Name) else None
        # Only change generation length; preserve the starter's greedy predictor.
        if isinstance(node.func, ast.Attribute) and node.func.attr == "generate":
            for kw in node.keywords:
                if kw.arg == "max_new_tokens" and isinstance(kw.value, ast.Constant) and kw.value.value == 64:
                    kw.value = ast.Constant(value=128)
                    self.counts["inference_cap"] += 1
        if not self.anchor:
            return node
        if name == "get_peft_model":
            if not node.args:
                raise ValueError("Expected the starter's positional model argument.")
            self.counts["warm_start"] += 1
            return ast.copy_location(ast.Call(
                func=ast.Attribute(value=ast.Name(id="_run3_PeftModel", ctx=ast.Load()),
                                   attr="from_pretrained", ctx=ast.Load()),
                args=[node.args[0], ast.Constant(value=str(ROOT / "anchor_sft" / "adapter"))],
                keywords=[ast.keyword(arg="is_trainable", value=ast.Constant(value=True))],
            ), node)
        if name == "GRPOConfig":
            self.counts["config"] += 1
            node.func = ast.Name(id="_run3_checkpointed_config", ctx=ast.Load())
            for kw in node.keywords:
                if kw.arg == "max_prompt_length" and isinstance(kw.value, ast.Constant) and kw.value.value == 128:
                    kw.value = ast.Constant(value=256)
                    self.counts["prompt_cap"] += 1
                if kw.arg == "max_completion_length" and isinstance(kw.value, ast.Constant) and kw.value.value == 64:
                    kw.value = ast.Constant(value=128)
                    self.counts["completion_cap"] += 1
        elif name == "GRPOTrainer":
            self.counts["trainer"] += 1
            node.func = ast.Name(id="_run3_AnchorTrainer", ctx=ast.Load())
        return node


def transform_starter(source, anchor=False):
    transformer = StarterTransform(anchor)
    tree = transformer.visit(ast.parse(source, filename="baseline.py"))
    required = ["prompt", "inference_cap"]
    if anchor:
        required += ["warm_start", "config", "trainer", "prompt_cap", "completion_cap"]
        # Insert module imports AFTER a docstring and all __future__ imports.
        index = 0
        if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
            index = 1
        while index < len(tree.body) and isinstance(tree.body[index], ast.ImportFrom) and tree.body[index].module == "__future__":
            index += 1
        imports = ast.parse(
            "from peft import PeftModel as _run3_PeftModel\n"
            "from run3_train import checkpointed_grpo_config as _run3_checkpointed_config, AnchorGRPOTrainer as _run3_AnchorTrainer\n"
            "from pathlib import Path as _run3_Path\n"
        ).body
        tree.body[index:index] = imports
        # Make the generated script relocatable with the final results ZIP.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "_run3_PeftModel" and node.func.attr == "from_pretrained":
                node.args[1] = ast.parse('str(_run3_Path(__file__).resolve().parent / "anchor_sft" / "adapter")', mode="eval").body
    for key in required:
        if transformer.counts[key] != 1:
            raise RuntimeError(f"Unexpected starter-kit structure for {key}: {transformer.counts[key]} matches (expected one). Use the original course kit.")
    ast.fix_missing_locations(tree)
    filename = "anchor_grpo.py" if anchor else "predict_run3.py"
    compile(tree, filename, "exec")
    result = ast.unparse(tree) + "\n"
    compile(result, filename, "exec")
    return result


def make_starter_scripts():
    # Compile BOTH transformed scripts before writing either. No string-based
    # edits, so nested imports, tabs, docstrings and multiline calls are safe.
    source = (ROOT / "baseline.py").read_text()
    predictor = transform_starter(source)
    anchor = transform_starter(source, anchor=True)
    (ROOT / "predict_run3.py").write_text(predictor)
    (ROOT / "anchor_grpo.py").write_text(anchor)
    print("Starter predictor and anchor GRPO scripts compiled successfully.", flush=True)
