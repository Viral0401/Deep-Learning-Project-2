# Deep Learning Project 2: Integer Arithmetic

Viral Dalal, Shashwat Shah, Aditya Patil  
NYU CS-GY 6953 Deep Learning, Fall 2026, Project 2  
Kaggle team: **Gulab Jamun** · Base model: `Qwen/Qwen2.5-0.5B-Instruct`  
[Report](report/Project%202%20Report.pdf)

| Model | Val (300) | Public | Private | Params | GPU |
|---|---|---|---|---|---|
| Frozen base (starter prompt) | 46.7% | – | – | 0 | T4 |
| Starter GRPO baseline | 47.0% | 0.46 | – | 540,672 | T4 |
| Final: worked-solution SFT + GRPO (pick 1) | 298/300 (99.3%) | 0.99444 | 0.99523 | 811,008 | T4 (FP16) |
| v3: self-distillation SFT + GRPO (pick 2) | 298/300 (99.3%) | 0.98333 | 0.98095 | 811,008 | L4 (BF16) |

Params counts trainable parameters.

## Final model (pick 1)

LoRA rank 12, alpha 24, targets `q_proj` and `v_proj` in all 24 layers: 811,008 trainable parameters, below the 1M limit. Seed 42.

SFT runs for 12 epochs (learning rate 2e-4, effective batch 32) on worked solutions for the 1,800 training questions. A script writes step-by-step solutions from training expressions and labels; each solution is retained only if it ends in the provided label. Then 100 GRPO steps use the starter recipe: rewards 1/0.1/0, G=4, temperature 0.9, beta 0.02, learning rate 2e-5, and 128-token completions.

Inference uses one greedy completion, at most 128 new tokens, a fixed prompt, and the provided parser. `final_model/run3/selected_model.json` selects `anchor_grpo`; its adapter weights match `final_adapter/`. Later replay/refinement experiments are recorded in the reports but were not selected.

From the repository root on a T4 GPU runtime, reproduce `final_model/submission_worked_grpo.csv` with the saved adapter and predictor:

```bash
python -m pip install -r requirements.txt
mkdir -p reproduced
PYTHONPATH="$PWD" python final_model/run3/predict_run3.py predict \
  --data data/test.csv \
  --adapter final_model/run3/final_adapter \
  --output reproduced/submission_worked_grpo.csv \
  --batch 8
cmp reproduced/submission_worked_grpo.csv final_model/submission_worked_grpo.csv
```

`PYTHONPATH` makes the unchanged root `reward.py` importable. The script also writes a JSONL completion trace. The supplied CSVs were checked locally; GPU inference has not been rerun during repository preparation.

`final_model/project2_DL.ipynb` (Shashwat) contains the final model training and saved outputs, alongside earlier experiments. Run it in Colab with a T4 and upload the original `project2_starterkit.zip` when prompted; it uses `/content/project2`. `aditya_run3.ipynb` and `aditya_run4.ipynb` preserve subsequent experiments and their original upload workflows. They are archival notebooks, not scripts configured to train directly from this rearranged tree.

## Clean pipeline (pick 2)

The fixed `fs3_decomp` prompt has three examples from `train.csv`. v1 trains GRPO from the frozen model. For v3, v1 samples eight answers per training question; only answers whose parsed final answer matches the training label are retained. Rank-12 SFT runs on those model-generated targets for two epochs, followed by 200 GRPO steps. No self-distillation training target is written by code.

In Colab with an L4, place this repository's `reward.py`, `data/`, and `clean_pipeline/` under `MyDrive/DL_Project_2`. Run `clean_pipeline/grpo_arithmetic_try2.ipynb` first, then `clean_pipeline/grpo_arithmetic_v3_try4_solved.ipynb`. Run the install cell, choose **Runtime → Restart session**, then run from cell 2 (the setup/import cell immediately after installation; JSON cell index 3). v1 saves `nb/runs/grpo_v1/adapter`; v3 requires that path and saves `nb/runs/rft_v3/adapter`.

To skip training, run the v3 setup, settings, data, prompt, and model-loading definition cells (JSON indices 3, 5, 7, 9, 11), then execute:

```python
model = load_model(PROJECT / 'clean_pipeline' / 'rft_v3_adapter')
```

Run the test-prediction cell (JSON index 22). It uses the notebook's fixed prompt, parser and greedy decoding, writing `nb/submission__rft_v3__fs3_decomp.csv`. The submitted copy is `clean_pipeline/submission__rft_v3__fs3_decomp_try4.csv`.

## Files and compliance

- `reward.py` and `baseline.py` are byte-identical to the starter kit. Reward SHA256: `2230f95ef6b24b0a17a1f07a4ece3fb43585f52d354d0ee8ac76fca83982e9db`.
- Base weights remain frozen; at most 1M parameters are trained, using only `train.csv`. Validation is used only for evaluation and selection. Test inference uses one greedy completion with at most 128 tokens and a fixed prompt.
- Both submitted CSVs contain 600 rows, columns `id,answer`, and IDs in the same order as `data/sample_submission.csv`.
- `aditya_run3.csv` and `aditya_run4.csv` were deleted after `cmp` confirmed both were byte-identical to `final_model/run3/Run 3.csv` and `final_model/submission_worked_grpo.csv`.
- The three original ZIPs stay local and are ignored by Git. Intermediate SFT/replay/refinement adapters, checkpoint/recovery state, and macOS metadata are omitted. Final and anchor GRPO adapters, history/stats, scripts, configuration, provenance and reports are retained. No tracked file exceeds 50 MB.
- `report/report_figures.ipynb` rebuilds figures without a GPU. Add the inputs listed in its first cell to `report/report_data/` and run with `report/` as the working directory. `report_data/` will be added later. The report is included as `report/Project 2 Report.pdf`.

## Environment

`requirements.txt` is unchanged from Run 3: transformers 4.52.4, trl 0.18.1, peft 0.15.2, accelerate 1.7.0, datasets 3.6.0. Use Colab's default PyTorch; notebooks also use pandas and matplotlib supplied by Colab. Pick 1 uses T4/FP16; pick 2 uses L4/BF16. Original notebook paths and outputs are preserved.

## Acknowledgement

Code and report written with assistance from Claude and Claude Code (Anthropic).
