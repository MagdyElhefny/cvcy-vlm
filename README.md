# CVCY-VLM4: bird species ID with CLIP + specialist + a fine-tuned VLM

**What we ship:** CLIP, the specialist and our fine-tuned Qwen3-VL-2B (4-bit QLoRA adapter). They are combined by a rule that says "not sure" when the VLM's real confidence (`token_prob`) is low.

**Result on test** (582 photos, weighted to the app's species mix, run once):
- **Wrong when answering:** 15.6% [8.6, 22.8], against 26.2% for the system that was deployed.
- **Coverage:** answers 79% of photos.
- **Accuracy:** 67.1%.

Details are in `report.pdf`.

```
python predict.py --images DIR --out vlm.jsonl
python fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl
```

---

## 1. Setup

1. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
2. Copy these from the assignment kit into this folder, keeping their paths:

   | From the kit | Needed for |
   | --- | --- |
   | `data/` (`images/`, `metadata.csv`) | everything except `fuse.py` |
   | `components/` (`val_*.jsonl`) | Tasks 1, 2 and 4 |
   | `taxonomy.csv`, `schema.json`, `app_uploads.csv` | everything |
   | `vlm/common.py`, `vlm/config.yaml` | `predict.py`, `train.py` |
   | `fusion/fuse.py`, `teammate/` | Task 1 |

3. Get the weights. Download the LoRA adapter into `weights/adapter/` (3 files: `adapter_config.json`, `adapter_model.safetensors`, `README.md`) from: **WEIGHTS_LINK**.

Every command below runs from this folder.

**Hardware.** `predict.py` and `train.py` need a GPU (we used a Kaggle T4, 16 GB). They use float16 on GPUs without bfloat16, which emulated bf16 made about 17× slower on a T4. Peak memory is 4.97 GB for training and 2.94 GB for serving. Every other script runs on CPU.

## 2. The two commands run on the hidden set

| Command | What it does |
| --- | --- |
| `python predict.py --images DIR --out vlm.jsonl` | Our VLM on every `.jpg` in `DIR`. One line per image, with `species`, `confidence` (= `token_prob`), `token_prob`, `species_top`, `answer` (in `schema.json` format) and `raw`. Prints p50 and p95 latency and peak GPU memory. Options: `--adapter`, `--batch` (default 8), `--ids`. |
| `python fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl` | Reads `*_clip.jsonl` and `*_specialist.jsonl` from `DIR`. Writes one `{"image_id", "species"}` line per image, with `""` for "not sure". It works even if VLM lines are missing. Thresholds: `--T 0.6 --U 0.95 --G 0.0` (chosen on dev, Task 4). |

To score `fuse.py` against labels:
```
python fuse.py --components components --vlm preds/adapter_test.jsonl --out final_test.jsonl --ids splits/test.txt --labels data/metadata.csv
```

`notebooks/cvcy_e2e_test.ipynb` runs both commands on a hidden-style folder with no labels and checks the output format (Task 4, "End-to-end check").

## 3. Reproducing the report

Labels made by eye are saved in `dup_check_output/`. Scripts that open a labelling page in the browser (`show_*.py`, `check_not_bird.py`) only need to be re-run to change those labels.

### Task 1: the teammate's claims

| Command | Output, and where it is used in the report |
| --- | --- |
| `python analysis/task1/check_names.py`, then `python analysis/task1/make_mapped.py` | 120 outdated specialist names (Claim 3). Writes `val_*_mapped.jsonl`, used by the commands below. |
| `python analysis/task1/reproduce_notes.py` | The notes' numbers recomputed (Claim 1). |
| `python analysis/task1/check_conf.py` | Stated confidence vs `token_prob`: distinct values, ECE, AUROC (Claim 2). |
| `python analysis/task1/compare.py` | Components and systems on val, the rule-step table, paired observer-bootstrap CIs, and examples of regressions (Claim 3, "What this means for the regression"). |
| `python analysis/task1/compare.py --subset new_observers` (or `shared_observers`, `near_dup`, `no_near_dup`, `clean`) | The same tables on each subset (Claim 5 and the Task 2 effect table). |
| `python analysis/task1/claim4.py`; `python analysis/task1/fuse_drop.py --drop clip --vlm val_teammate_vlm_mapped.jsonl --out tm_no_clip.jsonl` (also `--drop specialist`, `--drop none`) | CLIP vs the other components, and the system without each one (Claim 4). |
| `python fusion/fuse.py --vlm components/val_teammate_vlm.jsonl --out fused_teammate.jsonl`, then `python analysis/task1/probe_fusion.py --vlm components/val_teammate_vlm.jsonl --fused fused_teammate.jsonl` | Which rule step decides each image (Claim 1, regression). |

### Task 2: trustworthy data

Run in this order. Steps 1–4 rebuild the duplicate labels; to reuse ours, start at step 5.

| # | Command | Output |
| --- | --- | --- |
| 1 | `python analysis/task2/phash.py` | pHash val↔train pairs → `dup_check_output/val_train_near_duplicates.csv` |
| 2 | `python analysis/task2/dino_check.py` | DINOv2 val↔train pairs → `dup_check_output/dino_pairs.csv` |
| 3 | `python analysis/task2/show_pairs.py`, `python analysis/task2/show_dino_pairs.py` | Labelling pages (A same photo, B same scene, C different) → `phash_labels.csv`, `dino_labels.csv` |
| 4 | `python analysis/task2/relabel_cross_observer.py --apply`, then `python analysis/task2/compare_dup_methods.py` | Strict re-check of cross-observer pairs → `dup_check_output/duplicates_union.csv` (159 val images) |
| 5 | `python split.py --duplicates_only` | `splits/train.txt`, `dev.txt`, `test.txt`, `groups.csv` (seed 0, dev/test 50/50 by observer). It drops 213 train copies of val images. |
| 6 | `python analysis/task2/verify_split.py` | "0 of 377 labelled duplicate pairs" cross train and eval |
| 7 | `python analysis/task2/dedup_train.py --apply` | Removes the double-labelled exact copy inside train (`dup_check_output/manual_remove.csv`) |
| 8 | `python analysis/task2/check_not_bird.py` | CLIP "is this a bird?" ranking and labelling page → `dup_check_output/not_bird_labels.csv` |
| 9 | `python analysis/task2/clean_train.py --apply` | Removes no-bird, hard and manual images from train only (9,715 left) |
| 10 | `python analysis/task2/task2_finish_v2.py` | `data_issues.csv`, the app-weighted table and the date check |

The "Effect of each problem" table in Task 2 comes from `compare.py` (Task 1 table above) with `--subset`, plus step 10 for the app-weighted rows.

### Task 3: our VLM (Kaggle, T4)

| Notebook, cells | Output |
| --- | --- |
| `notebooks/cvcy_vlm_kaggle.ipynb` (`train=True`) | Training (v1, seed 0) → `adapter/`, `adapter_step641/`, `train_log.csv`, `train_info.json`. Same as `python train.py --out weights/adapter`. |
| `notebooks/cvcy_vlm_predict_kaggle.ipynb`, cells 1–12 (`train=False`, adapters from the run above) | `preds/*_dev.jsonl` and `preds/*_test.jsonl` for both checkpoints, `eval_dev.json` (top-1, valid JSON, abstention, AUROC, coverage per threshold), and `latency.json` (batch 1) |
| same notebook, cell 13 | Ours vs teammate vs base on the same dev images, with CIs → `compare_dev.json` |
| same notebook, cell 14 | The VLM inside the kit's rule, abstention on degraded photos, calibration → `task3_eval.json`, `reliability_dev.png`, `train_curve.png` |
| `notebooks/cvcy_vlm_kaggle_v2.ipynb` | The second run (v2), reported under "What did not work" |
| `notebooks/cvcy_compare_v1_v2.ipynb` | v1 vs v2 on dev |

The code of cells 13–19 is also in `notebooks/cells/`.

### Task 4: what we ship

Run these in the same session as the predictions notebook above (cells 15–19).

| Cell | Output |
| --- | --- |
| 15 | Rule search on dev (T, U, s), app-weighted, with 5-fold observer CV → `rule_search_dev.json` |
| 16 | Where the errors come from, and the CLIP/specialist score key (rejected) |
| 17 | The gull key G (kept) |
| 18 | **Test, run once** with the frozen rule (T = 0.6, U = 0.95, G = 0) → `test_once.json` |
| 19 | Component sets on dev, and our VLM vs the teammate's on test inside the frozen rule → `components_and_vlm.json` |

## 4. Files

| Path | What it is |
| --- | --- |
| `split.py`, `train.py`, `predict.py`, `fuse.py` | Required entry points |
| `vlm_ours.py` | Prompt, training target, name mapping and output format, shared by `train.py` and `predict.py` |
| `analysis/task1/`, `analysis/task2/` | Analysis scripts |
| `analysis/compare_vlm.py` | Local version of notebook cell 13 |
| `dup_check_output/` | Labels made by eye: duplicate labels, no-bird labels, manual removals |
| `splits/` | The split used for every number in the report |
| `data_issues.csv` | Affected ids, issue and evidence (1,188 rows, 967 ids) |
| `notebooks/` | Kaggle notebooks for Tasks 3–4 and the end-to-end test |
| `report.pdf` | The report |
