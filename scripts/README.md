# Scripts

These scripts produced everything in `results/`. Most ran on a university GPU cluster
(BlueHive) through the job files in `slurm/`, and are kept as the record of how each
result was made. Only the figure and table scripts are meant to be run on a laptop.

## Run these locally

| Script | What it does |
|---|---|
| `headline.py` | Prints the README's headline table and redraws its figure from `results/` |
| `make_paper_figures.py` | Draws the other figures into `results/figures/` |
| `make_figures.py` | Earlier versions of those figures |

## Experiments

| Script | What it does | Output |
|---|---|---|
| `build_map.py` | Builds the map of which model was pretrained on which dataset | `results/e1/` |
| `extract_embeddings.py` | Runs one dataset through one frozen model and saves one vector per recording | not in the repo (large) |
| `run_probes.py` | The main measurement: the model's advantage over the baseline, on seen and unseen datasets | `results/e2/` |
| `run_placebo.py` | The same measurement with a random-weights model | `results/e4/placebo*.json` |
| `run_controls.py` | Shuffled-label and patient-level controls | `results/e4/controls*.json` |
| `run_identity.py` | Tests whether the vectors reveal which dataset a recording came from | `results/e3/` |
| `run_sph_replication.py` | Repeats the measurement with a second unseen dataset, added after the main result | `results/sph/` |
| `run_finetune.py` | The measurement with the whole model fine-tuned | `results/e8/` |
| `run_near_duplicates.py` | Searches for the same recording appearing in more than one dataset | `results/e10/` |
| `run_matched_shift.py` | Checks whether distance between datasets, not pretraining, explains the gap | `results/e11/` |
| `run_corrected_ci.py` | Confidence interval for the real-minus-placebo difference | `results/e12/` |

## Diagnostics

| Script | Question it answered | Output |
|---|---|---|
| `diagnose_baseline.py` | Why did the first baseline fail on one dataset? | `results/diagnostics/baseline_diagnosis.json` |
| `diagnose_determinism.py` | Does the baseline retrain to the same numbers? | `results/e4/determinism_diag*.json` |
| `diagnose_cancellation.py` | Does the baseline cancel out of the real-minus-placebo difference? | `results/diagnostics/cancellation_diag.json` |
| `diagnose_dropped_records.py` | Which recordings does each model drop, and why? | `results/e4/dropped_records.json` |
| `diag_finetune_collapse.py` | Why did the first fine-tuning recipe diverge? Also holds the stability gate. | `results/diagnostics/finetune_collapse*.json`, `a1_gate*.json`, `a2_gate*.json` |
| `diag_finetune_determinism.py` | How much does fine-tuning vary between identical runs? | `results/diagnostics/finetune_determinism*.json` |
| `diag_layers.py`, `diag_mask.py`, `probe_ecgfm.py`, `verify_ecgfm.py` | Checks that ECG-FM loads and runs as its authors intend | job logs only |

## Data preparation

`code15_shards.py`, `code15_zip_ops.py`, `verify_code15_exams_csv.py`,
`verify_code15_shard.py` and `verify_staging.py` download and check the datasets.
`fetch_st_mem.sh` fetches the ST-MEM model.

## `slurm/`

The cluster job files. Names follow the work they ran:

- `e6_`, `e8_`, `e9_`, `e10_`, `e12_`, `e13_`, `e14_`: the numbered experiments.
- `a1_`, `a2_`, `evaluate_gate.sh`, `submit_a*_chain.sh`: the two fine-tuning recipe
  amendments and the stability gate each had to pass.
- `stage_`, `finalize_`, `lib_`, `verify_`: data download and preparation.
- `embed.sbatch`, `submit_embed.sh`: embedding extraction.
- `rerun_`, `label_budget_sweep.sh`, `baseline2.sh`: baseline reruns and the patient-budget sweeps.

Paths inside them point at the author's storage on that cluster and will need changing to
run anywhere else.

## Labels in code comments

Comments cite a few documents by short names. `docs/PREREGISTRATION.md` is in the
repository. "The original plan" is `PLAN.md` at tag `research-record`
(`git show research-record:PLAN.md`). "Spec section N" and "R21", "R22" and similar
refer to working notes that were never committed; each comment states its reasoning in
full, so those labels can be ignored.
