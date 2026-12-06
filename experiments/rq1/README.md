# RQ1 classification runs

HRS cognitive impairment was defined as a follow-up score of 11 or below on the 27-point scale. Both runs used 29 shared inputs and five household-grouped folds. The reported AUROC and average precision (AUPRC) pool out-of-fold predictions and give each participant the same total weight.

| HRS sample | Completed comparison | HRS AUROC | HRS AUPRC |
| --- | --- | ---: | ---: |
| 4–16 years, 8,299 people and 52,023 pairs | Best of 14 candidate configurations: elastic-net logistic regression | 0.865224 | 0.556213 |
| Same sample | Baseline cognition and age reference | 0.841486 | 0.513557 |
| Fixed eight years, 5,850 people and 10,665 pairs | TabICL, 16 estimators | 0.868981 | 0.561025 |
| Same sample | TabICL, 32 estimators | 0.869000 | 0.561120 |

- [4–16-year result table](results/variable_4_16y/hrs_cv_results.csv) covers all 15 rows, including the reference. The [selection record](results/variable_4_16y/selection.json) gives the selected parameters and thresholds. The [verification record](results/variable_4_16y/verification.json) confirms that predictions were generated locally for 2,305 NLSY79 participants.
- [Fixed eight-year result table](results/fixed_8y/hrs_cv_results.csv) and [verification record](results/fixed_8y/verification.json) cover the two additional HRS TabICL runs. Eight years is the difference between survey wave years. NLSY79 external performance and RQ2 comparisons remain pending for this delivery.
- The two result directories include the original run contracts. Group-level metrics are public. The input archives, fold predictions, individual NLSY79 probabilities, fitted artifacts, and pretrained weights are held locally.

## Reproduce the archived runs

The [code directory](code/) contains the source executed for these results on December 3, 2026, including the preprocessing code, settings and aggregate survival certificates used by the loader. Original file bytes are preserved for the run-contract hashes. The root-level classification scripts are the team's ongoing workflow.

Provide the following locally held files under the checkout. SHA-256 values are recorded in the [eight-year contract](results/fixed_8y/run_contract.json).

| Local input | Destination under the checkout |
| --- | --- |
| Frozen Stage 02 archive | `experiments/rq1/code/local_data/02_model_ready_cohort_pairs_v1.zip` |
| TabICL v1.1 classifier checkpoint | `experiments/rq1/code/local_data/method1/weights/tabicl-classifier-v1.1-0506.ckpt` |
| Prepared fixed-horizon HRS table, used to verify the eight-year cohort | `experiments/rq1/data/processed/fixed_6y8y_v1/HRS.csv.gz` |

Use Python 3.11 or later with the root [requirements](../../requirements.txt), TabICL 0.1.3 and the recorded PyTorch 2.8.0+cu128 build. The runs used an RTX 5070 Ti for 32 estimators and an RTX 3070 Ti for 16. The remaining 4–16-year learners ran on CPU.

```powershell
Set-Location experiments/rq1/code
python -B -u run_tabicl_fixed8.py
```

For the independent 4–16-year benchmark, run the following from the same replay directory:

```powershell
python -B -u run_cls_method1_local.py
python -B -u verify_cls_method1.py
```

If a GPU worker exhausts host memory after the CPU and reference configurations finish, let the original launcher exit, then run `python -B -u resume_cls_method1_blocks.py`. This was the recovery path used in the recorded run. It resumes saved batches with a fresh process, preserves each complete training fold and verifies the final output.

Private outputs are written under the replay directory's `runs/cls/`. The eight-year supplement produces HRS fold predictions and verified metrics. The variable-horizon run also produces a fitted classifier and NLSY79 predictions.
