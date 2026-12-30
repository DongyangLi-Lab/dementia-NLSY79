# Classification and 8-year score results (summary tables only)

Aggregate results copied from the local `runs/` folders. No file here has one row per person; individual predictions stay local.

| Folder | Produced by | Contents |
|---|---|---|
| `results/cls8/method1` | `cls_method1.py` | Method 1, 8-year: HRS cross-validation of all candidates, selected model |
| `results/cls8/method2` | `cls_method2.py` | Method 2, 8-year: development cross-validation, selected settings |
| `results/cls8/hrs_ci` | `cls_hrs_ci.py` | 95% CI for the HRS internal AUROC |
| `results/cls8/evaluate` | `cls_evaluate.py` | Main evaluation: method 1 on all NLSY79; method 2 repeated CV and locked test |
| `results/cls8/evaluate_s8` | `cls_evaluate_s8.py` | Supplement: B_score / B_change with S from the 8-year score models |
| `results/cls8/extra` | `cls_extra.py` | Supplement: calibration, S-only control, NRI/IDI |
| `results/cls8/importance` | `cls_importance.py` | SHAP variable importance of the 8-year method 1 model |
| `results/cls/...` | `cls_method1.py` (4–16-year run), `cls_hrs_ci.py`, `cls_evaluate_4_16.py` | Method 1, 4–16-year sample |
| `results/score8/...` | `score8_method1.py`, `score8_method2.py`, `score8_evaluate.py` | 8-year score version |

Each `summary.json` records the design, sample sizes, bootstrap settings and seed.
