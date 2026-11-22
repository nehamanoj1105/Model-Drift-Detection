# Archive: research stages that led to RAPT

Nothing in this folder is needed to reproduce the paper. The paper is reproduced
by `final/run_all.py` at the repository root. This folder keeps the earlier
experiments for provenance, in the order they were carried out. The code is kept
as it was. Some scripts expect local datasets or paths from the time they were
written, and they are not maintained.

| Folder | Stage | Contents |
|---|---|---|
| `stage1_ensemble_foundations/` | Experiments 1–3 | `experiment_1/`: static RF/ET/DT vs. weighted ensembles under stationary vs. drift (AI4Mobile). `experiment_2/`: drift-aware bandit (UCB1 / discounted UCB) model selection. `experiment_3/experiment_3a/`: frozen-model degradation and retraining cost under 7 drift conditions. `experiment3/`: adaptive ensembles + bandits. `code_so_far/`: snapshot of the Experiment 3 code. `tests/`: Experiment 3 tests. |
| `stage2_ton_iot_benchmarks/` | Experiments 4–5 | `experiment4/`: event-driven (dual-trigger Wasserstein + performance drop) retraining benchmark on ToN_IoT. `experiment5/`, `experiment5_extended/`: ToN_IoT ensemble / detector comparison, model retrieval and SEA policy-transfer pilots (the first policy-reuse experiments). `data/ton_iot/`: the ToN_IoT train/test files. |
| `stage3_rapt_prototype/` | RAPT development | `rapt/`: prototype RAPT package (stage 1 go/no-go, stage 2 regime repository, stage 3 two-tier hybrid, Enhanced Hybrid RAPT). `experiment8/`: Experiment 8. `exp2*`, `rapt_v2*`, `rapt_v3`, `rapt_audit`: intermediate RAPT versions and audits. `notes/`: stage write-ups (`00_overview.md` … `06_enhanced_hybrid.md`) and `CORRECTIONS_LOG.md`. |
| `stage4_rapt_validation_history/` | Pre-final validation | `final_validation/`, `Results_Final/`: the earlier "final" result set that the revalidation in `results/final/` corrects. `REPRODUCE_AUDITED_DRAFT.md`: how the audited draft in `paper/` was rebuilt. |
| `legacy_docs_and_figures/` | Documentation | The original repository README, early docs and verification report, the literature notes, and the figure collections made for earlier paper drafts. |

The prototype in `stage3_rapt_prototype/rapt/` resolves `experiment4/` and the
ToN_IoT data from `stage2_ton_iot_benchmarks/`.
