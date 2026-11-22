# Regime-Aware Policy Transfer (RAPT)

Code, data pipeline, results and manuscripts for the paper

> **Regime-Aware Policy Transfer for Computationally Efficient Adaptation under
> Network Data Drift** (IEEE conference format, `Paper_Final/manuscript.tex`)

Machine-learning models deployed on network telemetry degrade when operating
conditions change. The usual response is to retrain, which pays the full cost of
rebuilding the model every time. **RAPT** asks whether a policy learned for an
earlier operating regime can be *reused* when that regime recurs instead of being
rebuilt. It keeps one ensemble policy per regime, retrieves it on recurrence, and
refreshes it when monitoring shows that the stored policy no longer fits.

RAPT is the methodology proposed in this repository. Everything else here is a
baseline, an ablation, or an earlier research stage that led to it (see
[`archive/`](archive/README.md)).

---

## Key findings

All numbers below come from the single final run in
`results/paper_final_run/final/` (seeds 42–46, mean over seeds). They are produced
by `final/run_all.py` and checked by the validators in `audit/`.

**Macro-F1 / adaptation CPU (s)** (`table_primary.csv`)

| Model | 5G Campus | UGR'16 | NordicDat | 5G NR Lat. |
|---|---|---|---|---|
| Frozen | 0.937 / 0.00 | 0.969 / 0.00 | 0.304 / 0.00 | 0.905 / 0.00 |
| Event-Driven | 0.961 / 0.11 | 0.910 / 0.65 | 0.274 / 0.22 | 0.858 / 1.10 |
| Full Retraining | 0.974 / 1.24 | 0.959 / 23.25 | 0.476 / 2.14 | 0.859 / 0.60 |
| **RAPT** | 0.940 / 0.25 | 0.850 / 2.66 | 0.398 / 0.31 | 0.794 / 0.28 |
| RAPT-Enhanced | 0.940 / 0.25 | 0.899 / 3.19 | 0.464 / 1.39 | 0.845 / 0.59 |

1. **Reuse is cheap.** RAPT cuts adaptation CPU relative to Full Retraining by
   79.8% (5G Campus), 88.6% (UGR'16), 85.5% (NordicDat) and 52.7% (5G NR), with
   narrow 95% CIs (`cost_savings.csv`). On UGR'16 it replaces 143 retrains with
   11 retrains and 132 reuses.
2. **Reuse is not free in accuracy.** RAPT scores lower macro-F1 than Full
   Retraining on all four streams (gaps of 0.034, 0.109, 0.079 and 0.064).
   Against Frozen it is within about ±0.003 on 5G Campus, better on NordicDat
   (+0.094), and worse on UGR'16 and 5G NR.
3. **Blind reuse can be harmful.** On UGR'16, regimes recur while their label
   relationship does not, so a retrieved policy is stale. RAPT-Enhanced recovers
   most of the loss (0.850 → 0.899). The recovery comes from the larger
   novelty-refit buffer (500 → 1500 rows), **not** from the parity trigger, which
   fires zero times at its default threshold (`novelty_attribution.csv`,
   `parity_ablation.csv`).
4. **A cost-aware refresh can match retraining.** On the 5G Campus ablation
   stream, RAPT-Cheap (periodic refresh, 20 trees on 300 rows) reaches 0.972 vs.
   0.974 for Full Retraining (Δ = −0.0022, p = 0.44) at about 23% lower adaptation
   CPU (`table_ablation.csv`). This advantage is stream-specific: on 5G NR, where
   one row is one window, the periodic refresh fires far more often and RAPT-Cheap
   costs more than Full Retraining.
5. **Two mechanisms were rejected on measured evidence.**
   - A *relative-degradation* trigger cannot detect a policy that was always
     poor, because its reference decays toward the poor level.
   - The *incremental* learner (RAPT-Incremental) is dominated on accuracy and
     cost on 5G Campus (0.716 macro-F1).
6. **Controlled drift on 5G NR (Experiment 9B,
   [`EXPERIMENT_9B_FINAL_REPORT.md`](EXPERIMENT_9B_FINAL_REPORT.md)).**
   - **Covariate drift:** RAPT tracks Full Retraining.
   - **Concept drift without a regime change:** the boundary-only 9B controller
     never fires, so it equals Frozen. Recovery is censored for every model.
   - **Recurring concept drift (A→B→A′):** RAPT reuses the stale A policy and
     gains nothing over Frozen. This is the central limitation: a regime key
     cannot tell A from A′.

Scope notes that affect how these results should be read are in
[`results/final/FINAL_RESULTS.md`](results/final/FINAL_RESULTS.md) and
[`results/final/SUBMISSION_AUDIT.md`](results/final/SUBMISSION_AUDIT.md). They
cover metric scale (per-window mean vs. pooled), detector wiring and
River-version behaviour, and timing non-determinism.

---

## The RAPT method (paper Section IV)

RAPT sits between the stream and a soft-voting ensemble (random forest + extra
trees, 50 trees each, depth 7) and makes **one decision per regime boundary**,
under a strict prequential order of *predict → evaluate → adapt*.

| Component | Behaviour |
|---|---|
| Repository | One immutable checkpoint per regime id: fitted ensemble, soft-voting weights, timestamps. Reuse retrieves the checkpoint by reference. |
| Matching | By regime identifier. An optional fingerprint-similarity gate can decline reuse when a recurring regime looks different. |
| Transfer | The retrieved ensemble becomes active. Weights are recalibrated on the last ≤ 50 buffered observations (skipped below 20). |
| Novel regime | Train a new policy from the class-anchored buffer and store it. |
| Monitoring / refresh | Absolute floor rule or relative-degradation rule. A refresh refits the policy and replaces its checkpoint. |
| RAPT-Enhanced | Adds buffer-blended novelty refitting (1500 vs 500 rows) and selective parity refitting of reused policies. |

Implementation: `final/models.py` (classes `RAPT`, `RAPTEnhanced` and the
ablation variants). All hyper-parameters are set in `final/final.yaml`.

---

## Repository layout

```
.
├── Paper_Final/              Final manuscript (manuscript.tex / .pdf, figures, bib)
├── deliverable/              COMSNETS submission variant (main.tex / .pdf); source of the submission zip
├── paper/                    Earlier audited draft; still used by results/ revalidation scripts and audit/verify_bib.py
│
├── final/                    Single entry point for every paper artefact
│   ├── run_all.py            → runs all models × seeds × datasets, then every report stage
│   ├── final.yaml            → the one configuration file (seeds, windows, RAPT hyper-parameters)
│   ├── models.py             → Frozen, Event-Driven, Full Retraining, RAPT, RAPT-Enhanced, ablations
│   ├── detectors.py          → ADWIN, Page-Hinkley, EDDM, ECDD-EWMA baselines
│   ├── data_loaders.py       → the four streams
│   └── make_*.py             → tables, figures, LaTeX macros, claim and number audits, submission zip
│
├── experiments/
│   ├── exp9/                 5G Campus Network QoS stream (processed data + original runner)
│   ├── exp9a/                Cross-dataset study: 5G Campus, UGR'16, NordicDat (+ DATASETS.md)
│   └── exp9b/                5G NR latency: natural drift + controlled covariate / concept / recurring drift
│
├── results/
│   ├── paper_final_run/final/  ← numbers in the paper (tables, stats, figures, raw parquet, audits)
│   ├── experiment_9b/          ← 9B drift-severity results, figures and tables
│   ├── experiment_9a*/         ← cross-dataset per-window and per-seed results
│   ├── final/                  ← revalidation: corrected metrics, mechanism isolation, submission audit
│   ├── revalidation/, extract/ ← intermediate revalidation passes behind results/final
│
├── Final_Experiments/        RAPT efficiency ladder on 5G Campus (source of the ablation design)
├── audit/                    Validators, bibliography check and audit notes
├── EXPERIMENT_9B_FINAL_REPORT.md      generated 9B report (do not hand-edit)
├── EXPERIMENT_9A_9B_FINAL_REPORT.md   generated cross-dataset report
└── archive/                  Earlier research stages that led to RAPT (not needed to reproduce the paper)
```

### Paper → artefact map

| Paper element | Source |
|---|---|
| Table I (datasets) | `results/paper_final_run/final/dataset_stats.csv` |
| Table II (primary comparison and cost) | `table_primary.csv`, `cost_savings.csv`, `latex/tab_primary.tex` |
| Efficiency ablation (5G Campus) | `table_ablation.csv`, `latex/tab_ablation.tex` |
| Historical detector comparison | `table_detectors.csv`, `detector_diagnostics.csv` |
| Statistical analysis | `stats.csv` (seed-level Wilcoxon + moving-block bootstrap) |
| Cost drivers / trigger behaviour | `cpu_breakdown_components.csv`, `refit_timing.csv`, `rapt_policy_events.csv` |
| UGR'16 diagnosis | `ugr_*.csv`, `novelty_attribution.csv`, `parity_ablation.csv` |
| Controlled drift (5G NR) | `results/experiment_9b/`, `EXPERIMENT_9B_FINAL_REPORT.md` |
| Figures | `final/make_paper_figures.py` → `Paper_Final/figures/`, `deliverable/figures/` |
| Every number quoted in the text | `numbers.tex`, checked by `paper_number_audit.md` (0 unmatched) |

---

## Reproducing the paper

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Data.** The 5G Campus and 5G NR streams are committed under
`experiments/exp9/data/` and `experiments/exp9b/data/`. UGR'16 and NordicDat are
third-party downloads. See
[`experiments/exp9a/data/DATASETS.md`](experiments/exp9a/data/DATASETS.md) for
where to place them.

**Run everything** from the repository root:

```bash
python final/run_all.py --config final.yaml   # all raw results, tables, figures, numbers, audits, 9B, zip
RAPT_SKIP_9B=1 python final/run_all.py --config final.yaml   # skip the 9B drift-severity suite
```

**Validate** the saved results (no model re-run needed):

```bash
python final/make_paper_number_audit.py --config final.yaml   # every manuscript number traced to a CSV
python audit/validate_final_run.py                            # 359 claims
python audit/validate_9b.py
python audit/validate_phase1_full.py
```

Predictive metrics are deterministic across runs. Timing columns (`adapt_cpu_s`,
`runtime_s`, reductions) vary with the machine, so the validators compare them
with a 15% relative tolerance.

**Build the manuscript:**

```bash
cd Paper_Final && pdflatex manuscript && pdflatex manuscript
cd deliverable && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

### Protocol guarantees

- **Prequential:** each window is predicted before its labels are used to adapt.
- **No future leakage:** an in-loop assertion plus a post-run check that
  `max_window_in_buffer < window_idx` (`leakage_check.txt`).
- **Prefix-only preprocessing:** medians, scaling and target thresholds are fit
  on the first 20% of windows only.
- **Identical harness:** every model uses the same base ensemble, class-anchored
  buffer, capacity and prefix. Only the adaptation mechanism differs.

---

## Research lineage

RAPT grew out of a sequence of earlier experiments, which are kept in
[`archive/`](archive/README.md) for provenance:

1. Ensemble foundations, drift-aware bandit selection, and frozen-model
   degradation (Experiments 1–3).
2. Event-driven retraining and ensemble benchmarks on ToN_IoT (Experiments 4–5).
3. The RAPT prototype: go/no-go, regime repository, two-tier hybrid, Enhanced
   Hybrid, and Experiment 8.
4. The validation history behind the final protocol.

None of the archived code is needed to reproduce the paper.
