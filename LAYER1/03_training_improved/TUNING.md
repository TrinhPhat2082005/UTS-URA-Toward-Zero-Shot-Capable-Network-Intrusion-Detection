# Tree-model configuration: limits, ranges and tuning protocol (Protocol A', S1)

Code: `tree_configs.py` (grids, budget, constants), `tune.py` (nested tuning), `refit_tuned.py` (final fits),
`latency.py` (TreeSHAP timing and the budget cut). Decided 2026-11-22 after an independent review
(workspace `CONFIG_DECISION.md`, which keeps the full quotes and verification marks). Nothing here is
selected on a test campaign.

Marks: **[V]** quote read in the source; **[C]** read in an earlier session or from code, not re-checked;
**[U]** not verified, check before citing.

---

## 1. Fairness rule

1. **Each model is tuned over its own capacity parameters with an equal budget.** All models get 12
   configurations, the same nested leave-one-pattern-out criterion, the same data subset and seed, and no
   test-campaign access. Config 0 of every grid is the default point, so "default vs tuned" can be reported.
   Unequal tuning effort changes rankings (Bouthillier et al. 2021, MLSys **[V, abstract]**). Comparing with strong,
   equally treated baselines is pitfall P6 of Arp et al. 2022, USENIX Security **[V]**. Selecting on a separate
   validation set is P5 **[V]**.
2. **Equal `max_depth` is not the fairness rule.**
   - Random forests average trees grown "to maximum size and do not prune" (Breiman 2001, §4 **[V]**). Boosting
     builds capacity by adding trees, and its depth sets the interaction order.
   - A shared depth therefore under-sizes RF or over-sizes boosting. Measured here: RF capped at depth 6 drops
     from 0.853 to 0.011 mean zero-shot recall at 0.5% FPR (6 non-P1 folds, 5 seeds).
   - Equal depth (8 and 10) is kept as a mechanism ablation, not as the main comparison.
   - **v2 (2026-11-22): one shared capacity axis.** The v1 grid gave RF free depth and pure leaves. XGBoost was
     capped at depth 6–10 with `min_child_weight` 1, which in hessian units (Σ p(1−p)) blocks splits in
     near-pure regions. All three families now share the **leaf budget per tree {63, 255, 1023} with free depth**:
     RF `max_leaf_nodes`; XGBoost `max_leaves` with `grow_policy=lossguide` and `max_depth=0`, leaf-wise like
     LightGBM; LightGBM `num_leaves`. Each family also gets one leaf-size floor (RF leaf 1 fixed; XGBoost
     `min_child_weight` {0.1, 1}; LightGBM `min_child_samples` {5, 20}) and the class-weight factor.
   - What still differs is the algorithm itself: averaging vs additive residual fitting, a fixed 500 trees vs
     early stopping, Gini vs gradient/hessian splits, per-split vs per-tree feature sampling. The gate also carries
     the TreeSHAP budget. A no-cut XGBoost row (`*_tuned_nocut`) is reported to separate "algorithm" from "latency
     limit".
3. **Tuning is not expected to favour our RF baseline.** Probst, Boulesteix & Bischl 2019 (JMLR 20(53),
   Table 2, AUC) report tunability over optimal defaults of 0.006 for ranger and 0.014 for xgboost **[V]**.
   Equal tuning helps XGBoost more.
4. **Deployment constraints apply per role, equally to every model in that role.**
   - Gate (XGBoost and the hybrids): the alert is explained with exact TreeSHAP, so the gate must meet the
     TreeSHAP budget of §2.
   - Every detector, RF included: must score every flow, so it must meet the throughput floor of §3.
   - RF is a detection-only baseline. Used as a gate, it would have to meet §2, and it does not.

## 2. TreeSHAP budget of the gate (measured; this laptop, xgboost 3.2.0, 1 thread, 1 flow per call)

Setup: real flows (benign val + retained-attack val, seed 1), 20 warm-up + 300 measured calls, `time.perf_counter`.

| Gate | Trees | Leaves/tree | U = Σ L·D² | TreeSHAP median | Scoring |
|---|---|---|---|---|---|
| old 500 × depth 6 | 500 | 31.4 | 0.57 M | **3.6 ms** | ≈ 167K flows/s |
| Probst defaults 4168 × depth 13 | 4168 | 32.1 | 14.8 M | **46.9 ms** | ≈ 14K flows/s |

- **Cost model.** A linear fit over 13 tree slices of both models gives **ms ≈ 0.55 + 0.0030·T + 2.25·U/10⁶**
  (`tree_configs.SHAP_COST`). This is the O(T·L·D²) per-instance cost of TreeSHAP (Lundberg et al. 2020, Nat.
  Mach. Intell.). Re-fit it on other hardware with `python latency.py --model <m> --fit`.
- **Budget: 10 ms per alert** (`SHAP_BUDGET_MS`). This is about 2.8× the old gate. One core then explains
  ≥ 100 alerts/s, which at α = 0.5% is the false-alert stream of up to 20K benign flows/s. That matches a
  commodity ML-NIDS pipeline rate (Kajiura & Nakamura 2024, about 2·10⁴ sessions/s **[V]**).
- **Enforcement.** After early stopping, the booster is cut to the largest k leading trees whose predicted time is
  ≤ 10 ms (`latency.budget_k`, `iteration_range=(0, k)`). There is no retraining. The cut model is saved and can be
  re-timed with `latency.py`.
- **What the budget allows.** With realised leaves per tree: depth 6 → about 1400–1700 trees, depth 8 → about
  460–810, depth 10 → about 160–370, depth 12–13 → under ~150. Hence **depth ≤ 10**.
- **RF as a gate (estimate, not measured).** U ≈ 200 × 580 × 27² ≈ 85 M, which gives ≈ 0.2 s per flow. That is far
  over budget.
- **Inference-only check.** The depth-13 model on Web, seed 1, cut to about 200 trees keeps its zero-shot recall.
  Recall is non-monotone in the number of trees (0.59 at 100, 0.11 at 500, 0.46 at 4168). Single-fold comparisons
  therefore cannot choose a configuration, and neither can known-attack val, which stays ≥ 0.999 for every k.

## 3. Practical bounds (NIDS deployment)

- **Throughput floor.** Every detector must score ≥ 20K flows/s per core, the commodity rate above. Data-centre rates
  (> 10⁶ flows/s, Siracusano et al. 2022, NSDI **[V]**) are out of scope for per-flow exact explanations. The paper
  scopes the system to enterprise or edge sensors. In alert storms (floods), it explains one representative per
  (src, dst, dport, window).
- **Benign drift and label noise.**
  - The benign split is i.i.d., which is a known limitation (Arp P9 **[V]**; Pendlebury et al. 2019).
  - RF's zero-shot advantage rests on near-zero votes for benign val. The same mechanism may fire on new benign
    traffic. The only external evidence is a preprint (Zaro 2026, temporal split: measured FPR RF 1.6%, XGB 1.4%
    vs a 1% target **[C]**), so this stays a hypothesis.
  - Pure leaves memorise residual noise (Infiltration: 42% of flows are identical to benign).
  - Hence leaf-size and min_child_weight floors stay in the grid, and Infiltration is never an inner target.
- **Threshold stability.**
  - τ at 0.1 / 0.5 / 1% rests on 70 / 350 / 700 benign exceedances, a relative SE of the realised FPR of
    12 / 5 / 4%.
  - Recall moves by 0.07–0.14 between 0.4% and 0.6% FPR.
  - The objective therefore averages three operating points.
  - RF needs ≥ 500 trees in the final fit for a finer vote resolution. More trees do not overfit (Breiman 2001,
    Thm 1.2 **[V]**; Probst & Boulesteix 2018, JMLR **[V]**).

| Bound | XGBoost gate / hybrids | RF | LightGBM |
|---|---|---|---|
| Upper | depth ≤ 10; T ≤ 1000 and cut to the 10 ms budget | T ≤ 1000 (throughput, memory) | num_leaves ≤ 1023; T ≤ 1000 |
| Lower | depth ≥ 6 (library default) | depth unlimited (depth 6 → 0.011); T ≥ 250 in tuning, 500 final | num_leaves ≥ 63 (about depth 6) |

## 4. Ranges (grids) and default point

Class weight is a 2-level factor for every model: none, or balanced. Balanced means `scale_pos_weight` =
negatives/positives (the XGBoost-doc "typical value" **[V]**), or sklearn `balanced_subsample` for RF. The old
divisor `/2` had no source and is dropped.

**v2 grids (in use).** The same leaf-budget axis is used for all three families:

| Model | Grid (12 configurations) | Fixed | Default (config 0) |
|---|---|---|---|
| XGBoost (gate; hybrids inherit) | max_leaves {63, 255, 1023} × min_child_weight {0.1, 1} × class weight | lossguide, max_depth 0 (free), lr 0.1, ≤ 1000 rounds, early stop 50 (val logloss), SHAP cut; γ 0, λ 1, α 0, subsample 0.8, colsample_bytree 0.8, hist | 255 leaves, mcw 1, balanced |
| RF | max_leaf_nodes {63, 255, 1023} × max_features {sqrt, ⌈0.25·p⌉} × class weight | 250 trees (tuning) / 500 (final), depth None, min_samples_leaf 1, bootstrap, gini | 1023 leaves, sqrt, balanced |
| LightGBM | num_leaves {63, 255, 1023} × min_child_samples {5, 20} × class weight | lr 0.1, ≤ 1000 rounds, early stop 50, subsample 0.8 (freq 1), colsample 0.8 | 255 leaves, 20, balanced |

Old RF trees have about 570–700 leaves, so 1023 is close to unlimited, and RF is not cut at the top of the grid.
lr is fixed at 0.1 for both boosting families: it is the common NIDS value, and both v1 folds chose it in inner
selection. That was a non-test choice.

**v1 grids (stopped after 2 of 7 outer folds; trials kept as `*_v1_depth_grid.*.bak`):**

| Model | Grid (12 configurations) | Fixed | Default (config 0) |
|---|---|---|---|
| XGBoost (gate; hybrids inherit) | max_depth {6, 8, 10} × lr {0.05, 0.1} × class weight | ≤ 1000 rounds, early stop 50 (val logloss), SHAP cut; mcw 1, γ 0, λ 1, α 0, subsample 0.8, colsample_bytree 0.8, hist | depth 8, lr 0.1, balanced |
| RF | max_features {sqrt, ⌈0.25·p⌉} × min_samples_leaf {1, 2, 5} × class weight | 250 trees (tuning) / 500 (final), depth None, bootstrap, gini | sqrt, leaf 1, balanced |
| LightGBM | num_leaves {63, 255, 1023} × lr {0.05, 0.1} × class weight | ≤ 1000 rounds, early stop 50, min_child_samples 20, subsample 0.8 (freq 1), colsample 0.8 | 255 leaves, lr 0.1, balanced |

Where the ranges come from:
- **XGBoost depth.** The upper bound comes from the latency budget and the lower bound is the library default. The
  range sits inside Grinsztajn et al. 2022 [1, 11] **[C]**, TabZilla [2, 12] **[C]** and Probst's good-depth band
  5.6–14 (Table 3) **[V]**. NIDS use: Zaro 2026 uses 8 **[C]**; Cantone et al. 2024 search {3, 6, 12} **[C]**.
- **XGBoost lr and subsampling.** lr 0.1 and subsample/colsample 0.8 are the common NIDS values (Zaro;
  Chimphlee & Chimphlee 2024 **[C]**). A very small lr would need more trees than the budget allows.
- **RF max_features.** sqrt is the Breiman/sklearn default, and 0.257·p is Probst's optimal default (mtry is
  ranger's most tunable parameter **[V]**).
- **RF min_samples_leaf.** Leaf size 1 is the default, 2 is the original-release and Zaro value, and 5 is a
  drift/noise guard. Grinsztajn samples [1.5, 50.5] **[C]**.
- **LightGBM num_leaves.** 63 / 255 / 1023 are matched to depth 6 / 8 / 10. The LightGBM docs warn that
  `num_leaves = 2^max_depth` is "not good in practice" **[V]**.

## 5. Tuning protocol (`tune.py`)

- **Nested leave-one-pattern-out.** For outer fold F, every step uses only F's train and val. Two inner patterns G
  per outer fold are fixed and shared by all models (`tree_configs.INNER`):

  | Outer F | P1_http_flood | Slowloris | LOIC-UDP | SSH | Web | Bot | Infiltration |
  |---|---|---|---|---|---|---|---|
  | Inner G | Slowloris, LOIC-UDP | LOIC-UDP, SSH | SSH, Web | Web, Bot | Bot, P1 | P1, Slowloris | SSH, Bot |

- **Inner data.**
  - Train: 20% of benign train and 20% of every remaining attack label. These are fixed samples, so the
    benign/attack ratio, and with it the class-weight factor, equals the full fold's.
  - Val: benign val + retained attacks without F and G. It is used for early stopping.
  - Target: all of G's flows in train + val.
  - τ: from the full benign val (70K).
  - Correction made before any result was used: the first attempt sampled attacks with a per-label cap that never
    binds, which made the class-weight axis degenerate. It was stopped after 6 trials. Its file is kept as
    `trials_v0_subset_ratio_bug.jsonl.bak` and is not used.
- **Objective.** Mean over G of the mean zero-shot recall at FPR 0.1 / 0.5 / 1%. If |Δ| < 0.01, the tie goes to
  pAUC[0, 1%], then to the cheaper model. One configuration is chosen per (family, outer fold). The paper reports
  how stable the choice is across folds.
- **Early stopping on val (decision 2026-11-22).** Boosting stops on logloss of the val split, which never contains
  F or G. The same benign val also sets τ, and this coupling is accepted and stated in the paper.
- **Seed 0 for tuning.** The final refit (`refit_tuned.py`) trains on the full fold data and scores the test once.
  It runs on seed 1 first (the weakest previous seed of AE-XGB), then on all 5 seeds if the results are sound.
- **The hybrids are not tuned.** AE-XGB-mono and SVDD-XGB-mono inherit the XGBoost choice of the same outer fold.
  This keeps "XGB vs XGB + anomaly columns" controlled and gives the proposed models no extra tuning.
- **Consensus shortcut (user rule, 2026-11-22).**
  - The outer folds Web, Slowloris and LOIC-UDP are tuned first (`tune.py --consensus ...`). If all three pick
    the same configuration for every family, that choice (`consensus.json`) is used for the 4 folds that were not
    tuned, and the refit starts. Otherwise the other 4 folds are tuned as well.
  - Caveat to state if the shortcut is used: the inner targets of the three tuned folds (Bot, P1, LOIC-UDP, SSH,
    Web) are outer test campaigns of other folds. A config chosen there and applied to those folds has seen their
    flows as inner targets, in a different training context. This is a mild selection leak. Tuning all 7 folds
    removes it.
- **Pre-registered edge rule.** If the selected XGBoost depth is 10, or the RF leaf size is 1, in ≥ 4/7 folds, it
  is reported as being at the edge of the latency-feasible range. The range is not widened past the deployment
  bound.

## 6. Running

```bash
# tuning: one process per outer fold (resumable), then best.json per fold
for f in Web Slowloris LOIC-UDP SSH Bot Infiltration P1_http_flood; do python tune.py --folds $f; done
python tune.py --select-only                       # recompute best.json from trials.jsonl
# final fits with the selected configurations, then the comparison table
python refit_tuned.py --seeds 1
python refit_tuned.py --seeds 0 1 2 3 4
python refit_tuned.py --report --seeds 1
# exact-TreeSHAP latency of a saved gate (and re-fit of the cost model)
python latency.py --model xgb_tuned --seed 1 --fold Web [--fit]
```

Outputs:
- `artifacts_improved/tuning/S1/seed_0/<fold>/{trials.jsonl,best.json,env.json}`.
- `scores/<model>_tuned/S1/seed_<s>/<fold>.npz` (format of `run.py`).
- `models/<model>_tuned/.../{meta.json,model.ubj}`. For the gate this is the cut booster, and `meta.json` holds
  the budget cut.
- `latency/*.json`.

## 7. Limits to state in the paper

- The grid has 12 points per model, so the paper says "grid of 12 per model with equal budget", not "optimal".
- Tuning used one seed and a 20% subset, the same for every model.
- Early stopping on known attacks is not aligned with zero-shot (§2 check).
- The latency budget is hardware-specific (report the CPU, threads and library versions; the bound scales).
- The benign split is i.i.d., so low-FPR thresholds may be optimistic under drift.
- Small campaigns (Web, 283 flows in test) are near-binary around τ.
- The sources marked **[U]** must be checked before citing: Melis et al. 2018, the ESL "4 ≤ J ≤ 8" rule, and the
  Grinsztajn/TabZilla rankings.
