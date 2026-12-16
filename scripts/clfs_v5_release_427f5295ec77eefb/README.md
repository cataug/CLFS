# CLFS V5 — final targeted validation

This is a self-contained, last-round experimental study of rank-aware factorization, numerical stabilization, compact spectral interpolation, allocation selection, and gap-aware probabilistic certificates. It does not claim that V5 is superior. Existing V2, V3, and V4 data and results are not overwritten. Uses the existing locally downloaded datasets and environment.

## Execution

Place CLFS_V5_ALL.sh on the server in /home/tahiti/CLFS_Revision and run:

```bash
cd /home/tahiti/CLFS_Revision
bash CLFS_V5_ALL.sh all 4 auto
```

The launcher embeds every source. It uses /home/tahiti/Malashin_Projects/.venv_a100/bin/python by default (override CLFS_PYTHON if necessary); CLFS_ROOT overrides project root and CLFS_THREADS controls BLAS threads per worker. No downloads, pip installations, or new virtual environment. Commands: plan, smoke, all, resume, confirm, scale, status, report, retry, retry-smoke. Optional positional arguments: workers (default 4), auto/cpu/cuda (default auto). Large-scale runs use fresh sequential workers. A CUDA request applies to eligible dense distance/reduction operations, with sparse inputs using CPU. If CUDA memory is constrained, use fewer workers or CPU. Results, logs and CSVs remain available after interruption. Retry requeues failed jobs, without changing completed outputs.

## Fixed design (594 configurations, plus 20 smoke checks)

| Stage | Runs | Purpose |
| --- | ---: | --- |
| V51 | 168 | 12 previously exposed confirmation datasets, 2 new seeds, 7 methods, fixed m=512 q=128 k=8 |
| V52 | 224 | 8 datasets, 2 seeds, 64 and 128 bytes/sample upper storage budgets, 7 methods |
| V53 | 36 | 8 datasets, 2 seeds, 2 candidate models at n<=1500; 4 stress cases at n=10000 |
| V54 | 96 | 6 datasets, 2 seeds, 8 methods; held-out classifiers and clustering |
| V55 | 30 | 1024/4096-dimensional synthetic data and 50:1 imbalance, 2 seeds, 5 methods |
| V56 | 40 | Full MNIST, Fashion-MNIST, Covertype and sparse RCV1, 2 seeds, 5 methods |
| Total | 594 | No further grid search |

Uses the same hash-defined V3/V4 partition and fixed prefix of held-out IDs. Datasets have already been exposed in development; new seeds 51001/51002 are not external blind testing. No new exact-reference hyperparameter search. The 64/128-byte policy values are fixed to V4's reported selections (m=256, share .50 and m=512, share .75); adaptivity within a budget is a separate algorithm. Counts depend on available local datasets and cases may fail/skip under declared caps. Small datasets use all available observations if less than nominal size. Valid cases and failed configurations are reported separately.

## Methods

- nystrom: original signed low-rank Nyström. No silent clipping.
- nys_diag: diagnostic stabilized Nyström; adds diagonal self-loops only where original degree is below 1. This corrects the degree floor but does NOT guarantee nonnegative off-diagonal affinities or nonnegative Laplacian energy. Stores H and dense diagonal correction; reports out-of-range scores.
- nys_cone: dense Nyström followed by Euclidean projection of row factors onto the Lorentz cone (t,v), t >= ||v||. For any two projected rows their dot product is nonnegative by Cauchy-Schwarz, with tiny positive guard. This may trade away accuracy. Rank and budget include the actual represented dense factor.
- v3_nmf and v4_score: the previous baseline implementations embedded without modifying server sources.
- v5_rank: nonnegative sparse assignment and NMF graph as in V4, fixed rank. Optimize exact represented score MSE plus weighted squared pairwise margin violations. Directions and margins are derived from independently sampled kernel-pair target estimates, not the full exact graph. Emphasis is on pairs across the proxy top-20% of the feature pool and the initial graph's full-domain top-20% boundary; no claim of optimizing the exact top-k. Analytic vector-Jacobian product. Training, validation checkpoint gate and audit use separate draws. Kernel and factor regularization retained. Exact scores are only post-hoc evaluation.
- v5_hybrid: cone-projected spectral landmark factor and local nonnegative NNLS projection of streamed cone-projected Nyström sample embeddings. Z remains CSR. P can have signed coordinates, but PP^T and ZPP^TZ^T are entrywise nonnegative (in real arithmetic). Dense sample Nyström embeddings are not retained, only sparse assignment and landmark factor. Reports interpolation error and cone repairs. No guarantee that kernel/score error is smaller.
- v5_adaptive: evaluates up to three joint rank/assignment allocations (.25/.50/.75) under a common upper storage cap, using the same representative budget and independent proxy rank/score validation. Audit is separate, never used for selection. All candidates' cost is included in runtime; final storage only is constrained. No exact reference in selection.

The matched storage cap includes representation arrays (float64 CSR values, int32 indices/indptr, factor; extra dense diagonal for nys_diag). Actual memory and actual effective rank are logged. This is not a bound on total process memory or workspace allocations. Signed repaired scores may be outside the usual nonnegative-graph interval [0,2]; these are counted rather than clipped.

## Gap-aware probabilistic certificate

With the candidate fixed, independent uniform ordered non-diagonal sample pairs estimate residual moments against the exact moments of its bounded low-rank graph. The true kernel has exact self-loops of 1. Rescale the control variate by a common factor so its affinities are in [0,1] and center/scale the features using fixed surrogate moments. Let E be energy, and V=Q-M^2/T the degree-centered variance. For two fixed features a and b, choose t from the candidate score (before drawing certification pairs). Then:

  S_b-S_a = [D + t*C + (t-S_a)*(deltaQ-C)] / V_b,
  D=E_b-E_a-t*(Q_b-Q_a),
  C=(M_b^2-M_a^2)/T.

The paired quantities D, deltaQ, deltaM and sumM are estimated directly, using shared residual draws; intervals propagate via interval multiplication and division. Simultaneous empirical-Bernstein bounds cover the feature moments and pair quantities, both tails and prespecified checkpoint budgets, at family error probability 0.05 per run. Strictly signed gaps prove a relative ordering on the event that the bounds hold. Intersect direct bounds with individual-score difference bounds. For untested pairs, only the individual intervals can establish a strict relation; typically at most 512 cross-boundary pairs are selected before sampling. Count definite predecessors/successors for feature-wise membership and exclusion; the full proposed top-k is certified only if ALL cross-boundary orderings are established. Exact reference is only used for post-hoc coverage and violation checks. Method can abstain.

This is a probabilistic statement conditional on the fixed candidate; not a deterministic certificate and not joint coverage across the entire experiment. Arithmetic is float64 with conservative guards (not formally directed rounding). The report records both individual-only and combined gap decisions using the SAME draws and confidence budget, so their difference measures the extra information from direct pair bounds. Pair-draw fractions may be capped; actual unique fraction is recorded. Exact-reference evaluation is capped at n<=10000 and 35 billion n*n*d work, and certificate feature workspace at 4 million n*d entries. Large reference-free cases are feasibility checks, not demonstrated accuracy or coverage.

## Outputs

V5/queue.sqlite, results JSON, arrays NPZ (scores and all certificate intervals/decisions), reports (plan, dataset split, environment/source hashes, figure status), logs, STATS/{smoke,full}, FIGURES/{smoke,full}. Tables include main_summary, factor_gain, budget_summary, certificate_summary/counts, downstream_summary, robustness_summary, scaling_summary, paired_main/budget/downstream, Friedman, reliability and failures/skips. Paired Wilcoxon comparisons use complete matched dataset/seed cases aggregated by dataset, bootstrap CIs, Holm correction within method/metric/config family; failures are not imputed. For lower-is-better metrics better/worse counts are oriented explicitly. Two seeds and small substudies are important limitations. All downstream preprocessing and feature selection are fitted within training partition; all-feature baseline evaluated separately.

CPU self-tests include finite-difference gradient, projected graph positivity, explicit score equivalence, signed diagonal baseline, exact algebra for pair gap, sample bound coverage on synthetic cases, direct-order logic and adaptive budgets. Full server GPU, timings and actual scientific improvements are not prevalidated. No further variant is required for the study to count scientifically; null or negative findings should be reported.
