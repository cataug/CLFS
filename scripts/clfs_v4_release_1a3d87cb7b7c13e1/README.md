# CLFS V4 — targeted feature-score and certification study

A self-contained extension of CLFS V2/V3, using the existing local datasets and Python environment. No network downloads or dependency installation. V2 and V3 are read-only; outputs are under `CLFS_ROOT/V4`. Default root: `/home/tahiti/CLFS_Revision`.

## Run
Place CLFS_V4_ALL.sh anywhere on the server:
```bash
cd /home/tahiti/CLFS_Revision
bash /path/to/CLFS_V4_ALL.sh plan
bash /path/to/CLFS_V4_ALL.sh all 4 auto
```
Other commands: smoke, tune, confirm, scale, resume, status, report, retry, retry-smoke. Optional arguments are worker count and backend (auto, cpu, cuda). Set CLFS_PYTHON to an existing Python executable to override the default. CLFS_THREADS controls BLAS threads per worker (default 2). Dense distance operations may use CUDA; sparse input and other operations use CPU. For GPU memory pressure start with fewer workers or CPU. Scaling is serialized in fresh processes. Logs are live and retained; no nohup/tmux. Do not run multiple coordinators concurrently.

The standalone script embeds all Python sources and installs them without replacing different source files. Alternatively, unpack the source ZIP and run the same launcher. The source requires Python 3.11+ for fresh scaling workers, NumPy, SciPy, scikit-learn, pandas, matplotlib, joblib, psutil; PyTorch is optional for CPU. For the existing server environment, no install is intended.

## Method
V4-score keeps the nonnegative factor graph W_tilde = Z P P^T Z^T, with sparse nonnegative assignments Z and P >= 0. The score is evaluated exactly on the represented graph using sufficient statistics. With fixed assignments, the nonnegative factor is optimized using analytic gradients of a feature-score discrepancy objective against an independent sampled-pair estimate of the target Laplacian Score. The feature subset includes top-boundary features and other sampled valid features. Kernel and factor regularization limit drift. Training, validation, and audit pair streams are independent. The gate chooses among optimization checkpoints using validation estimates; the ungated control uses the final training iterate. No dense exact feature ranking is used for optimization or gate decisions. Exact rankings are used for post-hoc evaluation and tuning the budget policy on the tuning partition only. An independent audit proxy is not a certificate and does not guarantee improvement in the exact score.

The deterministic hierarchy uses disjoint rectangular blocks over ordered pairs, Gaussian affinity bounds from distances/radii/boxes, exact diagonal contributions, and interval arithmetic on weighted moments to enclose scores. It prioritizes either geometric uncertainty or uncertainty relevant to the candidate top-k boundary. Point-pair evaluation is progressively expanded within declared work caps. Top-k certification requires disjoint score intervals; individual membership and exclusion are also reported. The arithmetic proof is in real arithmetic; implementation uses guarded float64, not a directed-rounding validated-numerics package.

The probabilistic alternatives use iid ordered off-diagonal pair samples with replacement, exact diagonal contributions, simultaneous empirical Bernstein intervals over the feature moments and budget checkpoints, with family error probability 0.05 per run. The control-variate option uses residuals relative to a fixed bounded nonnegative low-rank graph, whose moment contributions are computed exactly in the representation; it uses separate certification samples. Neither probabilistic alternative is a deterministic guarantee. No simultaneous 95% coverage across all independent experimental runs is asserted. Overlapping intervals yield abstention. Full-pair diagnostics are separately identified and are not scalability evidence.

## Frozen study plan (72 local OpenML datasets available)
| Stage | Runs | Purpose |
| --- | ---: | --- |
| TUNE | 192 | Six tuning datasets, two seeds, four storage budgets, four joint allocation policies |
| V41 | 480 | 24 confirmation datasets, two seeds, two landmark/rank configurations, five methods |
| V42 | 264 | Static, hierarchical, and probabilistic certificate experiments; diagnostic and 10k/50k stress cases |
| V43 | 288 | Matched upper storage budgets of 64, 128, 256, 512 bytes/sample |
| V44 | 174 | Clustering and held-out classification, simple feature baselines, sparse RCV1 |
| V45 | 90 | Outliers, feature dimension, noise, imbalance |
| V46 | 144 | Isolated scaling time/RSS/VRAM, 2.5k, 10k, available full data (synthetic 250k) |
| Total | 1632 | Plus 20 smoke checks |

The V3 hash-based split is retained, with a limited subset and new V4 seeds. All these datasets were previously exposed during V2/V3 development; confirmation is not external blind testing. The storage budget is a bound on the represented graph, not on all temporary/workspace allocations. Actual bytes and peak RAM/VRAM are reported separately. Nyström does not have a sparse assignment parameter, and full-rank V3 does not have the same rank limit as the low-rank methods; compare these controls as such. Score errors for Nyström failures are not fabricated; all failures and declared skips are retained. The plan size depends on actual local dataset availability; declared sample-size/work caps may produce skips. Tuning freezes the jointly selected allocation by the predeclared rule before confirmation. If fewer than 80% of tuning configurations yield finite results for every eligible budget policy, the affected budget policy cannot be selected automatically and the pipeline stops rather than using test results.

## Outputs
- V4/queue.sqlite, results/*.json, arrays/*.npz: job states, configurations, metrics, and feature-level values/intervals.
- V4/reports/: frozen allocation, tuning summary, plans, dataset split, environment and source hashes.
- V4/STATS/full/: raw table, failure and skip table, main results, factor gains/history, certificate history/counts/summary, storage comparisons, downstream metrics, robustness, scaling, Wilcoxon/Holm paired comparisons with dataset-level bootstrap intervals, Friedman tests.
- V4/FIGURES/full/: PDF/PNG figures; V4/logs/: execution logs.
- smoke versions under STATS/smoke and FIGURES/smoke.
No claim of a numerical improvement or nonzero certification rate is made before the full study has executed.

## Source
clfs_v4.py (queue, execution, evaluation, reports); core_v4.py (score-aware optimization); cert_v4.py (hierarchical and probabilistic intervals); plan_v4.py (fixed design); selftest_v4.py (gradient, interval, sparse, budget checks); core_v3.py, v2_core_snapshot.py, data_v3.py (embedded compatible prior methods, data readers).
