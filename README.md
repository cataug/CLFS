
# CLFS — Certifiable Laplacian Feature Selection

### Scalable graph-spectral feature ranking with sparse landmark operators, low-rank approximation and conditional ranking certificates

CLFS is a research framework for unsupervised feature selection that investigates how accurately the Laplacian Score can be preserved when a dense sample–sample graph is replaced by a compact, computationally tractable representation.

The framework integrates Nyström approximation, sparse sample–landmark assignments, positive low-rank graph factorization, score-aware optimization, adaptive graph refinement and conditional feature-ranking certification.

The repository contains algorithm implementations, experimental pipelines, mathematical validation routines, benchmark results, statistical analyses and publication-quality figures.

---

## Research at a glance

| Indicator | Experimental scope |
| :--- | ---: |
| Registered experimental configurations | **32,046** |
| Successfully completed configurations | **31,037** |
| OpenML datasets available for benchmarking | **72** |
| Largest evaluated dataset | **804,414 samples** |
| Synthetic feature dimensionality | **4,096** |
| Class imbalance ratio | **50:1** |
| Landmark selection strategies | **7** |
| Integrated overview figures | **20** |

These numbers summarize multiple experimental protocols, including parameter selection, controlled comparisons, ablations, robustness tests and scalability studies. They do not represent independent statistical observations.

![Experimental coverage](FIGURES/01_experimental_coverage.png)

---

## 1. Motivation

Graph-based feature selection evaluates the relevance of individual features through the geometric structure of a dataset.

The classical Laplacian Score provides an interpretable criterion for this purpose. However, its direct implementation requires constructing a sample–sample affinity graph, whose dense representation grows quadratically with the number of observations.

This raises three fundamental questions:

- Can feature-ranking fidelity be retained without explicitly constructing the full affinity matrix?
- How should a limited representation budget be distributed between sparse local connectivity and low-rank spectral information?
- Under what conditions can an approximate feature ranking be certified rather than merely observed to be stable?

CLFS addresses these questions through a unified framework for graph approximation, feature-score evaluation, adaptive optimization and uncertainty quantification.

---

## 2. Mathematical formulation

Let a dataset be represented by

$$
X \in \mathbb{R}^{N \times d},
$$

where \(N\) is the number of observations and \(d\) is the number of candidate features.

For a symmetric affinity matrix \(W\), define the degree matrix and graph Laplacian as

$$
D=\operatorname{diag}(W\mathbf{1}),
\qquad
L=D-W.
$$

The Laplacian Score of a feature \(f\) is

$$
S(f)=
\frac{\widetilde{f}^{\top}L\widetilde{f}}
{\widetilde{f}^{\top}D\widetilde{f}},
$$

where degree-weighted centering is performed using

$$
\widetilde{f}
=
f-
\frac{\mathbf{1}^{\top}Df}
{\mathbf{1}^{\top}D\mathbf{1}}
\mathbf{1}.
$$

Lower scores identify features that vary smoothly over the underlying sample graph.

### Compact graph representation

CLFS replaces the dense affinity operator with a graph defined through sample–landmark connections:

$$
\widehat{W}=ZBZ^{\top},
$$

where:

- \(Z\in\mathbb{R}^{N\times m}\) is a sparse sample–landmark assignment matrix;
- \(m\ll N\) is the landmark budget;
- \(B\in\mathbb{R}^{m\times m}\) describes interactions between representatives.

For a low-rank landmark factorization,

$$
B\approx PP^{\top},
\qquad
P\in\mathbb{R}^{m\times q},
$$

the approximate affinity becomes

$$
\widehat{W}=ZPP^{\top}Z^{\top}.
$$

Graph-signal energies and degree-weighted moments can therefore be evaluated using sparse and low-rank matrix products, without materializing the full \(N\times N\) graph.

If each observation is connected to at most \(k\) landmarks, the retained sparse-factor representation requires

$$
\mathcal{O}(Nk+mq)
$$

storage, excluding the dataset, auxiliary workspaces and temporary numerical allocations.

Landmark generation, kernel evaluation, factor construction, feature scoring and adaptive optimization contribute separate computational costs. These components are measured explicitly in the experiments.

---

## 3. Framework architecture

```mermaid
flowchart TD
    A["Input dataset"] --> B["Train-fitted preprocessing"]
    B --> C["Landmark selection"]
    C --> D["Local sample-landmark assignment"]
    C --> E["Spectral / positive landmark factorization"]
    D --> F["Implicit graph operator"]
    E --> F
    F --> G["Approximate Laplacian Scores"]
    G --> H["Score and ranking sensitivity"]
    H --> I["Graph or factor refinement"]
    I --> F
    G --> J["Feature ranking"]
    J --> K["Conditional certification"]
    J --> L["Downstream learning"]
    K --> M["Certified decisions or abstention"]
```

The modular design enables individual graph constructors, refinement policies, numerical representations and certification procedures to be evaluated independently.

---

## 4. Method family

CLFS is implemented as a family of graph approximation and feature-ranking strategies rather than a single fixed configuration.

| Method | Principal mechanism |
| :--- | :--- |
| **CLFS-Sens** | Sensitivity-guided sparse graph refinement |
| **CLFS-Fixed** | Fixed sparse landmark projection |
| **CLFS-Clip** | Nonnegative modification of the representative affinity |
| **CLFS-Positive** | Positive low-rank landmark factorization |
| **CLFS-Probe** | Probe-guided adaptive refinement with an acceptance gate |
| **CLFS-Score** | Optimization of feature-score fidelity |
| **CLFS-Rank** | Score optimization combined with pairwise ranking objectives |
| **CLFS-Cone** | Cone-constrained spectral interpolation |
| **CLFS-Allocate** | Adaptive allocation between spectral rank and sparse connectivity |

The comparison includes exact Laplacian Score, standard Nyström approximation, stabilized Nyström representations, anchor graphs, nearest-neighbor graphs and conventional feature-selection baselines.

Graph-construction and coverage-selection adaptations inspired by related literature are included as explicitly identified adaptations, not as claims of exact reproduction of the original published algorithms.

---

## 5. Conditional certification

An important distinction in CLFS is the separation between empirical ranking fidelity and formal conditional ranking guarantees.

Suppose that the exact Laplacian Score of feature \(j\) satisfies

$$
S_j\in[\ell_j,u_j].
$$

For a candidate top-\(k\) feature set \(A\), the strict separation condition

$$
\max_{j\in A}u_j
<
\min_{j\notin A}\ell_j
$$

is sufficient to establish preservation of the candidate set, provided that the intervals are valid.

The implemented certification mechanisms include:

- analytical bounds based on landmark approximation geometry;
- reference-assisted numerical operator verification;
- hierarchical kernel bounds;
- sampled-pair confidence intervals;
- residual control variates;
- direct pairwise score-gap intervals;
- feature-level membership and exclusion decisions.

The probabilistic procedures use a declared per-run confidence budget. They do not provide deterministic guarantees, nor simultaneous coverage across the entire benchmark.

When the available evidence is insufficient, the procedure abstains from certification.

![Certification budget and abstention](FIGURES/20_certification_budget_and_abstention.png)

---

## 6. Experimental benchmark

The experimental program consists of four complementary research blocks.

| Research block | Registered | Completed | Failed | Skipped |
| :--- | ---: | ---: | ---: | ---: |
| Comprehensive graph-ranking benchmark | 23,386 | 22,647 | 137 | 602 |
| Positive-factor and refinement evaluation | 6,434 | 6,205 | 57 | 172 |
| Score-aware approximation and certification | 1,632 | 1,605 | 27 | 0 |
| Rank-aware, stabilized and large-scale evaluation | 594 | 580 | 14 | 0 |
| **Total** | **32,046** | **31,037** | **235** | **774** |

Smoke tests are excluded from these totals. Failed and skipped configurations are retained in the experimental records rather than silently removed or assigned artificial performance values.

### Benchmarking dimensions

The evaluation covers:

- ranking correlation and feature-score approximation error;
- top-feature intersection and ranking preservation;
- landmark-selection sensitivity;
- adaptive graph refinement;
- equal-storage-budget comparisons;
- scalability with increasing sample size;
- high-dimensional feature spaces;
- noisy and irrelevant features;
- irregular data geometry;
- class imbalance and minority-class utility;
- held-out classification and clustering;
- certificate coverage, applicability and abstention;
- numerical reliability and failure analysis;
- paired statistical comparisons and hyperparameter sensitivity.

### Datasets

The benchmark uses the OpenML-CC18 collection, complementary large-scale datasets and controlled synthetic problems.

| Large-scale dataset | Observations |
| :--- | ---: |
| [MNIST](https://www.openml.org/d/554) | 70,000 |
| [Fashion-MNIST](https://www.openml.org/d/40996) | 70,000 |
| [Devanagari Script](https://www.openml.org/d/40923) | 92,000 |
| [CIFAR-10](https://www.openml.org/d/40927) | 60,000 |
| Covertype | 581,012 |
| RCV1 | 804,414 |

Synthetic experiments investigate feature dimensionality, class imbalance, density variation, anisotropy, outliers, non-convex geometry and controlled corruption.

The raw datasets are intentionally not redistributed in this repository.

---

## 7. Representative experimental findings

### Ranking fidelity

The following results summarize the final fixed-configuration ranking study on 12 datasets and two seeds per dataset.

All displayed methods have 24 completed configurations in this particular comparison.

| Method | Spearman ↑ | Kendall ↑ | Top-20% Jaccard ↑ | Score MAE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Nyström | 0.9962 | 0.9814 | 0.9984 | 0.00239 |
| Nyström-Diag | **0.9970** | **0.9851** | 0.9984 | **0.00069** |
| Nyström-Cone | 0.7130 | 0.6113 | 0.6095 | 0.08616 |
| CLFS-Positive | 0.9541 | 0.8634 | 0.7877 | 0.02364 |
| CLFS-Score | 0.9552 | 0.8620 | 0.8083 | 0.01601 |
| CLFS-Rank | 0.9543 | 0.8595 | 0.8025 | 0.01576 |
| CLFS-Cone | 0.7347 | 0.6307 | 0.5830 | 0.09100 |

[Complete ranking statistics](V5/STATS/full/main_summary.csv)

These results illustrate that the strongest approximation in terms of ranking fidelity is not necessarily the most compact representation.

The score-aware and rank-aware sparse-factor methods retain substantially smaller graph representations. However, standard and diagonally stabilized Nyström achieve higher ranking agreement in this particular evaluation.

The additional ranking objective does not demonstrate a statistically significant improvement over the score-only optimization in this study.

![Matched ranking effects](FIGURES/03_matched_ranking_effects.png)

### Accuracy–resource trade-offs

Graph approximations are compared using both ranking accuracy and actual retained representation size.

![Accuracy and resource frontier](FIGURES/04_accuracy_resource_frontier.png)

The evaluation additionally imposes storage limits of 64, 128, 256 and 512 bytes per observation in the corresponding budget-controlled protocols.

![Equal storage comparison](FIGURES/10_equal_storage_tradeoffs.png)

A representation-storage constraint is distinguished from total process memory and temporary workspace consumption.

---

## 8. Large-scale performance

CLFS-Score was evaluated on complete datasets rather than exclusively on small subsamples.

| Dataset | Samples | Execution backend | Method time | Stored graph | Peak process RSS |
| :--- | ---: | :--- | ---: | ---: | ---: |
| MNIST | 70,000 | CUDA | 29.88 s | 7.18 MiB | 2,007.26 MiB |
| Fashion-MNIST | 70,000 | CUDA | 30.76 s | 7.18 MiB | 2,007.25 MiB |
| Covertype | 581,012 | CUDA | 11.99 s | 55.91 MiB | 2,371.25 MiB |
| RCV1 | 804,414 | CPU | 132.75 s | 77.21 MiB | 3,656.56 MiB |

Reported values are means over two completed runs in the full-dataset scaling study. Execution times are specific to the measured implementation, data representation, backend and hardware.

For Covertype, the stored graph size is approximately **10.2 times smaller** than that of the diagonally stabilized Nyström representation in the same scaling study.

For sparse RCV1, the stored CLFS-Score graph requires approximately **77 MiB**, compared with approximately **786 MiB** for the standard Nyström representation.

These reductions refer specifically to the retained graph representation, not to total RAM or VRAM consumption.

![Full dataset resource profiles](FIGURES/12_full_dataset_resources.png)

[Complete scalability statistics](V5/STATS/full/scaling_summary.csv)

Exact-reference evaluations are subject to predefined sample-size and computational-work limits. Consequently, successful full-dataset execution does not constitute evidence of exact-ranking preservation on those datasets.

---

## 9. Robustness and downstream learning

The experimental framework evaluates the behavior of graph-based feature selection beyond agreement with the exact Laplacian Score.

Downstream learners include:

- logistic regression;
- random forest;
- k-nearest neighbors;
- k-means clustering;
- multilabel classification on sparse RCV1.

Evaluations use held-out observations and multiple selected-feature fractions. Preprocessing and supervised downstream model fitting are separated from the test partition.

![Downstream classifier effects](FIGURES/16_downstream_classifier_effects.png)

Additional experiments investigate feature-space dimensionality, noise, irregular geometry and imbalanced classes.

| Study | Figure |
| :--- | :--- |
| High-dimensional feature spaces | [View figure](FIGURES/13_high_dimensional_robustness.pdf) |
| Noise and clean-reference agreement | [View figure](FIGURES/14_noise_and_clean_reference.pdf) |
| Irregular data geometry | [View figure](FIGURES/15_irregular_geometry.pdf) |
| Minority-class prediction | [View figure](FIGURES/18_minority_class_utility.pdf) |

The evaluation does not assume that improved approximation of the Laplacian Score necessarily yields improved predictive performance.

---

## 10. Scientific figure gallery

Twenty integrated figures summarize the experimental program.

| No. | Experimental analysis | Figure |
| ---: | :--- | :---: |
| 01 | Experimental coverage and execution status | [PDF](FIGURES/01_experimental_coverage.pdf) |
| 02 | Dataset-level ranking atlas | [PDF](FIGURES/02_benchmark_atlas.pdf) |
| 03 | Matched ranking effects and confidence intervals | [PDF](FIGURES/03_matched_ranking_effects.pdf) |
| 04 | Accuracy–resource Pareto analysis | [PDF](FIGURES/04_accuracy_resource_frontier.pdf) |
| 05 | Landmark-selection strategies | [PDF](FIGURES/05_landmark_selection.pdf) |
| 06 | Graph-component ablation | [PDF](FIGURES/06_graph_component_ablation.pdf) |
| 07 | Adaptive refinement and optimization | [PDF](FIGURES/07_refinement_and_optimization.pdf) |
| 08 | Hyperparameter sensitivity | [PDF](FIGURES/08_parameter_sensitivity.pdf) |
| 09 | Joint landmark and spectral-rank design | [PDF](FIGURES/09_joint_design_and_bandwidth.pdf) |
| 10 | Equal-storage-budget trade-offs | [PDF](FIGURES/10_equal_storage_tradeoffs.pdf) |
| 11 | Runtime scaling | [PDF](FIGURES/11_runtime_scaling.pdf) |
| 12 | Full-dataset resource consumption | [PDF](FIGURES/12_full_dataset_resources.pdf) |
| 13 | High-dimensional robustness | [PDF](FIGURES/13_high_dimensional_robustness.pdf) |
| 14 | Noise and clean-reference preservation | [PDF](FIGURES/14_noise_and_clean_reference.pdf) |
| 15 | Irregular geometry | [PDF](FIGURES/15_irregular_geometry.pdf) |
| 16 | Downstream classification effects | [PDF](FIGURES/16_downstream_classifier_effects.pdf) |
| 17 | Clustering and multilabel classification | [PDF](FIGURES/17_clustering_and_multilabel.pdf) |
| 18 | Minority-class utility | [PDF](FIGURES/18_minority_class_utility.pdf) |
| 19 | Operator bounds and stability proxies | [PDF](FIGURES/19_bounds_proxies_reference_audit.pdf) |
| 20 | Certification budget and abstention | [PDF](FIGURES/20_certification_budget_and_abstention.pdf) |

![Joint landmark and spectral-rank design](FIGURES/09_joint_design_and_bandwidth.png)

Every overview figure is accompanied by the underlying aggregated numerical data in `FIGURES/overview_tables/`.

---

## 11. Repository organization

```text
CLFS/
│
├── scripts/                    # Algorithm implementations and experiment engines
├── FIGURES/                    # Integrated scientific overview
│   ├── overview_tables/        # Numerical data behind the figures
│   ├── overview_index.csv
│   └── overview_manifest.json
│
├── V2/                         # Comprehensive benchmark
├── V3/                         # Positive-factor and refinement studies
├── V4/                         # Score-aware and certification studies
├── V5/                         # Rank-aware and full-data evaluation
│   ├── STATS/full/             # Experimental summaries
│   ├── FIGURES/full/           # Detailed experimental figures
│   ├── reports/                # Protocols and provenance
│   ├── logs/                   # Execution logs
│   └── queue.sqlite            # Experiment registry
│
├── _archives/                  # Archived per-run results and derived arrays
├── dataset_metadata/           # Dataset acquisition metadata, where available
├── build_clfs_overview.py     # Integrated visualization pipeline
├── restore_results.sh         # Restoration of archived experimental records
├── CLFS_V2_RUN.sh
├── CLFS_V3_ALL.sh
├── CLFS_V4_ALL.sh
└── CLFS_V5_ALL.sh
```

Versioned directories identify distinct experimental protocols. Figures and scientific comparisons use descriptive algorithm names rather than internal development-version identifiers.

---

## 12. Reproducibility

### Clone the repository

```bash
git clone https://github.com/cataug/CLFS.git
cd CLFS
```

### Software environment

The experimental implementation uses:

- Python;
- NumPy and SciPy;
- scikit-learn;
- pandas;
- PyTorch for supported GPU operations;
- joblib;
- psutil;
- Matplotlib.

The reported experiments include execution under Python 3.12, NumPy 1.26.4 and scikit-learn 1.5.2, with CPU execution and NVIDIA A100 GPU acceleration where applicable.

The launchers use an existing Python environment and do not automatically reinstall dependencies.

Configure the working directory and Python interpreter:

```bash
export CLFS_ROOT="$PWD"
export CLFS_PYTHON="$(command -v python)"
export CLFS_THREADS=2
```

### Restore detailed experimental records

The raw per-run results and derived feature-level arrays are archived to reduce the number of individually tracked files.

```bash
bash restore_results.sh "$PWD"
```

This step is not required for visualization when the aggregated CSV reports are already available.

### Regenerate the scientific overview

```bash
python build_clfs_overview.py \
    --root "$PWD" \
    --out "$PWD/FIGURES" \
    --dpi 300
```

Individual figures can be regenerated independently:

```bash
python build_clfs_overview.py \
    --root "$PWD" \
    --out "$PWD/FIGURES" \
    --only 4 10 12 16 20 \
    --dpi 300
```

The plotting pipeline reads existing experimental results. It does not recompute the algorithms or modify completed experiment records.

### Execute experiments

After obtaining the required datasets and reproducing the expected local data structure, the experimental studies can be executed using the corresponding launchers.

```bash
bash CLFS_V2_RUN.sh all 4 auto
bash CLFS_V3_ALL.sh all 4 auto
bash CLFS_V4_ALL.sh all 4 auto
bash CLFS_V5_ALL.sh all 4 auto
```

For CPU-only execution, replace `auto` with `cpu`.

To resume interrupted experiments:

```bash
bash CLFS_V5_ALL.sh resume 4 auto
```

To inspect execution status:

```bash
bash CLFS_V5_ALL.sh status
```

To regenerate the detailed statistical report:

```bash
bash CLFS_V5_ALL.sh report
```

Large-scale experiments may require substantial computational resources. Declared computational caps and dataset-availability checks are implemented to distinguish infeasible or unsupported configurations from successful runs.

---

## 13. Experimental integrity and limitations

The framework explicitly retains negative findings and unsupported configurations.

Several limitations are particularly important:

1. Standard Nyström remains a strong ranking-fidelity baseline and can outperform compact sparse-factor representations.
2. Nonpositive approximate graph degrees may prevent evaluation of the original signed Nyström representation.
3. Diagonal stabilization can repair degree-related numerical failures without guaranteeing nonnegative off-diagonal affinities.
4. Cone-constrained representations may sacrifice ranking accuracy in exchange for graph nonnegativity.
5. Closely spaced feature scores make strict top-feature certification difficult.
6. Probabilistic score-gap intervals provide conditional statistical guarantees, not deterministic certification.
7. Large-scale execution experiments do not establish exact-ranking agreement when the exact reference is computationally unavailable.
8. Later experimental blocks reuse datasets exposed during earlier development. They assess additional configurations and seeds, not independent external blind benchmarks.

The final gap-aware certificate study demonstrates additional certified decisions in some configurations, including complete top-20% certification in 2 of 16 rank-aware cases at the largest evaluated checkpoint for the small-reference protocol. Independent score intervals alone certified no complete sets at that checkpoint.

This outcome illustrates both the potential value of direct pairwise score-gap analysis and the practical difficulty of certification under limited evaluation budgets.

---

## 14. Research directions

The modular structure of CLFS provides a basis for further investigation of:

- geometry-aware and adaptive landmark allocation;
- class-distribution-sensitive representative selection;
- sparse spectral operators with stronger numerical stability;
- feature-ranking objectives beyond pointwise score preservation;
- tighter deterministic and probabilistic ranking certificates;
- adaptive computation under explicit memory and confidence budgets;
- distributed and streaming graph-spectral feature selection;
- independent external benchmarking.

The broader objective is to develop scalable graph-spectral learning methods whose approximation quality, computational efficiency and reliability can be assessed jointly.

---

## 15. Associated manuscript

**Graph-Spectral Feature Ranking with Conditional Certificates via Nyström Sketches and Adaptive Sparse Landmark Approximation**

Igor S. Masich, Ivan P. Malashin, Andrei P. Gantimurov, Vladimir A. Nelyub, Aleksei S. Borodulin and Vadim S. Tynchenko.

Artificial Intelligence Technology Scientific and Education Center, Bauman Moscow State Technical University.

### Citation

If you use this repository in academic research, please cite the associated manuscript or reference the repository:

```bibtex
@misc{clfs2026,
  author = {Masich, Igor S. and Malashin, Ivan P. and
            Gantimurov, Andrei P. and Nelyub, Vladimir A. and
            Borodulin, Aleksei S. and Tynchenko, Vadim S.},
  title = {CLFS: Certifiable Laplacian Feature Selection},
  year = {2026},
  howpublished = {\url{https://github.com/cataug/CLFS}}
}
```

---

**CLFS — scalable graph approximation, interpretable feature ranking and explicit uncertainty assessment.**
