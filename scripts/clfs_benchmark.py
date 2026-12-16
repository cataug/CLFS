#!/usr/bin/env python3

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import sys
import json
import time
import hashlib
import sqlite3
import argparse
import traceback
import threading
import itertools
import warnings
import platform
import multiprocessing as mp

from pathlib import Path
from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import scipy.sparse as sp
import psutil

from scipy.io import arff
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr
from scipy.optimize import linear_sum_assignment

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    confusion_matrix
)
from sklearn.datasets import (
    make_classification,
    make_blobs,
    make_moons
)

from statsmodels.stats.multitest import multipletests

from clfs_core import (
    Config,
    exact_ls,
    approximate_ls,
    compare,
    certificate_diagnostic,
    bandwidth,
    distances,
    kernel,
    weighted_moments,
    top_set,
    jaccard
)

ROOT = Path("/home/tahiti/CLFS_Revision")
DATA = ROOT / "datasets"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
STATS = ROOT / "STATS"
FIGURES = ROOT / "FIGURES"
CACHE = ROOT / "cache"
DB = ROOT / "benchmark.sqlite"

VERSION = "CLFS-REVISION-1.0"

SEEDS = list(range(10))
SMALL_SEEDS = list(range(5))

SUBSET = [
    "3", "31", "44", "300", "554", "1468",
    "1478", "1485", "1590", "4134",
    "40978", "40996"
]

CERT_DATASETS = [
    "31", "44", "300", "554", "1485", "4134"
]

LARGE_DATASETS = [
    "554", "40996", "40923", "40927",
    "23517", "covertype", "rcv1"
]

METHODS = [
    "exact",
    "nystrom",
    "anchor",
    "knn",
    "clfs_fixed",
    "clfs_random",
    "clfs_global",
    "clfs"
]

for p in (RESULTS, REPORTS, STATS, FIGURES, CACHE):
    p.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings(
    "ignore", category=RuntimeWarning
)


def log(message):
    print(
        f"[{time.strftime('%H:%M:%S')}] {message}",
        flush=True
    )


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]

    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())

    if isinstance(obj, np.generic):
        return clean(obj.item())

    if isinstance(obj, float) and not np.isfinite(obj):
        return None

    return obj


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(
        f".{os.getpid()}.tmp"
    )

    tmp.write_text(
        json.dumps(
            clean(obj),
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )
    )

    os.replace(tmp, path)


def stable_id(obj):
    return hashlib.sha256(
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":")
        ).encode()
    ).hexdigest()[:24]


def connect():
    db = sqlite3.connect(DB, timeout=120)

    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=120000")

    db.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            stage TEXT NOT NULL,
            config TEXT NOT NULL,
            status TEXT NOT NULL,
            error TEXT,
            started REAL,
            finished REAL
        )
    """)

    db.commit()
    return db


def dataset_ids():
    manifest = json.loads(
        (REPORTS / "dataset_manifest.json").read_text()
    )

    return [
        str(x)
        for x in manifest["resolved_cc18_data_ids"]
    ]


def job(stage, dataset, method, seed, **kwargs):
    return {
        "version": VERSION,
        "stage": stage,
        "dataset": str(dataset),
        "method": method,
        "seed": int(seed),
        "n": 2500,
        "landmarks": 256,
        "rank": 64,
        "k0": 8,
        "kmax": 20,
        "strategy": "minibatch",
        "tolerance": 0.005,
        "bandwidth_multiplier": 1.0,
        **kwargs
    }


def make_plan(profile):
    jobs = []
    ids = dataset_ids()

    seeds = SEEDS
    small = SMALL_SEEDS
    subset = SUBSET
    large = LARGE_DATASETS

    if profile == "smoke":
        ids = ["31", "44"]
        subset = ["31"]
        large = ["554"]
        seeds = [0]
        small = [0]

    # E01: main benchmark
    for ds, method, seed in itertools.product(
        ids, METHODS, seeds
    ):
        jobs.append(job("E01", ds, method, seed))

    # E02: landmark strategies
    strategies = [
        "random",
        "minibatch_random",
        "kmeans++",
        "minibatch",
        "farthest",
        "probcover"
    ]

    for ds, strategy, seed in itertools.product(
        subset, strategies, seeds
    ):
        jobs.append(job(
            "E02", ds, "clfs", seed,
            strategy=strategy
        ))

    # E03: component ablation
    variants = [
        "anchor",
        "anchor_adaptive",
        "clfs_fixed",
        "clfs_random",
        "clfs_global",
        "clfs"
    ]

    for ds, method, seed in itertools.product(
        subset, variants, seeds
    ):
        jobs.append(job("E03", ds, method, seed))

    # E04: conditional certification
    cert_ids = (
        CERT_DATASETS if profile != "smoke"
        else ["44"]
    )

    for ds, n, method, seed in itertools.product(
        cert_ids,
        [500, 1000, 2500],
        ["anchor", "nystrom", "clfs_fixed", "clfs"],
        small
    ):
        jobs.append(job(
            "E04", ds, method, seed, n=n,
            certificate=True
        ))

    # E05: downstream evaluation
    downstream_methods = [
        "all",
        "random",
        "variance",
        "fisher",
        "exact",
        "nystrom",
        "anchor",
        "clfs"
    ]

    for ds, method, seed in itertools.product(
        ids, downstream_methods, small
    ):
        jobs.append(job(
            "E05", ds, method, seed,
            downstream=True
        ))

    # E06: scaling with N
    sizes = [
        500, 1000, 2500, 5000,
        10000, 25000, 50000, 100000,
        250000, 500000, 0
    ]

    if profile == "smoke":
        sizes = [500, 1000]

    for ds, n, method, seed in itertools.product(
        large,
        sizes,
        ["exact", "nystrom", "anchor", "clfs"],
        small
    ):
        jobs.append(job(
            "E06", ds, method, seed,
            n=n, scaling=True
        ))

    # E07: scaling with D
    for geometry, d, method, seed in itertools.product(
        ["classification", "blobs"],
        [16, 64, 256, 512, 1024, 4096],
        ["exact", "nystrom", "anchor", "clfs"],
        small
    ):
        jobs.append(job(
            "E07", "synthetic", method, seed,
            n=2500, d=d, geometry=geometry
        ))

    # E08: noise robustness
    for ds, noise, level, method, seed in itertools.product(
        subset,
        ["gaussian", "irrelevant"],
        [0.0, 0.1, 0.3, 0.5],
        ["exact", "nystrom", "anchor", "clfs"],
        small
    ):
        jobs.append(job(
            "E08", ds, method, seed,
            noise=noise, noise_level=level
        ))

    # E09: class imbalance
    for ratio, method, seed in itertools.product(
        [1, 5, 10, 25, 50, 100],
        ["exact", "nystrom", "anchor", "clfs"],
        seeds
    ):
        jobs.append(job(
            "E09", "synthetic", method, seed,
            n=2500, d=64,
            geometry="classification",
            imbalance=ratio,
            downstream=True
        ))

    for method, seed in itertools.product(
        ["exact", "nystrom", "anchor", "clfs"],
        small
    ):
        jobs.append(job(
            "E09", "covertype", method, seed,
            n=10000, downstream=True
        ))

    # E10: irregular geometry
    for geometry, severity, method, seed in itertools.product(
        ["density", "moons", "anisotropic", "outliers"],
        [0.0, 0.25, 0.5, 1.0],
        ["exact", "nystrom", "anchor", "clfs"],
        small
    ):
        jobs.append(job(
            "E10", "synthetic", method, seed,
            n=2500, d=64,
            geometry=geometry,
            severity=severity
        ))

    # E11: hyperparameter sensitivity
    parameters = {
        "landmarks": [16, 32, 64, 128, 256, 512],
        "rank": [8, 16, 32, 64, 128],
        "k0": [4, 8, 12, 16],
        "kmax": [12, 20, 32, 48],
        "bandwidth_multiplier": [0.25, 0.5, 1.0, 2.0],
        "tolerance": [0.001, 0.005, 0.01, 0.05]
    }

    for ds, seed in itertools.product(subset, small):
        for parameter, values in parameters.items():
            for value in values:
                jobs.append(job(
                    "E11", ds, "clfs", seed,
                    parameter=parameter,
                    parameter_value=value,
                    **{parameter: value}
                ))

    # Joint landmark/rank sensitivity
    for ds, m, q, seed in itertools.product(
        subset[:6],
        [64, 128, 256, 512],
        [16, 32, 64, 128],
        small
    ):
        if q <= m:
            jobs.append(job(
                "E11", ds, "clfs", seed,
                landmarks=m, rank=q,
                parameter="landmark_rank_joint"
            ))

    # E12: equal-budget refinement comparison
    for ds, refinement, seed in itertools.product(
        subset,
        ["random", "distance", "residual", "sensitivity"],
        seeds
    ):
        jobs.append(job(
            "E12", ds, "clfs", seed,
            refinement=refinement,
            tolerance=-1.0
        ))

    if profile == "smoke":
        # At least one representative task per stage.
        selected = {}

        for item in jobs:
            key = (
                item["stage"],
                item["method"]
            )

            selected.setdefault(key, item)

        jobs = list(selected.values())

    return jobs


def initialize(profile):
    jobs = make_plan(profile)

    db = connect()

    for item in jobs:
        jid = stable_id(item)

        db.execute("""
            INSERT OR IGNORE INTO jobs
            (id, stage, config, status)
            VALUES (?, ?, ?, 'pending')
        """, (
            jid,
            item["stage"],
            json.dumps(item, sort_keys=True)
        ))

    db.commit()

    atomic_json(
        REPORTS / f"protocol_{profile}.json",
        {
            "version": VERSION,
            "profile": profile,
            "jobs": jobs,
            "seeds": SEEDS,
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "design_notes": [
                "Ranking reference is dense RBF Laplacian Score",
                "Certificate diagnostics are oracle-based",
                "External paper baselines are not implemented",
                "Categorical features use one-hot encoding",
                "Downstream preprocessing is fitted on train only"
            ]
        }
    )

    log(f"Planned configurations: {len(jobs)}")
    status()


def decode(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")

    return v


def read_openml(ds):
    folder = DATA / "openml" / str(ds)

    metadata = json.loads(
        (folder / "metadata.json").read_text()
    )

    records, schema = arff.loadarff(
        str(folder / "data.arff")
    )

    frame = pd.DataFrame(records)

    target = metadata.get("target")

    if target not in frame.columns:
        candidates = set(
            metadata.get("task_targets", {}).values()
        )

        candidates = [
            x for x in candidates
            if x in frame.columns
        ]

        if len(candidates) != 1:
            raise ValueError(
                f"Unresolved target: {ds}: {target}"
            )

        target = candidates[0]

    # Exclude explicitly ignored and row-ID attributes.
    import xml.etree.ElementTree as ET

    root = ET.parse(
        folder / "dataset.xml"
    ).getroot()

    ignored = set()

    for element in root.iter():
        tag = element.tag.split("}")[-1]

        if tag in (
            "ignore_attribute",
            "row_id_attribute"
        ) and element.text:
            ignored.update(
                x.strip()
                for x in element.text.split(",")
            )

    y = frame.pop(target).map(decode)

    valid = (
        y.notna()
        & (y.astype(str) != "?")
    )

    frame = frame.loc[valid].reset_index(drop=True)
    y = y.loc[valid].to_numpy()

    frame = frame.drop(
        columns=[
            c for c in ignored
            if c in frame.columns
        ],
        errors="ignore"
    )

    for column in frame.select_dtypes(
        include=["object"]
    ).columns:
        frame[column] = (
            frame[column]
            .map(decode)
            .replace("?", np.nan)
        )

    return frame, y


def synthetic(cfg):
    n = cfg["n"] or 2500
    d = cfg.get("d", 64)
    seed = cfg["seed"]
    geometry = cfg.get("geometry", "classification")
    severity = cfg.get("severity", 0.0)
    rng = np.random.default_rng(seed)

    if geometry == "classification":
        ratio = cfg.get("imbalance", 1)

        X, y = make_classification(
            n_samples=n,
            n_features=d,
            n_informative=max(2, d // 4),
            n_redundant=max(0, d // 8),
            n_classes=2,
            weights=[
                ratio / (ratio + 1),
                1 / (ratio + 1)
            ],
            flip_y=0,
            random_state=seed
        )

    elif geometry == "moons":
        Z, y = make_moons(
            n_samples=n,
            noise=0.02 + 0.3 * severity,
            random_state=seed
        )

        projection = rng.normal(
            size=(2, d)
        )

        X = Z @ projection

        X += rng.normal(
            scale=0.05,
            size=X.shape
        )

    else:
        X, y = make_blobs(
            n_samples=n,
            n_features=d,
            centers=4,
            random_state=seed
        )

        if geometry == "density":
            X[y == 0] *= 1 + 4 * severity

        elif geometry == "anisotropic":
            X *= np.geomspace(
                1,
                1 + 30 * severity,
                d
            )

        elif geometry == "outliers":
            count = int(n * severity * 0.1)

            ids = rng.choice(
                n, count, replace=False
            )

            X[ids] += rng.normal(
                scale=20,
                size=(count, d)
            )

    return X, y


def load_data(cfg):
    ds = cfg["dataset"]

    if ds == "synthetic":
        return synthetic(cfg)

    if ds == "covertype":
        with np.load(
            DATA / "large/covertype/data.npz",
            allow_pickle=False
        ) as f:
            return f["X"], f["y"]

    if ds == "rcv1":
        folder = DATA / "large/rcv1"

        return (
            sp.load_npz(folder / "X.npz").tocsr(),
            sp.load_npz(folder / "y.npz").tocsr()
        )

    return read_openml(ds)


def take(X, ids):
    if isinstance(X, pd.DataFrame):
        return X.iloc[ids].reset_index(drop=True)

    return X[ids]


def subsample(X, y, n, seed):
    if n <= 0 or n >= X.shape[0]:
        return X, y

    rng = np.random.default_rng(seed)

    ids = rng.choice(
        X.shape[0], n, replace=False
    )

    return take(X, ids), y[ids]


def preprocess(train, test=None):
    if sp.issparse(train):
        # RCV1 already contains sparse normalized text features.
        A = train.astype(np.float32).tocsr()

        B = (
            test.astype(np.float32).tocsr()
            if test is not None else None
        )

        return A, B

    if isinstance(train, pd.DataFrame):
        numeric = train.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        categorical = [
            c for c in train.columns
            if c not in numeric
        ]

        transformers = []

        if numeric:
            transformers.append((
                "numeric",
                Pipeline([
                    (
                        "impute",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True
                        )
                    ),
                    ("scale", StandardScaler())
                ]),
                numeric
            ))

        if categorical:
            transformers.append((
                "categorical",
                Pipeline([
                    (
                        "impute",
                        SimpleImputer(
                            strategy="most_frequent",
                            keep_empty_features=True
                        )
                    ),
                    (
                        "encode",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=True,
                            dtype=np.float32
                        )
                    )
                ]),
                categorical
            ))

        transform = ColumnTransformer(
            transformers,
            sparse_threshold=0.3
        )

    else:
        transform = Pipeline([
            (
                "impute",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            ),
            ("scale", StandardScaler())
        ])

    A = transform.fit_transform(train)

    B = (
        transform.transform(test)
        if test is not None else None
    )

    A = A.astype(np.float32)

    if B is not None:
        B = B.astype(np.float32)

    return A, B


def apply_noise(X, cfg):
    noise = cfg.get("noise")
    level = cfg.get("noise_level", 0.0)

    if not noise or level == 0:
        return X

    if sp.issparse(X):
        required = X.shape[0] * X.shape[1] * 4

        if required > 2 * 1024**3:
            raise MemoryError(
                "Noise experiment exceeds dense budget"
            )

        X = X.toarray()

    rng = np.random.default_rng(cfg["seed"])

    if noise == "gaussian":
        return (
            X + rng.normal(
                scale=level,
                size=X.shape
            )
        ).astype(np.float32)

    count = max(
        1, int(X.shape[1] * level)
    )

    return np.column_stack([
        X,
        rng.normal(
            size=(X.shape[0], count)
        )
    ]).astype(np.float32)


def probcover(X, cfg):
    """
    Greedy fixed-radius coverage baseline.

    Explicitly not Fermat ProbCover.
    Radius estimated from sampled pairwise distances.
    """

    n = X.shape[0]
    m = min(cfg.landmarks, n)
    rng = np.random.default_rng(cfg.seed)

    pool = rng.choice(
        n, min(n, 4000), replace=False
    )

    P = X[pool]
    D = distances(P, P)

    nonzero = D[D > 0]

    radius2 = (
        np.quantile(nonzero, 0.1)
        if nonzero.size else 1.0
    )

    coverage = D <= radius2

    covered = np.zeros(len(pool), dtype=bool)
    available = np.ones(len(pool), dtype=bool)

    selected = []

    for _ in range(min(m, len(pool))):
        gains = coverage[:, ~covered].sum(axis=1)
        gains[~available] = -1

        index = int(np.argmax(gains))

        selected.append(index)
        available[index] = False
        covered |= coverage[index]

    A = P[selected]

    return A.toarray() if sp.issparse(A) else A


def knn_ls(X, cfg):
    start = time.perf_counter()

    n = X.shape[0]
    k = min(cfg.k0 + 1, n)

    model = NearestNeighbors(
        n_neighbors=k,
        algorithm="brute",
        n_jobs=1
    )

    model.fit(X)

    rows = []
    cols = []
    vals = []

    sigma2 = (
        bandwidth(X, cfg.seed)
        * cfg.bandwidth_multiplier**2
    )

    for a in range(0, n, cfg.block):
        b = min(a + cfg.block, n)

        d, ids = model.kneighbors(X[a:b])

        r = np.repeat(
            np.arange(a, b), k
        )

        c = ids.ravel()
        w = np.exp(
            -(d.ravel()**2) / sigma2
        )

        valid = r != c

        rows.append(r[valid])
        cols.append(c[valid])
        vals.append(w[valid])

    W = sp.csr_matrix(
        (
            np.concatenate(vals),
            (
                np.concatenate(rows),
                np.concatenate(cols)
            )
        ),
        shape=(n, n)
    )

    W = (W + W.T) * 0.5

    degree = np.asarray(
        W.sum(axis=1)
    ).ravel()

    mean, variance = weighted_moments(
        X, degree
    )

    energy = np.zeros(X.shape[1])

    for a in range(
        0, X.shape[1], cfg.feature_block
    ):
        b = min(
            a + cfg.feature_block,
            X.shape[1]
        )

        V = X[:, a:b]

        if sp.issparse(V):
            V = V.toarray()

        V = V - mean[a:b]

        affinity = np.sum(
            V * (W @ V),
            axis=0
        )

        energy[a:b] = (
            variance[a:b] - affinity
        )

    scores = energy / (
        variance + cfg.delta
    )

    scores[variance <= cfg.delta] = np.nan

    return {
        "scores": scores,
        "energy": energy,
        "variance": variance,
        "degree": degree,
        "runtime": time.perf_counter() - start,
        "graph_bytes": (
            W.data.nbytes
            + W.indices.nbytes
            + W.indptr.nbytes
        ),
        "history": []
    }


def make_config(item, n):
    m = min(item["landmarks"], n)

    cfg = Config(
        landmarks=m,
        rank=min(item["rank"], m),
        k0=min(item["k0"], m),
        kmax=min(
            max(item["k0"], item["kmax"]),
            m
        ),
        strategy=item["strategy"],
        tolerance=item["tolerance"],
        bandwidth_multiplier=item[
            "bandwidth_multiplier"
        ],
        seed=item["seed"],
        block=512,
        feature_block=128
    )

    method = item["method"]

    if method == "anchor":
        cfg.method = "anchor"
        cfg.refinement = "none"

    elif method == "anchor_adaptive":
        cfg.method = "anchor"

    elif method == "nystrom":
        cfg.method = "nystrom"
        cfg.refinement = "none"

    elif method == "clfs_fixed":
        cfg.refinement = "none"

    elif method == "clfs_random":
        cfg.refinement = "random"

    elif method == "clfs_global":
        cfg.local_sigma = False

    if "refinement" in item:
        cfg.refinement = item["refinement"]

    return cfg


def variance_scores(X):
    if sp.issparse(X):
        mean = np.asarray(
            X.mean(axis=0)
        ).ravel()

        second = np.asarray(
            X.multiply(X).mean(axis=0)
        ).ravel()

        return -(second - mean**2)

    return -np.var(X, axis=0)


def fisher_scores(X, y):
    overall = np.asarray(
        X.mean(axis=0)
    ).ravel()

    between = np.zeros(X.shape[1])
    within = np.zeros(X.shape[1])

    for label in np.unique(y):
        V = X[y == label]
        mu = np.asarray(
            V.mean(axis=0)
        ).ravel()

        between += (
            V.shape[0] * (mu - overall)**2
        )

        within += (
            -variance_scores(V)
            * V.shape[0]
        )

    return -between / (
        within + 1e-12
    )


def rank(X, item, device="cpu", y=None):
    method = item["method"]
    cfg = make_config(item, X.shape[0])

    start = time.perf_counter()

    if method == "all":
        scores = np.arange(
            X.shape[1], dtype=float
        )

    elif method == "random":
        scores = np.random.default_rng(
            cfg.seed
        ).random(X.shape[1])

    elif method == "variance":
        scores = variance_scores(X)

    elif method == "fisher":
        scores = fisher_scores(X, y)

    elif method == "exact":
        result = exact_ls(
            X, cfg, device=device
        )

        result["runtime"] = (
            time.perf_counter() - start
        )

        return result

    elif method == "knn":
        return knn_ls(X, cfg)

    else:
        import clfs_core

        original = clfs_core.landmarks

        try:
            if cfg.strategy == "probcover":
                clfs_core.landmarks = probcover

            return approximate_ls(X, cfg)

        finally:
            clfs_core.landmarks = original

    return {
        "scores": scores,
        "runtime": time.perf_counter() - start,
        "history": []
    }


def reference_for(X, item, device):
    # Same reference kernel, bandwidth and sample.
    ref = dict(item)
    ref["method"] = "exact"

    return rank(X, ref, device)


def cluster_accuracy(y, predicted):
    labels, yt = np.unique(
        y, return_inverse=True
    )

    clusters, yp = np.unique(
        predicted, return_inverse=True
    )

    matrix = np.zeros(
        (len(labels), len(clusters)),
        dtype=np.int64
    )

    np.add.at(matrix, (yt, yp), 1)

    a, b = linear_sum_assignment(-matrix)

    return float(
        matrix[a, b].sum() / len(y)
    )


def downstream(X, y, item, device):
    if sp.issparse(y):
        raise NotImplementedError(
            "Multilabel downstream RCV1 requires "
            "a separate evaluation protocol"
        )

    y = np.asarray(y).ravel()

    labels, counts = np.unique(
        y, return_counts=True
    )

    # Remove classes that cannot be split.
    valid = np.isin(
        y, labels[counts >= 2]
    )

    X = take(X, np.flatnonzero(valid))
    y = y[valid]

    ids = np.arange(len(y))

    train, test = train_test_split(
        ids,
        test_size=0.25,
        random_state=item["seed"],
        stratify=y
    )

    A, B = preprocess(
        take(X, train),
        take(X, test)
    )

    A = apply_noise(A, item)

    ranking = rank(
        A, item, device, y[train]
    )

    scores = ranking["scores"]

    output = []

    fractions = (
        [1.0]
        if item["method"] == "all"
        else [0.1, 0.25, 0.5, 0.75]
    )

    for fraction in fractions:
        k = max(
            1, int(A.shape[1] * fraction)
        )

        features = top_set(scores, k)

        if not len(features):
            continue

        AT = A[:, features]
        BT = B[:, features]

        models = {
            "logistic": LogisticRegression(
                max_iter=1000,
                random_state=item["seed"]
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=100,
                n_jobs=1,
                random_state=item["seed"]
            ),
            "knn5": KNeighborsClassifier(
                n_neighbors=min(5, len(train)),
                n_jobs=1
            )
        }

        train_labels, train_counts = np.unique(
            y[train], return_counts=True
        )

        minority = train_labels[
            np.argmin(train_counts)
        ]

        for name, model in models.items():
            start = time.perf_counter()

            model.fit(AT, y[train])
            prediction = model.predict(BT)

            minority_mask = y[test] == minority

            output.append({
                "classifier": name,
                "fraction": fraction,
                "selected_features": len(features),
                "accuracy": accuracy_score(
                    y[test], prediction
                ),
                "macro_f1": f1_score(
                    y[test], prediction,
                    average="macro",
                    zero_division=0
                ),
                "balanced_accuracy": (
                    balanced_accuracy_score(
                        y[test], prediction
                    )
                ),
                "minority_recall": (
                    float(np.mean(
                        prediction[minority_mask]
                        == minority
                    ))
                    if minority_mask.any()
                    else None
                ),
                "runtime": (
                    time.perf_counter() - start
                )
            })

        model = KMeans(
            n_clusters=len(np.unique(y[train])),
            n_init=10,
            random_state=item["seed"]
        )

        model.fit(AT)
        predicted = model.predict(BT)

        output.append({
            "classifier": "kmeans",
            "fraction": fraction,
            "selected_features": len(features),
            "cluster_accuracy": cluster_accuracy(
                y[test], predicted
            ),
            "nmi": normalized_mutual_info_score(
                y[test], predicted
            ),
            "ari": adjusted_rand_score(
                y[test], predicted
            )
        })

    return {
        "downstream": output,
        "ranking_runtime": ranking["runtime"],
        "n_train": len(train),
        "n_test": len(test),
        "n_features": A.shape[1]
    }


class ResourceMonitor:
    def __init__(self):
        self.stop_event = threading.Event()
        self.process = psutil.Process()
        self.peak = 0

    def sample(self):
        while not self.stop_event.is_set():
            try:
                rss = self.process.memory_info().rss

                self.peak = max(
                    self.peak, rss
                )

            except psutil.Error:
                pass

            self.stop_event.wait(0.05)

    def __enter__(self):
        self.thread = threading.Thread(
            target=self.sample,
            daemon=True
        )

        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        self.thread.join()


def execute(item, device):
    jid = stable_id(item)

    output = {
        "run_id": jid,
        **item,
        "device": device,
        "status": "done"
    }

    start = time.perf_counter()

    if device == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats()

    with ResourceMonitor() as monitor:
        X, y = load_data(item)

        requested = item["n"]

        if (
            item["stage"] == "E06"
            and requested > X.shape[0]
        ):
            return {
                **output,
                "status": "skipped",
                "reason": "requested N exceeds dataset size"
            }

        X, y = subsample(
            X, y,
            requested,
            item["seed"]
        )

        n = X.shape[0]

        output["n_actual"] = n

        # Explicit resource limits, not fabricated OOM results.
        if (
            item["method"] == "exact"
            and n > 10000
        ):
            return {
                **output,
                "status": "skipped",
                "reason": "exact quadratic reference budget"
            }

        if item.get("downstream"):
            output.update(
                downstream(X, y, item, device)
            )

        else:
            X, _ = preprocess(X)

            clean_X = X

            X = apply_noise(X, item)

            output["n_features"] = X.shape[1]
            output["sparse"] = sp.issparse(X)

            result = rank(
                X, item, device, y
            )

            output["runtime_method"] = result[
                "runtime"
            ]

            output["graph_bytes"] = result.get(
                "graph_bytes"
            )

            output["timing"] = result.get(
                "timing", {}
            )

            output["nnz"] = result.get("nnz")

            output["mean_width"] = result.get(
                "mean_width"
            )

            # Exact reference only where actually computed.
            if n <= 2500 or (
                item["stage"] == "E06"
                and n <= 5000
            ):
                if item["method"] == "exact":
                    reference = result

                else:
                    reference = reference_for(
                        X, item, device
                    )

                output.update(compare(
                    reference["scores"],
                    result["scores"]
                ))

                if item["stage"] == "E04":
                    output["certificate"] = (
                        certificate_diagnostic(
                            reference, result
                        )
                    )

                if item["stage"] == "E08":
                    clean_reference = reference_for(
                        clean_X, item, device
                    )

                    original_d = clean_X.shape[1]

                    output["clean_reference_agreement"] = (
                        compare(
                            clean_reference["scores"],
                            result["scores"][:original_d]
                        )
                    )

                if item["stage"] == "E12":
                    trajectory = []

                    for h in result.get(
                        "history", []
                    ):
                        trajectory.append({
                            **{
                                k: v
                                for k, v in h.items()
                                if k != "scores"
                            },
                            **compare(
                                reference["scores"],
                                h["scores"]
                            )
                        })

                    output["trajectory"] = trajectory

            output["scores"] = result["scores"]

            if item["stage"] == "E09":
                output["class_counts"] = {
                    str(k): int(v)
                    for k, v in zip(
                        *np.unique(
                            y, return_counts=True
                        )
                    )
                }

    output["runtime_total"] = (
        time.perf_counter() - start
    )

    output["peak_rss_bytes"] = monitor.peak

    if device == "cuda":
        import torch

        output["peak_vram_bytes"] = (
            torch.cuda.max_memory_allocated()
        )

    return output


def worker(item, device):
    jid = stable_id(item)

    path = (
        RESULTS / item["stage"] / f"{jid}.json"
    )

    db = connect()

    db.execute("""
        UPDATE jobs
        SET status='running', started=?
        WHERE id=?
    """, (time.time(), jid))

    db.commit()

    try:
        result = execute(item, device)
        status_value = result["status"]
        error = None

    except NotImplementedError as exc:
        status_value = "blocked"
        error = str(exc)

        result = {
            **item,
            "run_id": jid,
            "status": status_value,
            "error": error
        }

    except Exception as exc:
        status_value = "failed"
        error = traceback.format_exc()

        result = {
            **item,
            "run_id": jid,
            "status": status_value,
            "error": str(exc),
            "traceback": error
        }

    atomic_json(path, result)

    db.execute("""
        UPDATE jobs
        SET status=?, error=?, finished=?
        WHERE id=?
    """, (
        status_value,
        error,
        time.time(),
        jid
    ))

    db.commit()
    db.close()

    return (
        jid,
        item["stage"],
        item["dataset"],
        item["method"],
        status_value
    )


def run(workers, device, stages, limit):
    db = connect()

    db.execute("""
        UPDATE jobs
        SET status='pending'
        WHERE status='running'
    """)

    db.commit()

    rows = db.execute("""
        SELECT config FROM jobs
        WHERE status='pending'
        ORDER BY stage, id
    """).fetchall()

    items = [
        json.loads(row[0])
        for row in rows
    ]

    if stages:
        items = [
            x for x in items
            if x["stage"] in stages
        ]

    if limit:
        items = items[:limit]

    if device == "cuda":
        workers = 1

    log(
        f"RUN jobs={len(items)} "
        f"workers={workers} device={device}"
    )

    if workers == 1:
        for i, item in enumerate(items, 1):
            result = worker(item, device)

            log(
                f"{i}/{len(items)} "
                + " | ".join(result)
            )

    else:
        context = mp.get_context("spawn")

        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context
        ) as pool:
            futures = {
                pool.submit(worker, item, device): item
                for item in items
            }

            for i, future in enumerate(
                as_completed(futures), 1
            ):
                try:
                    result = future.result()

                    log(
                        f"{i}/{len(items)} "
                        + " | ".join(result)
                    )

                except Exception as exc:
                    log(f"WORKER ERROR: {exc}")

    status()


def status():
    db = connect()

    rows = db.execute("""
        SELECT stage, status, COUNT(*)
        FROM jobs
        GROUP BY stage, status
        ORDER BY stage, status
    """).fetchall()

    groups = {}

    for stage, state, count in rows:
        groups.setdefault(stage, {})[state] = count

    log("=" * 70)

    for stage, states in groups.items():
        total = sum(states.values())

        log(
            f"{stage}: "
            f"{states.get('done', 0)}/{total} done | "
            f"{states}"
        )

    log("=" * 70)


def collect():
    records = []
    downstream_rows = []
    certificate_rows = []
    trajectories = []

    for path in RESULTS.glob("E*/*.json"):
        try:
            row = json.loads(path.read_text())

        except Exception:
            continue

        base = {
            k: v
            for k, v in row.items()
            if not isinstance(v, (list, dict))
        }

        records.append(base)

        for result in row.get(
            "downstream", []
        ):
            downstream_rows.append({
                **base, **result
            })

        if row.get("certificate"):
            certificate_rows.append({
                **base,
                **row["certificate"]
            })

        for h in row.get("trajectory", []):
            trajectories.append({
                **base, **h
            })

    tables = {
        "all_runs": records,
        "downstream": downstream_rows,
        "certification": certificate_rows,
        "refinement_trajectories": trajectories
    }

    for name, rows in tables.items():
        frame = pd.DataFrame(rows)

        frame.to_csv(
            STATS / f"{name}.csv",
            index=False
        )

        log(f"{name}: {len(frame)} rows")

    return pd.DataFrame(records)


def statistics():
    df = collect()

    if df.empty:
        log("No results available")
        return

    valid = df[df["status"] == "done"]

    numeric = [
        c for c in (
            "spearman",
            "kendall",
            "score_mae",
            "score_rmse",
            "runtime_method",
            "runtime_total",
            "peak_rss_bytes",
            "peak_vram_bytes",
            "graph_bytes"
        )
        if c in valid.columns
    ]

    for stage, frame in valid.groupby("stage"):
        if not numeric:
            continue

        frame.groupby("method")[numeric].agg([
            "count",
            "mean",
            "std",
            "median",
            "min",
            "max"
        ]).to_csv(
            STATS / f"{stage}_summary.csv"
        )

    if "spearman" not in valid.columns:
        return

    main = valid[
        (valid["stage"] == "E01")
        & (valid["method"] != "exact")
    ]

    paired = main.pivot_table(
        index="dataset",
        columns="method",
        values="spearman",
        aggfunc="mean"
    ).dropna()

    paired.to_csv(
        STATS / "E13_paired_datasets.csv"
    )

    report = {
        "metric": "spearman",
        "unit": "dataset",
        "complete_datasets": len(paired),
        "methods": list(paired.columns),
        "comparisons": []
    }

    if (
        len(paired) >= 5
        and paired.shape[1] >= 3
    ):
        test = friedmanchisquare(
            *[
                paired[c].to_numpy()
                for c in paired.columns
            ]
        )

        report["friedman"] = {
            "statistic": test.statistic,
            "p": test.pvalue
        }

    if "clfs" in paired.columns:
        for method in paired.columns:
            if method == "clfs":
                continue

            difference = (
                paired["clfs"] - paired[method]
            ).to_numpy()

            if not len(difference):
                continue

            if np.allclose(difference, 0):
                p = 1.0
                statistic = 0.0

            else:
                test = wilcoxon(difference)
                p = float(test.pvalue)
                statistic = float(test.statistic)

            report["comparisons"].append({
                "method": method,
                "n_datasets": len(difference),
                "statistic": statistic,
                "p": p,
                "median_difference": np.median(
                    difference
                ),
                "wins": int((difference > 0).sum()),
                "ties": int((difference == 0).sum()),
                "losses": int((difference < 0).sum())
            })

        if report["comparisons"]:
            adjusted = multipletests(
                [
                    x["p"]
                    for x in report["comparisons"]
                ],
                method="holm"
            )[1]

            for row, p in zip(
                report["comparisons"], adjusted
            ):
                row["p_holm"] = float(p)

    atomic_json(
        STATS / "E13_statistics.json",
        report
    )

    log("Statistical analysis saved")


def figures():
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "#FAF8F2",
        "axes.facecolor": "#FCFAF5",
        "savefig.facecolor": "#FAF8F2",
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 17,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False
    })

    df = collect()

    if df.empty:
        return

    df = df[df["status"] == "done"]

    colors = plt.cm.viridis(
        np.linspace(0.12, 0.88, 12)
    )

    def save(fig, name):
        fig.tight_layout()

        for extension in ("pdf", "png"):
            fig.savefig(
                FIGURES / f"{name}.{extension}",
                dpi=300,
                bbox_inches="tight"
            )

        plt.close(fig)

    for stage in (
        "E01", "E02", "E03",
        "E04", "E08", "E10", "E11"
    ):
        frame = df[df["stage"] == stage]

        if (
            frame.empty
            or "spearman" not in frame.columns
        ):
            continue

        group_column = {
            "E02": "strategy",
            "E11": "parameter"
        }.get(stage, "method")

        groups = []

        for name, group in frame.groupby(
            group_column
        ):
            values = (
                group["spearman"]
                .dropna()
                .to_numpy()
            )

            if len(values):
                groups.append((name, values))

        if not groups:
            continue

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        boxes = ax.boxplot(
            [x[1] for x in groups],
            labels=[x[0] for x in groups],
            patch_artist=True,
            showfliers=False
        )

        for i, patch in enumerate(
            boxes["boxes"]
        ):
            patch.set_facecolor(
                colors[i % len(colors)]
            )
            patch.set_alpha(0.7)

        ax.set_ylabel("Spearman correlation")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)

        save(fig, f"{stage}_ranking")

    for stage, xcol in (
        ("E06", "n_actual"),
        ("E07", "n_features")
    ):
        frame = df[df["stage"] == stage]

        for metric in (
            "runtime_method",
            "peak_rss_bytes",
            "graph_bytes"
        ):
            if (
                frame.empty
                or metric not in frame.columns
            ):
                continue

            fig, ax = plt.subplots(
                figsize=(9, 6)
            )

            for i, (method, group) in enumerate(
                frame.groupby("method")
            ):
                summary = group.groupby(
                    xcol
                )[metric].median().dropna()

                if summary.empty:
                    continue

                ax.plot(
                    summary.index,
                    summary.values,
                    marker="o",
                    linewidth=2.3,
                    color=colors[i % len(colors)],
                    label=method
                )

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(xcol)
            ax.set_ylabel(metric)
            ax.grid(alpha=0.2)
            ax.legend()

            save(fig, f"{stage}_{metric}")

    log(f"Figures saved to {FIGURES}")


def reproducibility():
    import subprocess
    import sklearn
    import scipy

    packages = subprocess.run(
        [
            sys.executable,
            "-m", "pip", "freeze"
        ],
        capture_output=True,
        text=True
    ).stdout

    (REPORTS / "environment_freeze.txt").write_text(
        packages
    )

    hashes = {}

    for path in (ROOT / "scripts").glob("*.py"):
        hashes[path.name] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    atomic_json(
        REPORTS / "E14_reproducibility.json",
        {
            "version": VERSION,
            "python": sys.version,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "script_sha256": hashes,
            "dataset_manifest": str(
                REPORTS / "dataset_manifest.json"
            ),
            "external_baselines": {
                "Fermat ProbCover": "not implemented",
                "L-ASCRA": "not implemented",
                "SBSC": "not implemented",
                "GC-SPM": "not implemented",
                "gravitational attraction": "not implemented",
                "dispersion graph": "not implemented"
            }
        }
    )

    log("Reproducibility report saved")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=[
            "init", "run", "status",
            "stats", "figures",
            "reproducibility", "retry"
        ]
    )

    parser.add_argument(
        "--profile",
        choices=["smoke", "full"],
        default="full"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--stages",
        nargs="*"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.command == "init":
        initialize(args.profile)

    elif args.command == "run":
        run(
            args.workers,
            args.device,
            args.stages,
            args.limit
        )

    elif args.command == "status":
        status()

    elif args.command == "stats":
        statistics()

    elif args.command == "figures":
        figures()

    elif args.command == "reproducibility":
        reproducibility()

    elif args.command == "retry":
        db = connect()

        db.execute("""
            UPDATE jobs
            SET status='pending'
            WHERE status='failed'
        """)

        db.commit()

        status()


if __name__ == "__main__":
    main()

