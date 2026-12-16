import os
import sys
import re
import json
import shutil
import hashlib
import platform
import importlib
import importlib.util
from pathlib import Path
from collections import Counter

import numpy as np
from scipy import sparse

ROOT = Path("/home/tahiti/CLFS_Revision")
DATA = ROOT / "datasets"
REPORT = ROOT / "reports" / "benchmark_audit.json"

def log(*args):
    print(*args, flush=True)

def inspect_arff(path):
    attributes = []
    sparse_rows = 0
    dense_rows = 0
    missing_rows = 0
    in_data = False

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("%"):
                continue

            if not in_data:
                if line.lower().startswith("@attribute"):
                    attributes.append(line)

                elif line.lower().startswith("@data"):
                    in_data = True

            else:
                if line.startswith("{"):
                    sparse_rows += 1
                else:
                    dense_rows += 1

                if "?" in line:
                    missing_rows += 1

    types = Counter()

    for attr in attributes:
        if re.search(
            r"\b(numeric|real|integer)\s*$",
            attr,
            re.I
        ):
            types["numeric"] += 1
        elif "{" in attr:
            types["nominal"] += 1
        else:
            types["other"] += 1

    return {
        "rows": sparse_rows + dense_rows,
        "dense_rows": dense_rows,
        "sparse_rows": sparse_rows,
        "attributes": len(attributes),
        "attribute_types": dict(types),
        "rows_with_possible_missing": missing_rows,
        "header_valid": in_data,
        "bytes": path.stat().st_size
    }

log("=" * 90)
log("CLFS REVISION — FULL DATA AND ENVIRONMENT AUDIT")
log("=" * 90)

report = {
    "python": sys.version,
    "python_executable": sys.executable,
    "platform": platform.platform(),
    "cpu_count": os.cpu_count(),
    "libraries": {},
    "datasets": [],
    "errors": []
}

libraries = [
    "numpy", "scipy", "pandas", "sklearn",
    "torch", "cupy", "cuml", "faiss",
    "joblib", "psutil", "threadpoolctl",
    "matplotlib", "statsmodels", "pyarrow",
    "openml", "arff", "liac_arff",
    "networkx", "numba", "h5py"
]

log("\n[LIBRARIES]")

for name in libraries:
    try:
        if importlib.util.find_spec(name) is None:
            raise ImportError("not installed")

        module = importlib.import_module(name)
        version = getattr(module, "__version__", "available")

        report["libraries"][name] = {
            "available": True,
            "version": str(version)
        }

        log(f"  OK      {name:20s} {version}")

    except Exception as e:
        report["libraries"][name] = {
            "available": False,
            "error": str(e)
        }

        log(f"  MISSING {name:20s} {e}")

log("\n[GPU]")

try:
    import torch

    report["cuda"] = {
        "available": torch.cuda.is_available(),
        "devices": []
    }

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)

        info = {
            "index": i,
            "name": props.name,
            "total_gib": total / 1024**3,
            "free_gib": free / 1024**3
        }

        report["cuda"]["devices"].append(info)
        log(info)

except Exception as e:
    log("GPU inspection failed:", e)

manifest_path = ROOT / "reports/dataset_manifest.json"

if not manifest_path.exists():
    raise RuntimeError("Dataset manifest not found")

manifest = json.loads(manifest_path.read_text())

log("\n[DOWNLOAD MANIFEST]")
log("Tasks:", len(manifest.get("tasks", [])))
log("Datasets:", len(manifest.get("datasets", [])))
log("Download failures:", manifest.get("failures", []))

log("\n[OPENML DATASETS]")

folders = sorted(
    (DATA / "openml").iterdir(),
    key=lambda p: int(p.name) if p.name.isdigit() else 0
)

for folder in folders:
    path = folder / "data.arff"
    metadata = folder / "metadata.json"

    if not path.exists():
        continue

    try:
        info = inspect_arff(path)

        meta = (
            json.loads(metadata.read_text())
            if metadata.exists()
            else {}
        )

        info.update({
            "data_id": folder.name,
            "name": meta.get("name", folder.name),
            "target": meta.get("target"),
            "task_ids": meta.get("task_ids", []),
            "path": str(path),
            "source": "openml"
        })

        report["datasets"].append(info)

        log(
            f"{folder.name:>6s} "
            f"{info['name']:32s} "
            f"N={info['rows']:>8d} "
            f"attributes={info['attributes']:>6d} "
            f"types={info['attribute_types']} "
            f"sparse={info['sparse_rows']} "
            f"missing_rows={info['rows_with_possible_missing']}"
        )

    except Exception as e:
        report["errors"].append({
            "path": str(path),
            "error": str(e)
        })

        log("ERROR:", path, e)

log("\n[COVERTYPE]")

try:
    path = DATA / "large/covertype/data.npz"

    with np.load(path, allow_pickle=False) as f:
        X = f["X"]
        y = f["y"]

        info = {
            "name": "covertype",
            "source": "large",
            "rows": int(X.shape[0]),
            "features": int(X.shape[1]),
            "dtype": str(X.dtype),
            "class_counts": {
                str(k): int(v)
                for k, v in zip(
                    *np.unique(y, return_counts=True)
                )
            },
            "finite": bool(np.isfinite(X).all()),
            "path": str(path)
        }

        report["datasets"].append(info)
        log(info)

except Exception as e:
    report["errors"].append({
        "name": "covertype",
        "error": str(e)
    })

log("\n[RCV1]")

try:
    folder = DATA / "large/rcv1"

    X = sparse.load_npz(folder / "X.npz").tocsr()
    y = sparse.load_npz(folder / "y.npz").tocsr()

    info = {
        "name": "rcv1",
        "source": "large",
        "rows": int(X.shape[0]),
        "features": int(X.shape[1]),
        "labels": int(y.shape[1]),
        "multilabel": True,
        "nnz": int(X.nnz),
        "density": float(
            X.nnz / (X.shape[0] * X.shape[1])
        ),
        "csr_bytes": int(
            X.data.nbytes +
            X.indices.nbytes +
            X.indptr.nbytes
        ),
        "dense_float32_gib": float(
            X.shape[0] * X.shape[1] * 4 / 1024**3
        ),
        "finite": bool(np.isfinite(X.data).all()),
        "path": str(folder)
    }

    report["datasets"].append(info)
    log(info)

    del X, y

except Exception as e:
    report["errors"].append({
        "name": "rcv1",
        "error": str(e)
    })

disk = shutil.disk_usage(ROOT)

report["disk"] = {
    "total_gib": disk.total / 1024**3,
    "free_gib": disk.free / 1024**3
}

try:
    import psutil

    mem = psutil.virtual_memory()

    report["ram"] = {
        "total_gib": mem.total / 1024**3,
        "available_gib": mem.available / 1024**3
    }
except ImportError:
    pass

REPORT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

log("\n" + "=" * 90)
log("AUDIT SUMMARY")
log("Datasets:", len(report["datasets"]))
log("Errors:", len(report["errors"]))
log("RAM:", report.get("ram"))
log("Disk:", report["disk"])
log("Report:", REPORT)

for error in report["errors"]:
    log("ERROR:", error)

