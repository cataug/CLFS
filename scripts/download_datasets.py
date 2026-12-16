#!/usr/bin/env python3

import os
import json
import gzip
import time
import shutil
import hashlib
import traceback
import urllib.request
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from scipy import sparse
from sklearn.datasets import fetch_covtype, fetch_rcv1


ROOT = Path("/home/tahiti/CLFS_Revision")
DATA = ROOT / "datasets"
OPENML = DATA / "openml"
LARGE = DATA / "large"
META = DATA / "metadata"
CACHE = DATA / "cache"
REPORTS = ROOT / "reports"

WORKERS = 4
RETRIES = 4

for p in (OPENML, LARGE, META, CACHE, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

(META / "tasks").mkdir(exist_ok=True)


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    os.replace(tmp, path)


def request(url):
    return urllib.request.urlopen(
        urllib.request.Request(
            url,
            headers={
                "User-Agent": "CLFS-Revision-Research/1.0",
                "Accept-Encoding": "identity"
            }
        ),
        timeout=180
    )


def fetch_xml(endpoint, destination):
    destination = Path(destination)

    if destination.exists():
        try:
            root = ET.parse(destination).getroot()
            if root.tag.split("}")[-1] != "error":
                return root
        except Exception:
            pass

    last_error = None

    for attempt in range(RETRIES):
        for host in (
            "https://www.openml.org",
            "https://api.openml.org"
        ):
            url = f"{host}/api/v1/xml/{endpoint}"

            try:
                with request(url) as response:
                    content = response.read()

                root = ET.fromstring(content)

                if root.tag.split("}")[-1] == "error":
                    raise RuntimeError(content[:500])

                tmp = destination.with_suffix(".xml.tmp")
                tmp.write_bytes(content)
                os.replace(tmp, destination)

                return root

            except Exception as exc:
                last_error = exc

        time.sleep(2 ** attempt)

    raise RuntimeError(
        f"OpenML metadata failed: {endpoint}: {last_error}"
    )


def values(root, *names):
    result = []

    for element in root.iter():
        tag = element.tag.split("}")[-1]

        if tag in names and element.text:
            result.append(element.text.strip())

    return result


def value(root, *names, default=""):
    result = values(root, *names)
    return result[0] if result else default


def file_hash(path, algorithm="md5"):
    h = hashlib.new(algorithm)

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def valid_arff(path, checksum=""):
    if not path.is_file() or path.stat().st_size == 0:
        return False

    with open(path, "rb") as f:
        header = f.read(256 * 1024).lower()

    if b"@relation" not in header:
        return False

    if checksum and file_hash(path) != checksum.lower():
        return False

    return True


def download_arff(urls, destination, checksum=""):
    if valid_arff(destination, checksum):
        return "cached"

    temporary = destination.with_suffix(".arff.part")
    unpacked = destination.with_suffix(".arff.unpack")

    last_error = None

    for attempt in range(RETRIES):
        for url in dict.fromkeys(urls):
            if not url:
                continue

            url = url.replace("http://", "https://", 1)

            try:
                log(f"DOWNLOAD {url}")

                with request(url) as response:
                    with temporary.open("wb") as f:
                        shutil.copyfileobj(response, f, 1024 * 1024)

                with temporary.open("rb") as f:
                    compressed = f.read(2) == b"\x1f\x8b"

                candidate = temporary

                if compressed:
                    with gzip.open(temporary, "rb") as src:
                        with unpacked.open("wb") as dst:
                            shutil.copyfileobj(src, dst)

                    candidate = unpacked

                if not valid_arff(candidate, checksum):
                    raise RuntimeError(
                        "Invalid ARFF or checksum mismatch"
                    )

                os.replace(candidate, destination)

                temporary.unlink(missing_ok=True)
                unpacked.unlink(missing_ok=True)

                return "downloaded"

            except Exception as exc:
                last_error = exc

                temporary.unlink(missing_ok=True)
                unpacked.unlink(missing_ok=True)

                log(f"RETRY {destination.parent.name}: {exc}")

        time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Download failed: {destination}: {last_error}"
    )


def get_task(task_id):
    root = fetch_xml(
        f"task/{task_id}",
        META / "tasks" / f"{task_id}.xml"
    )

    did = value(root, "data_set_id", "dataset_id")

    if not did:
        raise RuntimeError(
            f"Cannot determine dataset ID for task {task_id}"
        )

    return {
        "task_id": int(task_id),
        "data_id": int(did),
        "target": value(root, "target_feature"),
    }


def download_openml(data_id, tasks):
    folder = OPENML / str(data_id)
    folder.mkdir(exist_ok=True)

    description = fetch_xml(
        f"data/{data_id}",
        folder / "dataset.xml"
    )

    name = value(description, "name", default=str(data_id))
    file_id = value(description, "file_id")
    url = value(description, "url")
    checksum = value(description, "md5_checksum")
    target = value(description, "default_target_attribute")

    urls = [url]

    if file_id:
        urls.extend([
            f"https://www.openml.org/data/v1/download/{file_id}",
            f"https://api.openml.org/data/v1/download/{file_id}"
        ])

    destination = folder / "data.arff"

    status = download_arff(urls, destination, checksum)

    qualities = {}

    try:
        quality_root = fetch_xml(
            f"data/qualities/{data_id}",
            folder / "qualities.xml"
        )

        for element in quality_root.iter():
            if element.tag.split("}")[-1] == "quality":
                key = value(element, "name")
                val = value(element, "value")

                if key:
                    qualities[key] = val

    except Exception as exc:
        log(f"WARN qualities unavailable for {data_id}: {exc}")

    result = {
        "source": "OpenML",
        "data_id": data_id,
        "name": name,
        "version": value(description, "version"),
        "target": target,
        "task_ids": [t["task_id"] for t in tasks],
        "task_targets": {
            str(t["task_id"]): t["target"]
            for t in tasks
        },
        "n_samples": qualities.get("NumberOfInstances"),
        "n_features_including_target": qualities.get(
            "NumberOfFeatures"
        ),
        "n_classes": qualities.get("NumberOfClasses"),
        "path": str(destination.relative_to(ROOT)),
        "url": url,
        "dataset_page": f"https://www.openml.org/d/{data_id}",
        "bytes": destination.stat().st_size,
        "md5": checksum or file_hash(destination),
        "sha256": file_hash(destination, "sha256"),
        "status": status
    }

    save_json(folder / "metadata.json", result)

    log(
        f"OK OpenML {data_id} | {name} | "
        f"N={result['n_samples']} | "
        f"size={result['bytes']/1024**2:.2f} MiB | {status}"
    )

    return result


def save_npz_atomic(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_sparse_atomic(path, matrix):
    tmp = path.with_name(path.stem + ".tmp.npz")
    sparse.save_npz(tmp, matrix.tocsr(), compressed=True)
    os.replace(tmp, path)


def download_covtype():
    name = "covertype"
    folder = LARGE / name
    folder.mkdir(exist_ok=True)

    destination = folder / "data.npz"
    metadata = folder / "metadata.json"

    if destination.exists() and metadata.exists():
        with np.load(destination, allow_pickle=False) as f:
            assert f["X"].shape[0] == f["y"].shape[0]

        result = json.loads(metadata.read_text())
        result["status"] = "cached"
        log("CACHED Covertype")
        return result

    log("START Covertype")

    dataset = fetch_covtype(
        data_home=str(CACHE / "sklearn"),
        shuffle=False,
        download_if_missing=True
    )

    X = np.asarray(dataset.data)
    y = np.asarray(dataset.target)

    save_npz_atomic(destination, X=X, y=y)

    result = {
        "source": "scikit-learn / UCI",
        "name": name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(np.unique(y).size),
        "path": str(destination.relative_to(ROOT)),
        "bytes": destination.stat().st_size,
        "sha256": file_hash(destination, "sha256"),
        "status": "downloaded"
    }

    save_json(metadata, result)
    log(f"OK Covertype: X={X.shape}, y={y.shape}")

    return result


def download_rcv1():
    name = "rcv1"
    folder = LARGE / name
    folder.mkdir(exist_ok=True)

    metadata = folder / "metadata.json"

    required = [
        folder / "X.npz",
        folder / "y.npz",
        folder / "sample_ids.npy",
        folder / "target_names.npy"
    ]

    if metadata.exists() and all(p.exists() for p in required):
        X = sparse.load_npz(required[0])
        y = sparse.load_npz(required[1])

        assert X.shape[0] == y.shape[0]

        result = json.loads(metadata.read_text())
        result["status"] = "cached"

        log(f"CACHED RCV1: X={X.shape}, y={y.shape}")
        return result

    log("START RCV1 — preserving sparse representation")

    dataset = fetch_rcv1(
        data_home=str(CACHE / "sklearn"),
        subset="all",
        shuffle=False,
        download_if_missing=True
    )

    X = dataset.data.tocsr()
    y = dataset.target.tocsr()

    save_sparse_atomic(folder / "X.npz", X)
    save_sparse_atomic(folder / "y.npz", y)

    np.save(
        folder / "sample_ids.npy",
        np.asarray(dataset.sample_id),
        allow_pickle=False
    )

    np.save(
        folder / "target_names.npy",
        np.asarray(dataset.target_names, dtype=str),
        allow_pickle=False
    )

    result = {
        "source": "scikit-learn / RCV1-v2",
        "name": name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_labels": int(y.shape[1]),
        "nnz_X": int(X.nnz),
        "nnz_y": int(y.nnz),
        "multilabel": True,
        "format": "CSR",
        "official_train_samples": 23149,
        "official_test_samples": int(X.shape[0] - 23149),
        "path": str(folder.relative_to(ROOT)),
        "files": [
            {
                "name": p.name,
                "bytes": p.stat().st_size,
                "sha256": file_hash(p, "sha256")
            }
            for p in required
        ],
        "status": "downloaded"
    }

    save_json(metadata, result)

    log(
        f"OK RCV1: X={X.shape}, y={y.shape}, "
        f"nnz={X.nnz:,}"
    )

    return result


def main():
    log("=" * 70)
    log("CLFS REVISION — DATASET ACQUISITION")
    log("=" * 70)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "suite": "OpenML-CC18",
        "tasks": [],
        "datasets": [],
        "failures": []
    }

    manifest_path = REPORTS / "dataset_manifest.json"

    log("Fetching official OpenML-CC18 suite")

    suite = fetch_xml(
        "study/OpenML-CC18",
        META / "openml_cc18.xml"
    )

    task_ids = sorted({
        int(x)
        for x in values(suite, "task_id")
        if x.isdigit()
    })

    if not task_ids:
        raise RuntimeError(
            "No task IDs found in official suite"
        )

    log(f"Official suite: {len(task_ids)} tasks")

    groups = {}

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(get_task, tid): tid
            for tid in task_ids
        }

        for future in as_completed(futures):
            tid = futures[future]

            try:
                task = future.result()
                manifest["tasks"].append(task)

                groups.setdefault(
                    task["data_id"], []
                ).append(task)

            except Exception as exc:
                manifest["failures"].append({
                    "task_id": tid,
                    "error": str(exc)
                })

                log(f"FAILED task {tid}: {exc}")

    official_dataset_ids = sorted(groups)

    manifest["official_task_ids"] = task_ids
    manifest["resolved_cc18_data_ids"] = official_dataset_ids

    # Include explicitly required large image datasets.
    for did in (554, 40996):
        groups.setdefault(did, [])

    log(f"Unique OpenML datasets to download: {len(groups)}")

    save_json(manifest_path, manifest)

    completed = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(download_openml, did, tasks): did
            for did, tasks in groups.items()
        }

        for future in as_completed(futures):
            did = futures[future]
            completed += 1

            try:
                result = future.result()
                manifest["datasets"].append(result)

            except Exception as exc:
                manifest["failures"].append({
                    "data_id": did,
                    "error": str(exc)
                })

                log(f"FAILED dataset {did}: {exc}")

            log(f"OpenML progress: {completed}/{len(groups)}")
            save_json(manifest_path, manifest)

    # Reuse the downloaded full datasets, without duplication.
    for name, did in (
        ("mnist", 554),
        ("fashion_mnist", 40996)
    ):
        source = OPENML / str(did)
        link = LARGE / name

        if (
            (source / "data.arff").exists()
            and not link.exists()
            and not link.is_symlink()
        ):
            link.symlink_to(
                Path("../openml") / str(did),
                target_is_directory=True
            )

            log(f"LINK {name} -> OpenML {did}")

    # Large data downloads, sequential to limit peak memory.
    for name, function in (
        ("covertype", download_covtype),
        ("rcv1", download_rcv1)
    ):
        try:
            result = function()
            manifest["datasets"].append(result)

        except Exception as exc:
            manifest["failures"].append({
                "name": name,
                "error": str(exc)
            })

            log(f"FAILED {name}: {exc}")
            traceback.print_exc()

        save_json(manifest_path, manifest)

    manifest["tasks"].sort(key=lambda x: x["task_id"])

    manifest["datasets"].sort(
        key=lambda x: (
            x["source"],
            x.get("data_id", 0),
            x["name"]
        )
    )

    save_json(manifest_path, manifest)

    log("=" * 70)
    log("FINAL DATASET SUMMARY")
    log("=" * 70)

    for row in manifest["datasets"]:
        log(
            f"{row['name']:32s} | "
            f"N={str(row.get('n_samples')):>9s} | "
            f"status={row['status']}"
        )

    log(f"Official CC18 tasks: {len(task_ids)}")
    log(f"Resolved CC18 tasks: {len(manifest['tasks'])}")
    log(f"Resolved CC18 datasets: {len(official_dataset_ids)}")
    log(f"Available datasets: {len(manifest['datasets'])}")
    log(f"Failures: {len(manifest['failures'])}")
    log(f"Manifest: {manifest_path}")

    if manifest["failures"]:
        log("FAILED ITEMS:")

        for failure in manifest["failures"]:
            log(json.dumps(failure, ensure_ascii=False))

        raise SystemExit(1)


if __name__ == "__main__":
    main()

