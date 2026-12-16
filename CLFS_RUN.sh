#!/usr/bin/env bash

set -euo pipefail

ROOT=/home/tahiti/CLFS_Revision
PY=/home/tahiti/Malashin_Projects/.venv_a100/bin/python

cd "$ROOT"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

mkdir -p logs

MODE="${1:-status}"

case "$MODE" in

    smoke)
        "$PY" -u scripts/clfs_benchmark.py \
            init --profile smoke

        "$PY" -u scripts/clfs_benchmark.py \
            run --workers 2 --device cpu \
            2>&1 | tee logs/smoke.log
        ;;

    plan)
        "$PY" -u scripts/clfs_benchmark.py \
            init --profile full

        "$PY" -u scripts/clfs_benchmark.py \
            reproducibility
        ;;

    run)
        WORKERS="${2:-8}"

        "$PY" -u scripts/clfs_benchmark.py \
            run --workers "$WORKERS" --device cpu \
            2>&1 | tee -a logs/full_run.log
        ;;

    gpu)
        "$PY" -u scripts/clfs_benchmark.py \
            run --workers 1 --device cuda \
            --stages E04 E06 E07 \
            2>&1 | tee -a logs/gpu_run.log
        ;;

    stage)
        STAGE="${2:?Specify stage}"
        WORKERS="${3:-8}"

        "$PY" -u scripts/clfs_benchmark.py \
            run --workers "$WORKERS" \
            --stages "$STAGE" \
            2>&1 | tee -a "logs/${STAGE}.log"
        ;;

    status)
        "$PY" -u scripts/clfs_benchmark.py status
        ;;

    retry)
        "$PY" -u scripts/clfs_benchmark.py retry
        ;;

    stats)
        "$PY" -u scripts/clfs_benchmark.py stats
        ;;

    figures)
        "$PY" -u scripts/clfs_benchmark.py figures
        ;;

    report)
        "$PY" -u scripts/clfs_benchmark.py stats
        "$PY" -u scripts/clfs_benchmark.py figures
        "$PY" -u scripts/clfs_benchmark.py reproducibility
        ;;

    *)
        echo "Usage:"
        echo "  bash CLFS_RUN.sh smoke"
        echo "  bash CLFS_RUN.sh plan"
        echo "  bash CLFS_RUN.sh run 8"
        echo "  bash CLFS_RUN.sh gpu"
        echo "  bash CLFS_RUN.sh stage E01 8"
        echo "  bash CLFS_RUN.sh status"
        echo "  bash CLFS_RUN.sh retry"
        echo "  bash CLFS_RUN.sh report"
        exit 1
        ;;

esac
