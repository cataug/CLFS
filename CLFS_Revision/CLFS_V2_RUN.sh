#!/usr/bin/env bash
set -euo pipefail
ROOT=${CLFS_ROOT:-/home/tahiti/CLFS_Revision}
PY=${CLFS_PYTHON:-/home/tahiti/Malashin_Projects/.venv_a100/bin/python}
export CLFS_ROOT="$ROOT" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd "$ROOT"
mkdir -p V2/logs
MODE=${1:-all}; WORKERS=${2:-8}; DEVICE=${3:-auto}
B="$ROOT/scripts/clfs_v2.py"
check_smoke() {
  "$PY" - "$ROOT" <<'PY'
import json,sqlite3,sys
from pathlib import Path
root=Path(sys.argv[1]); db=sqlite3.connect(root/'V2/queue.sqlite'); rows=db.execute("select stage,state,count(*) from jobs where json_extract(cfg,'$.profile')='smoke' group by stage,state").fetchall(); total=sum(x[2] for x in rows); done=sum(x[2] for x in rows if x[1]=='done'); print(f'V2 SMOKE: {done}/{total} done')
if not total or done!=total:
    for (cfg,state,error) in db.execute("select cfg,state,error from jobs where json_extract(cfg,'$.profile')='smoke' and state!='done'"):
        c=json.loads(cfg);print(c['stage'],c['dataset'],c['method'],state,error)
    raise SystemExit('Smoke gate failed. Full run was NOT started.')
PY
}
smoke() {
  "$PY" -u scripts/clfs_v2_selftest.py 2>&1 | tee V2/logs/selftest.log
  "$PY" -u "$B" init --profile smoke
  "$PY" -u "$B" run --profile smoke --workers 2 --device "$DEVICE" 2>&1 | tee -a V2/logs/smoke.log
  check_smoke
}
full() {
  "$PY" -u "$B" init --profile full
  "$PY" -u "$B" run --profile full --workers "$WORKERS" --device "$DEVICE" 2>&1 | tee -a V2/logs/full.log
  "$PY" -u "$B" report --profile full 2>&1 | tee -a V2/logs/report.log
}
case "$MODE" in
  all) smoke; full ;;
  smoke) smoke ;;
  plan) "$PY" -u "$B" init --profile full ;;
  resume|run) full ;;
  status) "$PY" -u "$B" status --profile full ;;
  retry) "$PY" -u "$B" retry --profile full; full ;;
  report) "$PY" -u "$B" report --profile full ;;
  stage) STAGE=${2:?E01..E12}; "$PY" -u "$B" init --profile full; "$PY" -u "$B" run --profile full --workers "${3:-8}" --device auto --stages "$STAGE" 2>&1 | tee -a "V2/logs/$STAGE.log" ;;
  *) echo "Usage: $0 all|smoke|plan|resume|status|retry|report [workers] [auto|cpu|cuda]"; exit 2 ;;
esac
