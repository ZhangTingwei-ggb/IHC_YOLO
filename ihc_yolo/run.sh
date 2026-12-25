#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
parent_dir="$(dirname "$project_dir")"
export PYTHONPATH="${parent_dir}:${project_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

# Prefer this copy's own environment, then the original project environment.
python_bin="${project_dir}/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  python_bin="$(cd "$parent_dir/.." && pwd)/IHC_Tumor_WSIPipeline/.venv/bin/python"
fi
if [[ ! -x "$python_bin" ]]; then
  python_bin="$(command -v python3)"
fi

case "${1:-}" in
  train|predict|calibrate|viewer|validate_slide|backfill_dab) module="ihc_yolo.$1" ;;
  *) echo '用法  bash ihc_yolo/run.sh {train|predict|calibrate|viewer|validate_slide|backfill_dab} [参数]（各命令支持 --help）'
     exit 2 ;;
esac
shift
exec "$python_bin" -m "${module}" "$@"
