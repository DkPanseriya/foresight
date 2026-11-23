#!/usr/bin/env bash
# Planner v2, Amendment 2 (docs/PLANNER_V2.md): the TabPFN arms on a rented GPU pod (RunPod PyTorch template, Linux).
#
#   bash tools/pod_planner_tabpfn.sh setup              # venv on the template's CUDA torch + pinned packages (once)
#   bash tools/pod_planner_tabpfn.sh smoke [N]           # one episode per arm: seconds per episode, ms per plan
#   bash tools/pod_planner_tabpfn.sh run [N] [BUDGET]    # parity check, then the priority list; N workers (default 6)
#                                                        # share the GPU; no new chunk after BUDGET minutes (default 40)
#   bash tools/pod_planner_tabpfn.sh list                # print the priority list
#
# Expects (from the repo root): data/crowd_cross_t2_h123/{rows_f4_noise0.1_h1_2_3_kq0.01_kr0.05.parquet,meta.json,kalman.json},
# results/closed/*pv2c-t5-risk-l0.5-a.csv (stored laptop control rows, committed), and the TabPFN-3.5-Fast weights
# tabpfn-v3.5-fast-20260909.safetensors in $TABPFN_MODEL_CACHE_DIR (default /workspace/tabpfn-weights; copied from
# the laptop, no download). Resumable: rerun the same command after an interruption.
# Writes results/closed/*-pv2c-{t5,g2}-gpu-*.csv, results/planner_v2/pod_blocks.csv, pod_parity.txt, pod_logs/.
set -euo pipefail
MODE=${1:-run}; N=${2:-6}; BUDGET=${3:-40}
cd "$(dirname "$0")/.."
export TABPFN_MODEL_CACHE_DIR=${TABPFN_MODEL_CACHE_DIR:-/workspace/tabpfn-weights}
export TABPFN_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 POLARS_SKIP_CPU_CHECK=1 PYTHONIOENCODING=utf-8
unset TABPFN_TOKEN TABPF_TOKEN 2>/dev/null || true          # local weights only; never the hosted API

if [ "$MODE" = setup ]; then
  [ -d /workspace/venv ] || python -m venv --system-site-packages /workspace/venv
  # shellcheck disable=SC1091
  source /workspace/venv/bin/activate
  pip install -q "tabpfn==10.2.0" "pandas==2.3.3" "pyarrow==25.0.1" "scikit-learn==1.9.0" "lightgbm==4.7.0" "scipy==1.18.1"
  python -c "import torch; assert torch.cuda.is_available(), 'torch lost CUDA after pip install'"
  { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    python -c "import torch,numpy,pandas,tabpfn,importlib.metadata as m; print('torch',torch.__version__,'cuda',torch.version.cuda,'numpy',numpy.__version__,'pandas',pandas.__version__,'tabpfn',m.version('tabpfn'))"
    nproc; } | tee results/planner_v2/pod_env.txt
  exit 0
fi
[ -f /workspace/venv/bin/activate ] && source /workspace/venv/bin/activate
test -f "$TABPFN_MODEL_CACHE_DIR/tabpfn-v3.5-fast-20260909.safetensors" || { echo "missing TabPFN-3.5-Fast weights in $TABPFN_MODEL_CACHE_DIR"; exit 1; }
test -f data/crowd_cross_t2_h123/rows_f4_noise0.1_h1_2_3_kq0.01_kr0.05.parquet || { echo "missing bank data/crowd_cross_t2_h123"; exit 1; }
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('GPU', torch.cuda.get_device_name(0))"
python tools/planner_v2_pod.py --mode "$MODE" --workers "$N" --budget-min "$BUDGET"
