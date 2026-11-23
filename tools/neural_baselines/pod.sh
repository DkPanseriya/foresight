#!/usr/bin/env bash
# Neural baselines on one rented GPU (plan and rule: docs/BASELINES_NEURAL.md, committed before any score).
#
#   bash tools/neural_baselines/pod.sh setup              # packages, pinned clones, patches, import checks
#   bash tools/neural_baselines/pod.sh smoke              # unit tests, data checks, timings on training scenes only
#   bash tools/neural_baselines/pod.sh run <budget-min>   # planned arms in the fixed priority order, resumable
#   bash tools/neural_baselines/pod.sh pack               # results tarball to download
#   bash tools/neural_baselines/pod.sh upload             # LOCAL, before the pod: ../foresight_pod.tgz to upload
#
# Run from the repo root (the unpacked upload). Every step appends wall minutes to results/neural_baselines/minutes.csv.
# Resumable: every arm skips work whose output file already exists, so `run` can be restarted after a disconnect.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
TP="${THIRD_PARTY:-$ROOT/../third_party}"
export TRAJECTRON_DIR="$TP/Trajectron-plus-plus" EQMOTION_DIR="$TP/EqMotion"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# about eleven processes share the pod's CPUs (5 Trajectron++ folds with 2 loaders each, lane 2): 2 threads each
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
TRAJ_REPO=https://github.com/StanfordASL/Trajectron-plus-plus.git
TRAJ_COMMIT=1031c7bd1a444273af378c1ec1dcca907ba59830     # master, 11 Mar 2023 (MIT)
EQ_REPO=https://github.com/MediaBrain-SJTU/EqMotion.git
EQ_COMMIT=5aec2e0b61c511fa93a24138dd90da59a089084b       # main, 21 Jun 2023 (MIT)
OUT="$ROOT/results/neural_baselines"
mkdir -p "$OUT"
PY="${PY:-python}"

stamp() {   # stamp <arm> <command...>: run, append "arm,start,end,minutes,status" to minutes.csv
  local arm="$1"; shift
  local t0; t0=$(date +%s)
  local st=ok
  "$@" || st="failed:$?"
  local t1; t1=$(date +%s)
  echo "$arm,$(date -d @"$t0" +%H:%M:%S),$(date -d @"$t1" +%H:%M:%S),$(awk "BEGIN{printf \"%.1f\", ($t1-$t0)/60}"),$st" >> "$OUT/minutes.csv"
  echo "== $arm: $st after $(( (t1 - t0) / 60 )) min"
  [ "$st" = ok ]
}

clone() {   # clone <url> <dir> <commit> <patch>
  if [ ! -d "$2/.git" ]; then git clone -q "$1" "$2"; fi
  git -C "$2" checkout -q "$3"
  test "$(git -C "$2" rev-parse HEAD)" = "$3"
  if ! git -C "$2" apply --check -R "$4" 2>/dev/null; then git -C "$2" apply "$4"; fi
  echo "  $2 at $3, patch $(basename "$4") applied"
}

setup_traj() {
  clone "$TRAJ_REPO" "$TRAJECTRON_DIR" "$TRAJ_COMMIT" "$ROOT/tools/neural_baselines/patches/trajectron.patch"
  (cd "$TRAJECTRON_DIR/trajectron" && $PY -c "import environment, model.trajectron, model.model_registrar; print('  Trajectron++ imports ok')")
}

setup_eq() {
  clone "$EQ_REPO" "$EQMOTION_DIR" "$EQ_COMMIT" "$ROOT/tools/neural_baselines/patches/eqmotion.patch"
  (cd "$EQMOTION_DIR" && EQMOTION_HEADS=1 $PY -c "from eth_ucy.model_t import EqMotion; print('  EqMotion imports ok')")
}

case "${1:-}" in
setup)
  [ -f "$OUT/minutes.csv" ] || echo "arm,start,end,minutes,status" > "$OUT/minutes.csv"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$OUT/gpu.txt"
  $PY -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())" | tee -a "$OUT/gpu.txt"
  nproc | sed 's/^/vCPU /' | tee -a "$OUT/gpu.txt"
  stamp setup_pip $PY -m pip install -q -r tools/neural_baselines/requirements-pod.txt
  mkdir -p "$TP"
  export -f clone setup_traj setup_eq
  export TRAJ_REPO TRAJ_COMMIT EQ_REPO EQ_COMMIT ROOT PY
  # a third-party model that does not install within 10 minutes is skipped and recorded, never fixed on the clock
  stamp setup_trajectron timeout 600 bash -c setup_traj     || echo "trajectron: SKIPPED (setup failed or over 10 min)" | tee -a "$OUT/skipped.txt"
  stamp setup_eqmotion timeout 600 bash -c setup_eq     || echo "eqmotion: SKIPPED (setup failed or over 10 min)" | tee -a "$OUT/skipped.txt"
  ;;
smoke)
  stamp smoke_tests $PY -m pytest -q tools/neural_baselines/test_neural.py
  stamp smoke_checks $PY -m tools.neural_baselines.common
  stamp smoke_lstm $PY -m tools.neural_baselines.lstm --smoke
  grep -q '^trajectron' "$OUT/skipped.txt" 2>/dev/null || stamp smoke_trajectron $PY -m tools.neural_baselines.trajectron_arm smoke
  grep -q '^eqmotion' "$OUT/skipped.txt" 2>/dev/null || stamp smoke_eqmotion $PY -m tools.neural_baselines.eqmotion_arm smoke
  stamp smoke_timing $PY -m tools.neural_baselines.budget time
  ;;
run)
  B="${2:?usage: pod.sh run <budget-minutes>}"
  eval "$($PY -m tools.neural_baselines.budget plan "$B")"
  echo "plan for $B min: Trajectron++ $TRAJ_EPOCHS epochs, EqMotion $EQ_EPOCHS epochs, LSTM ~$LSTM_MIN min (0 = skipped)"
  T_END=$(( $(date +%s) + (B - 10) * 60 ))            # nothing new is started after this; 10 min kept for score + pack
  left() { [ "$(date +%s)" -lt "$T_END" ]; }
  skipped() { grep -q "^$1" "$OUT/skipped.txt" 2>/dev/null; }

  traj_fold() {   # traj_fold <fold> <epochs> [same-seed] [hist]: export, train, predict for one fold
    local f="$1" e="$2" s="${3:-}" h="${4:-5}" extra=""
    [ -n "$s" ] && extra="--same $s"
    $PY -m tools.neural_baselines.trajectron_arm export --fold "$f" --hist "$h" $extra \
    && $PY -m tools.neural_baselines.trajectron_arm train --fold "$f" --epochs "$e" --hist "$h" --workers 2 $extra \
    && $PY -m tools.neural_baselines.trajectron_arm predict --fold "$f" --epochs "$e" --hist "$h" $extra
  }
  eq_arm() {      # eq_arm <all|same> <epochs>: pair models in 5 parallel shards, then the 5 folds in parallel
    local st k pids ok=0
    for st in pairs folds; do
      pids=()
      for k in 0 1 2 3 4; do
        $PY -m tools.neural_baselines.eqmotion_arm run --arm "$1" --epochs "$2" --stage $st --shard $k --nshards 5           > "$OUT/lane_eqmotion_$1_${st}_$k.log" 2>&1 & pids+=($!)
      done
      for p in "${pids[@]}"; do wait "$p" || ok=1; done
    done
    return $ok
  }
  remaining() { echo $(( (T_END - $(date +%s)) / 60 + 1 ))m; }   # an arm still running at T_END is stopped (incomplete)
  traj_arm() {    # traj_arm <name> <epochs> [same-seed] [hist]: five folds in parallel
    local pids=() f
    for f in eth hotel zara1 zara2 univ; do
      ( traj_fold "$f" "$2" "${3:-}" "${4:-5}" > "$OUT/lane_$1_$f.log" 2>&1 ) & pids+=($!)
    done
    local ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done
    return $ok
  }

  export -f traj_fold traj_arm eq_arm stamp
  export OUT PY

  # ---- priority 1 to 3, two lanes side by side (lane 1: Trajectron++ all; lane 2: LSTM all, then EqMotion+CP all)
  (
    if ! skipped trajectron && [ "$TRAJ_EPOCHS" -gt 0 ]; then stamp p2_trajectron_all timeout "$(remaining)" bash -c "traj_arm trajectron_all $TRAJ_EPOCHS" || true
    else echo "trajectron_all: SKIPPED (setup or budget)" >> "$OUT/skipped.txt"; fi
  ) &
  LANE1=$!
  (
    stamp p1_lstm_all timeout "$(remaining)" $PY -m tools.neural_baselines.lstm --arm all || true
    if ! skipped eqmotion && [ "$EQ_EPOCHS" -gt 0 ] && left; then
      stamp p3_eqmotion_all timeout "$(remaining)" bash -c "eq_arm all $EQ_EPOCHS" || true
    else echo "eqmotion_all: SKIPPED (setup or budget)" >> "$OUT/skipped.txt"; fi
  ) &
  LANE2=$!
  wait $LANE2 || true
  # ---- priority 4 and 6 on lane 2 while lane 1 finishes; priority 5 and 7 after lane 1
  left && stamp p4_lstm_same timeout "$(remaining)" $PY -m tools.neural_baselines.lstm --arm same || true
  if left && ! skipped eqmotion && [ "$EQ_EPOCHS" -gt 0 ]; then
    stamp p6_eqmotion_same timeout "$(remaining)" bash -c "eq_arm same $EQ_EPOCHS" || true
  fi
  wait $LANE1 || true
  if left && ! skipped trajectron && [ "$TRAJ_EPOCHS" -gt 0 ]; then
    for s in 0 1 2; do left && stamp "p5_trajectron_same_s$s" timeout "$(remaining)" bash -c "traj_arm trajectron_same_s$s $TRAJ_EPOCHS $s" || true; done
  fi
  if left && ! skipped trajectron && [ "$TRAJ_EPOCHS" -gt 0 ]; then
    stamp p7_trajectron_all_h7 timeout "$(remaining)" bash -c "traj_arm trajectron_all_h7 $TRAJ_EPOCHS '' 7" || true
  fi
  stamp score $PY -m tools.neural_baselines.score | tee "$OUT/score.log" || true
  ;;
upload)
  # committed code (git archive of HEAD, so the pod runs exactly the committed plan) + the gitignored inputs:
  # five scenes' tracks, meta, Kalman settings and f4 row caches, and the stored reference rows
  STAGE="$(mktemp -d)"
  git archive HEAD foresight tools/__init__.py tools/loso5.py tools/neural_baselines run_offline.py | tar x -C "$STAGE"
  for s in eth hotel zara1 zara2 univ; do
    mkdir -p "$STAGE/data/$s"
    cp data/$s/tracks.csv data/$s/meta.json data/$s/kalman.json data/$s/obstacles.csv        data/$s/rows_f4_noise0.0_h1.2_2_4.8_kq0.1_kr0.1.parquet "$STAGE/data/$s/"
  done
  mkdir -p "$STAGE/results"; cp results/loso5_rows.csv results/baselines_tuned_rows.csv "$STAGE/results/"
  git rev-parse HEAD > "$STAGE/COMMIT"
  tar czf "$ROOT/../foresight_pod.tgz" -C "$STAGE" .
  rm -rf "$STAGE"; ls -la "$ROOT/../foresight_pod.tgz"
  ;;
pack)
  tar czf "$ROOT/../neural_results.tgz" -C "$ROOT" \
    --exclude='results/neural_baselines/trajectron_data' --exclude='*.pt' \
    results/neural_baselines
  ls -la "$ROOT/../neural_results.tgz"
  ;;
*)
  sed -n '2,11p' "$0"; exit 1
  ;;
esac
