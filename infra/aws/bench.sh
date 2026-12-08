#!/bin/sh
# Official timing run on an x86 Linux instance (c7i.2xlarge, Sapphire Rapids), in two phases on one
# instance (plan v10 Sections 5.1 and 5.2, Dec 8 optimization plan):
#
#   sh infra/aws/bench.sh valid   validation days Aug 10-11 with the valid-stage models. Picks the
#                                 fast-tree group size, times every variant, runs the bit-exact tests
#                                 with GCC. Copy back, pick pairs and refreeze on the Mac, then:
#   sh infra/aws/bench.sh test    test days Aug 12-14 with the final models, repeats and a cold pass.
#
# Needs (copied privately, licensed data): data/mbo_bin/mbo/<days>.bin, data/models/valid/cpp and
# data/models/final/cpp. One pinned core with its hyperthread sibling taken offline (a runtime switch,
# no kernel changes), one warm-up run, jobs in a fixed shuffled order.
set -eu
PHASE=${1:?usage: sh infra/aws/bench.sh valid|test}
REPS=${REPS:-5}
CORE=${CORE:-2}
HORIZONS="100us 300us 1ms 3ms 10ms 50ms"
MODELS="wmid linear trees_small trees_small_ptr trees_small_fast trees_big trees_big_ptr trees_big_fast mlp mlp_f32 mlp_fast"
# repeat passes put each plain variant next to its fast one (A/B), and flip the order on even passes
AB="trees_big trees_big_fast trees_small trees_small_fast mlp_f32 mlp_fast wmid linear trees_big_ptr trees_small_ptr mlp"
BUILD=cpp/build-bench
RES=results/bench
mkdir -p "$RES"

# ---------------------------------------------------------------- pin one core, sibling offline
SIB=$(tr ',-' '\n\n' < "/sys/devices/system/cpu/cpu$CORE/topology/thread_siblings_list" | grep -vx "$CORE" | head -1 || true)
if [ -n "$SIB" ] && [ "$(cat "/sys/devices/system/cpu/cpu$SIB/online")" = 1 ]; then
  echo 0 | sudo tee "/sys/devices/system/cpu/cpu$SIB/online" > /dev/null
fi

{
  date -u; uname -a; lscpu; lscpu -e
  g++ --version | head -1; cmake --version | head -1
  echo "pinned core $CORE, sibling ${SIB:-none} offline"
  echo "THP enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
  echo "THP defrag:  $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
  echo "TSC flags:   $(grep -o -w -e constant_tsc -e nonstop_tsc /proc/cpuinfo | sort -u | tr '\n' ' ')"
} > "$RES/machine_$PHASE.txt"

# ---------------------------------------------------------------- build (vectorization report kept)
cmake -S cpp -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DHOTPATH_NATIVE=ON \
  -DCMAKE_CXX_FLAGS="-fopt-info-vec-optimized=$PWD/$RES/vec_report.txt" > /dev/null
cmake --build "$BUILD" --target hp_replay -j > /dev/null
EXE="$BUILD/app/hp_replay"

# run <day> <models dir> <model> <horizon> <out dir> [group] [--cold]
run() {
  day=$1; shift
  taskset -c "$CORE" "$EXE" "data/mbo_bin/mbo/xnas-itch-spy-mbo-$day.bin" "$@"
}
group_of() { case $1 in trees_big*) echo "$G_BIG" ;; *) echo "$G_SMALL" ;; esac; }
# timing-only runs keep just the .json (each replay writes ~145 MB of arrays)
prune() { find "$1" -type f ! -name '*.json' -delete; }
job_list() { for m in $MODELS; do for h in $HORIZONS; do echo "$m $h"; done; done | awk 'BEGIN{srand(4170)} {print rand() "\t" $0}' | sort -n | cut -f2; }

if [ "$PHASE" = valid ]; then
  DIR=data/models/valid/cpp
  DAYS="20260810 20260811"
  OUT=data/replay/aws_valid

  # bit-exact tests with GCC (the bridge tests skip without the CS3 files, the MBO ones read $DIR
  # through data/bridge/.., which has to exist)
  mkdir -p data/bridge
  cmake -S cpp -B cpp/build-test -DCMAKE_BUILD_TYPE=Release -DHOTPATH_NATIVE=ON > /dev/null
  cmake --build cpp/build-test --target unit_tests -j > /dev/null
  ./cpp/build-test/tests/unit_tests "[fast]" > "$RES/unit_tests_fast.txt" || { cat "$RES/unit_tests_fast.txt"; echo "bit-exact tests FAILED, stopping"; exit 1; }
  tail -3 "$RES/unit_tests_fast.txt"

  mkdir -p /tmp/warm
  run 20260810 "$DIR" linear 1ms /tmp/warm > /dev/null   # warm-up, discarded
  prune /tmp/warm

  # group size sweep for the fast trees, Aug 10 at 1 ms; keep the G with the lowest p50 + p99
  for g in 4 8 16 32; do
    mkdir -p "data/replay/aws_gsweep/g$g"
    for m in trees_small_fast trees_big_fast; do run 20260810 "$DIR" "$m" 1ms "data/replay/aws_gsweep/g$g" "$g"; done
    prune "data/replay/aws_gsweep/g$g"
  done
  best() {
    python3 -c "import json,sys; r={g: json.load(open(f'data/replay/aws_gsweep/g{g}/$1_1ms.json'))['p_ns'] for g in (4,8,16,32)}; print(min(r, key=lambda g: r[g]['p50'] + r[g]['p99']))"
  }
  G_BIG=$(best trees_big_fast)
  G_SMALL=$(best trees_small_fast)
  printf 'G_BIG=%s\nG_SMALL=%s\n' "$G_BIG" "$G_SMALL" > "$RES/group.env"
  echo "group size: big $G_BIG, small $G_SMALL"

  # hugepages actually used by the fast trees
  mkdir -p /tmp/thp
  taskset -c "$CORE" "$EXE" data/mbo_bin/mbo/xnas-itch-spy-mbo-20260810.bin "$DIR" trees_big_fast 1ms /tmp/thp "$G_BIG" > /dev/null &
  PID=$!   # taskset execs the replay, so this is its pid
  sleep 8
  echo "trees_big_fast $(grep AnonHugePages "/proc/$PID/smaps_rollup")" >> "$RES/machine_$PHASE.txt"
  wait "$PID"
  prune /tmp/thp
else
  DIR=data/models/final/cpp
  DAYS="20260812 20260813 20260814"
  OUT=data/replay/final
  . "$RES/group.env"   # from the valid phase
  mkdir -p /tmp/warm
  run 20260812 "$DIR" linear 1ms /tmp/warm > /dev/null   # warm-up, discarded
  prune /tmp/warm
fi

# ---------------------------------------------------------------- every model and horizon (scored)
for day in $DAYS; do
  mkdir -p "$OUT/$day"
  job_list | while read -r m h; do run "$day" "$DIR" "$m" "$h" "$OUT/$day" "$(group_of "$m")"; done
done

# ---------------------------------------------------------------- repeats at 1 ms, first day, A/B order
first=${DAYS%% *}
rep=1
while [ "$rep" -le "$REPS" ]; do
  dir="${OUT}_reps/rep$rep"
  mkdir -p "$dir"
  order=$AB
  if [ $((rep % 2)) -eq 0 ]; then order=$(echo "$AB" | tr ' ' '\n' | awk '{a[NR]=$0} END{for(i=NR;i>0;i--) print a[i]}'); fi
  for m in $order; do run "$first" "$DIR" "$m" 1ms "$dir" "$(group_of "$m")"; prune "$dir"; done
  rep=$((rep + 1))
done

# ---------------------------------------------------------------- cold cache (worst case, not scored)
if [ "$PHASE" = test ]; then
  mkdir -p data/replay/cold
  for m in $MODELS; do run "$first" "$DIR" "$m" 1ms data/replay/cold "$(group_of "$m")" --cold; done
fi

df -h . | tail -1
echo "done ($PHASE). Copy back data/replay and results/bench."
