#!/bin/sh
# Official timing run on an x86 Linux instance (plan v10, Sections 5.1 and 5.2).
# Run from the Stat4170-FinalProject folder on the instance, after copying (privately, licensed data):
#   data/mbo_bin/mbo/xnas-itch-spy-mbo-<test days>.bin   and   data/models/final/cpp/
#
#   sh infra/aws/bench.sh
#
# Pass 1 replays every test day through every model and horizon (used for the test scores).
# Passes 2 to REPS replay Aug 12 at the 1 ms horizon only, for timing intervals across repetitions.
# One pinned core (taskset), one warm-up run, models in a fixed shuffled order. No kernel changes.
set -eu
DAYS="20260812 20260813 20260814"
MODELS="wmid linear trees_small trees_small_ptr trees_big trees_big_ptr mlp mlp_f32"
HORIZONS="100us 300us 1ms 3ms 10ms 50ms"
REPS=${REPS:-10}
CORE=${CORE:-2}
OUT=data/replay/final
BUILD=cpp/build-bench

mkdir -p "$OUT" results/bench
{ date -u; uname -a; lscpu; g++ --version | head -1; cmake --version | head -1; } > results/bench/machine.txt

cmake -S cpp -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DHOTPATH_NATIVE=ON > /dev/null
cmake --build "$BUILD" --target hp_replay -j > /dev/null
EXE="$BUILD/app/hp_replay"

# a fixed shuffle of (model, horizon) jobs, the same on every run
JOBS=$(for m in $MODELS; do for h in $HORIZONS; do echo "$m $h"; done; done | awk 'BEGIN{srand(4170)} {print rand() "\t" $0}' | sort -n | cut -f2)

# warm-up (discarded)
taskset -c "$CORE" "$EXE" data/mbo_bin/mbo/xnas-itch-spy-mbo-20260812.bin data/models/final/cpp linear 1ms /tmp > /dev/null

for day in $DAYS; do
  mkdir -p "$OUT/$day"
  echo "$JOBS" | while read -r m h; do
    taskset -c "$CORE" "$EXE" "data/mbo_bin/mbo/xnas-itch-spy-mbo-$day.bin" data/models/final/cpp "$m" "$h" "$OUT/$day"
  done
done

rep=2
while [ "$rep" -le "$REPS" ]; do
  dir="data/replay/reps/rep$rep"
  mkdir -p "$dir"
  for m in $MODELS; do
    taskset -c "$CORE" "$EXE" data/mbo_bin/mbo/xnas-itch-spy-mbo-20260812.bin data/models/final/cpp "$m" 1ms "$dir"
  done
  rep=$((rep + 1))
done
echo "done. Copy back data/replay/final, data/replay/reps and results/bench."
