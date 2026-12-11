# Forecast accuracy versus compute speed for a SPY market maker

STAT 4170 final project. Ethan Zhang.

A market maker sets its quotes from a forecast of the next price move. A better forecast takes longer to
compute, and the price keeps moving while it runs. I time five forecasting models in C++ on real Nasdaq
order data for SPY and give each one credit only for what it predicts before it happens. The question
is which model wins at each horizon from **100 µs** to **50 ms**.

The report is `report.pdf`, submitted with this repo. The notebook `report/report.ipynb` rebuilds every
number, table and figure in it from small summary files in `report/summary/` (timings, per-minute score
totals and counts, no market data). It runs in a few seconds and needs no licensed data. This README is how
to check and reproduce everything else.

## What's in the repo

| Path | What it holds |
|---|---|
| `cpp/` | The hot path: order book builder, features, models, the replay that times them, and unit tests |
| `python/mbo/` | Data conversion, training, model export, scoring, the fast-vs-smart test, queue race, placebo |
| `python/download_data.py` | Downloads the Databento files (needs a Databento account, see below) |
| `requirements.txt` | Every Python package, pinned |
| `report/` | The notebook that rebuilds the report's numbers, its summary files and figures |
| `frozen/` | The choices locked before the test days were scored: `freeze.json` and `pairs_validation.json` |
| `infra/docker/` | The Linux environment used below |
| `infra/aws/` | The timing run on the AWS server (`bench.sh`) |

The pipeline: C++ reads the orders and computes the features. Python trains the models on those
features. C++ loads the trained models, makes every forecast and times it. Python scores the forecasts.

The link to CS3: the forecast replaces the mid in CS3's Avellaneda-Stoikov reservation price, and the
first 18 features are CS3's, ported line by line to C++ (`cpp/include/hp/features.hpp`).

## The data

The order data is licensed from Databento (XNAS.ITCH, SPY, Jul 27 to Aug 14 2026), so it is not in this
repo. I share it privately as one zip, `EthanZhangStat4170FinalProjectData.zip` (3.5 GB), sent with the
submission.

1. Download the zip from the private link.
2. Move it into the root of this repo (the folder with this README).
3. Unzip it there:

   ```
   unzip EthanZhangStat4170FinalProjectData.zip
   ```

4. Check that these two folders now exist:

   ```
   data/databento/   the raw order files, one per trading day (3.8 GB)
   data/models/      my trained models (116 MB), used by the Level 1 tests
   ```

You can delete the zip afterwards. `data/` is in `.gitignore`, so none of it gets committed.

With your own Databento account you can download the same files instead with
`python python/download_data.py --all` (it shows the cost before spending anything, about $13).

Checking the report's numbers (`report/report.ipynb`) needs none of this data.

## Setup: Docker

Everything runs in one Linux container. I used Docker Desktop on a Mac. It works the same on Linux and
Windows.

1. Install Docker Desktop and start it.
2. In Docker Desktop, open Settings, then Resources. Give it at least **16 GB** of memory and **150 GB**
   of disk if you plan to do the full reproduce. The checks need much less.
3. From the repo root, build the image and open a shell in it:

```
docker build -t stat4170-final -f infra/docker/Dockerfile .
docker run --rm -it -v "$PWD:/work" stat4170-final bash
```

Every command below runs inside that shell, from `/work`. Inside the container, `python` is Python 3.13
with every package from `requirements.txt`.

## Level 1: check the code (about 15 minutes)

```
sh cpp/test.sh                     # build the C++ and run the unit tests
python python/mbo/test_score.py    # hand-made checks of the timed scoring rule
```

Expected: every C++ test passes. With `data/models/` in place, the fast-variant tests also run and check
that the fast big trees and fast neural net give byte-identical predictions to the plain ones. Without it
they are skipped.

## Level 2: reproduce the full experiment (about a day)

This redoes everything from the raw orders: book, features, training, replay, scoring. Run the steps in
order. Each one writes to `data/`.

```
# 1. Data: convert the Databento files, then check my book against Databento's own (Aug 12)
python python/mbo/convert.py
cpp/build/Linux-$(uname -m)/app/hp_book_check \
  data/mbo_bin/mbo/xnas-itch-spy-mbo-20260812.bin data/mbo_bin/mbp10/xnas-itch-spy-mbp10-20260812.bin

# 2. Features for all 15 days (C++)
python python/mbo/export.py

# 3. Train on the training days, tune on the validation days, export for C++
python python/mbo/train.py valid
python python/mbo/train_mlp.py valid
python python/mbo/export_models.py valid

# 4. Replay and time every model on the validation days, then pick the smart and fast model per horizon
python python/mbo/replay_all.py valid data/replay/valid 20260810 20260811
python python/mbo/check_parity.py 20260810 valid data/replay/valid/20260810
python python/mbo/evaluate.py data/replay/valid data/replay/valid.npz
python python/mbo/analysis.py pick data/replay/valid.npz data/replay/valid

# 5. Refit on training + validation days, then replay and score the test days
python python/mbo/train.py final
python python/mbo/train_mlp.py final
python python/mbo/export_models.py final
python python/mbo/replay_all.py final data/replay/final 20260812 20260813 20260814
python python/mbo/evaluate.py data/replay/final data/replay/final.npz
python python/mbo/analysis.py judge data/replay/final.npz data/replay/final

# 6. Queue race and placebo on each test day
for d in 20260812 20260813 20260814; do
  python python/mbo/queue_race.py data/replay/final/$d $d 1ms data/replay/final/$d/queue_race_1ms.json
  python python/mbo/placebo.py data/replay/final/$d $d
done

# 7. Write the small result files the report reads, then rerun the notebook
python python/mbo/report_summary.py
jupyter nbconvert --to notebook --execute --inplace report/report.ipynb
```

What should match and what won't:

- **Book check, parity, and instant skill** should match my report. These don't depend on the
  machine. The neural net may differ in the last bit between compilers and operating systems, which is
  far below anything the report rounds to.
- **Timings and timed skill will differ.** Your machine is not my AWS server, and Docker on a Mac runs
  inside a virtual machine. The speed order of the models stays the same, but the gaps between them
  change. So the timed skill moves a little, and the verdicts near the break-even horizon can change.
- **The pick.** `analysis.py pick` writes `data/models/valid/pairs.json` from your own timings. To judge
  the test days with exactly the pairs I froze, copy `frozen/pairs_validation.json` over it before step 5.
- **The neural net trains on the CPU in Docker.** I trained it on my Mac's GPU. On a CPU it is slower,
  and it needs about 8 GB of memory for its inputs. Training is seeded, but the CPU and the GPU round
  differently, so the weights can differ slightly from mine.

## Level 3: the official timing run (optional)

My timings come from one dedicated core of an AWS `c7i.2xlarge` (Intel Xeon Platinum 8488C, Ubuntu
24.04, GCC 13.3). `infra/aws/bench.sh` does the whole run: it pins one core, takes its sibling thread
offline, builds with `-march=native`, and times every model in a fixed shuffled order with repeats and a
cold-cache pass. The core is pinned but not isolated from the operating system (`isolcpus`). Report Section
9.4 covers the effect. It needs a real Linux machine with `sudo`, not Docker. The header of `bench.sh` lists
what to copy over first.

```
sh infra/aws/bench.sh valid    # validation days, then pick and freeze
sh infra/aws/bench.sh test     # test days
```

## Rules I fixed in advance

The test days (Aug 12 to 14) were scored once, after the choices in `frozen/` were committed. The commit
history shows the order: `Refreeze pairs on AWS validation timings` comes before any test result. The
file hashes in `frozen/freeze.json` describe the code at that commit (986d64a). Later commits only
removed unused code and comments. Checked on the Aug 12 data, they give byte-identical features and forecasts
for every model.

## Credits

Code and libraries this project uses:

- **Catch2** v3.8.1 (https://github.com/catchorg/Catch2, BSL-1.0): the C++ unit tests, downloaded at build time.
- **CLI11** v2.4.2 (https://github.com/CLIUtils/CLI11, BSD-3-Clause) and **nlohmann/json** v3.11.3
  (https://github.com/nlohmann/json, MIT): command-line options and JSON manifest files in the C++
  programs. Both are copied unchanged into `cpp/third_party/` with their licenses. `cpp/third_party/README.md`
  lists their sources and checksums.
- **LightGBM** (https://github.com/microsoft/LightGBM): trains the small and big trees.
- **PyTorch** (https://github.com/pytorch/pytorch): trains the MLP.
- **Databento Python client** (https://github.com/databento/databento-python): downloads the market data.

Papers: Avellaneda and Stoikov (2008), *High-frequency trading in a limit order book*, for the
reservation-price quote. Cont, Kukanov and Stoikov (2014), *The price impact of order book events*, for
the order flow imbalance feature.
