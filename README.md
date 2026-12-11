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
| `infra/aws/` | The official timing run on AWS (`bench.sh`), see Level 3 |

The pipeline: C++ reads the orders and computes the features. Python trains the models on those
features. C++ loads the trained models, makes every forecast and times it. Python scores the forecasts.

The link to CS3: the forecast replaces the mid in CS3's Avellaneda-Stoikov reservation price, and the
first 18 features are CS3's, ported line by line to C++ (`cpp/include/hp/features.hpp`).

## The data

The order data is licensed from Databento (XNAS.ITCH, SPY, Jul 27 to Aug 14 2026), so it is not in this
repo. I share it privately as one zip, `EthanZhangStat4170FinalProjectData.zip` (3.5 GB), sent with the
submission. Levels 1 to 3 below need it. Level 0 does not.

1. Download the zip from the private link.
2. Put it in the root of this repo (the folder with this README):
   - On a Mac: move it there in Finder.
   - On Windows, from the Ubuntu (WSL) terminal described in Setup:
     `cp /mnt/c/Users/<your Windows user name>/Downloads/EthanZhangStat4170FinalProjectData.zip .`
   - On AWS, from your own computer (Mac Terminal or Windows PowerShell):
     `scp -i <key>.pem EthanZhangStat4170FinalProjectData.zip ubuntu@<server ip>:~/Stat4170-FinalProject-EthanZhang/`
3. Unzip it there:

   ```
   python3 -m zipfile -e EthanZhangStat4170FinalProjectData.zip .
   ```

4. Check that these two folders now exist:

   ```
   data/databento/   the raw order files, one per trading day (3.8 GB)
   data/models/      my trained models (116 MB), used by the Level 1 tests and Level 3
   ```

You can delete the zip afterwards. `data/` is in `.gitignore`, so none of it gets committed.

With your own Databento account you can download the same files instead with
`python python/download_data.py --all` (it shows the cost before spending anything, about $13).

## Level 0: check the report's numbers (a few minutes, any computer)

`report/report.ipynb` rebuilds every number, table and figure in the report from `report/summary/`. It
needs no data, no Docker and no C++, only Python 3.13 (from python.org). From the repo root,
make a virtual environment, install the pinned packages into it, and open the notebook. The install is
about 1.5 GB, because `requirements.txt` also has the training packages.

Mac or Linux terminal:

```
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter notebook report/report.ipynb
```

Windows PowerShell:

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m jupyter notebook report\report.ipynb
```

The notebook opens in your browser. Choose Run, then Run All Cells. `.venv/` is in `.gitignore`.

## Setup: Docker Desktop (for Levels 1 and 2)

Levels 1 and 2 run in one Linux container, the same on a Mac and on Windows. The full reproduce in
Level 2 needs **16 GB** of memory and about **150 GB** of free disk. Level 1 needs much less.

**On a Mac**

1. Install Docker Desktop and start it.
2. In Docker Desktop, open Settings, then Resources. Set memory to at least 16 GB and the disk limit to
   at least 150 GB.
3. Open Terminal for every command below.

**On Windows**

1. Open PowerShell as administrator and run `wsl --install`. Restart when it finishes. This installs
   Ubuntu inside Windows (WSL).
2. Install Docker Desktop and start it. In Settings, General, keep "Use the WSL 2 based engine" on. In
   Settings, Resources, WSL integration, turn on Ubuntu.
3. Give WSL enough memory. In File Explorer, go to `C:\Users\<your user name>`, create a file named
   `.wslconfig` with these two lines, then run `wsl --shutdown` in PowerShell:

   ```
   [wsl2]
   memory=16GB
   ```

4. Open the Ubuntu app from the Start menu. Run every command below in that Ubuntu terminal, not in
   PowerShell, and keep the repo inside Ubuntu (under `~`), not under `/mnt/c`, which is much slower.

**Then, on either**

1. Get the repo and go into it. The repo is private, so `git` asks for your GitHub user name and, as the
   password, a personal access token (GitHub, Settings, Developer settings, Personal access tokens):

   ```
   git clone https://github.com/ethanzhang95/Stat4170-FinalProject-EthanZhang.git
   cd Stat4170-FinalProject-EthanZhang
   ```

2. Put the data in place as described in The data.
3. Build the image and open a shell in it:

   ```
   docker build -t stat4170-final -f infra/docker/Dockerfile .
   docker run --rm -it -v "$PWD:/work" stat4170-final bash
   ```

Every command in Levels 1 and 2 runs inside that shell, from `/work`. Inside the container, `python` is
Python 3.13 with every package from `requirements.txt`. Type `exit` to leave it.

## Level 1: check the code (about 15 minutes)

```
sh cpp/test.sh                     # build the C++ and run the unit tests
python python/mbo/test_score.py    # hand-made checks of the timed scoring rule
```

Expected: every C++ test passes. With `data/models/` in place, the fast-variant tests also run and check
that the fast big trees and fast neural net give byte-identical predictions to the plain ones. Without it
they are skipped.

## Level 2: reproduce the full experiment (about a day)

This redoes everything from the raw orders: book, features, training, replay, scoring. Run Level 1 first,
because it builds the C++ programs these steps call. Then run the steps in order. Each one writes to
`data/`.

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

## Level 3: the official timing run on AWS (optional, a few hours)

My timings come from one dedicated core of an AWS `c7i.2xlarge` (Intel Xeon Platinum 8488C, Ubuntu
24.04, GCC 13.3). `infra/aws/bench.sh` does the whole run: it pins one core, takes its sibling thread
offline, builds with `-march=native`, and times every model in a fixed shuffled order with repeats and a
cold-cache pass. The core is pinned but not isolated from the operating system (`isolcpus`). Report Section
9.4 covers the effect. It needs a real Linux server with `sudo`, not Docker Desktop. It uses my trained
models from the zip and the frozen pairs, so nothing is retrained. Your timings will differ a little from
mine, but the speed order of the models should not.

1. In the AWS console, launch an EC2 instance: type `c7i.2xlarge`, image Ubuntu Server 24.04, a **150 GB**
   gp3 disk, a key pair you download, and SSH allowed from your IP.
2. Connect from your computer (Mac Terminal or Windows PowerShell) and install the tools:

   ```
   ssh -i <key>.pem ubuntu@<server ip>
   sudo apt-get update && sudo apt-get install -y docker.io git build-essential cmake python3
   sudo usermod -aG docker ubuntu
   exit
   ```

   Then connect again with the same `ssh` command, so the Docker permission takes effect.
3. Clone the repo and `cd` into it as in Setup ("Then, on either", step 1), then copy the zip over and
   unzip it as in The data.
4. Build the image, open the Docker shell, build the C++, then convert the raw files and compute the
   features (Level 1, then Level 2 steps 1 and 2). Scoring in step 6 reads the features.

   ```
   docker build -t stat4170-final -f infra/docker/Dockerfile .
   docker run --rm -it -v "$PWD:/work" stat4170-final bash
   sh cpp/test.sh
   python python/mbo/convert.py
   python python/mbo/export.py
   exit
   ```

5. On the server itself, outside Docker, run the timing in two phases:

   ```
   sh infra/aws/bench.sh valid    # validation days and the group size sweep
   sh infra/aws/bench.sh test     # test days, repeats and the cold-cache pass
   ```

6. Open the Docker shell again (the `docker run` line above) and score the new timings:

   ```
   python python/mbo/evaluate.py data/replay/aws_valid data/replay/aws_valid.npz
   python python/mbo/evaluate.py data/replay/final data/replay/final.npz
   python python/mbo/analysis.py judge data/replay/final.npz data/replay/final
   for d in 20260812 20260813 20260814; do
     python python/mbo/queue_race.py data/replay/final/$d $d 1ms data/replay/final/$d/queue_race_1ms.json
     python python/mbo/placebo.py data/replay/final/$d $d
   done
   python python/mbo/report_summary.py
   jupyter nbconvert --to notebook --execute --inplace report/report.ipynb
   exit
   ```

   `report/report.ipynb` now shows the report's tables and figures with your timings.
7. To look at it on your own computer, copy it back from there:
   `scp -i <key>.pem ubuntu@<server ip>:~/Stat4170-FinalProject-EthanZhang/report/report.ipynb .`
8. In the AWS console, terminate the instance and check that its volume is deleted, so billing stops.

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
