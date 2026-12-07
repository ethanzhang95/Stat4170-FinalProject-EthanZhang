"""Write the trained models in the formats the C++ reads (plan v10, Section 5.4).

data/models/<stage>/cpp/
  linear_<h>.bin, trees_small_<h>.bin, trees_big_<h>.bin   python/bridge/formats.py model files (HPMD)
  mlp_<h>.bin                                              HPMP, read by cpp/include/hp/mbo_models.hpp
  models.json                                              weighted-mid slopes and the file list

Run from Stat4170-FinalProject:
  python/finance/.venv/bin/python python/mbo/export_models.py valid
"""
import json
import struct
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "bridge"))
from dataset import HORIZONS_NS  # noqa: E402
from formats import KIND_LINEAR, KIND_TREES, trees_from_lightgbm, write_model  # noqa: E402

OUT = Path("data/models")


def write_mlp(path, npz):
    z = np.load(npz)
    mu, sd = z["mu"].astype("<f8"), z["sd"].astype("<f8")
    w1, b1 = z["0_weight"], z["0_bias"]
    w2, b2 = z["2_weight"], z["2_bias"]
    w3, b3 = z["4_weight"], z["4_bias"]
    width, n_in = w1.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIII", b"HPMP", 1, n_in, width))
        for a in (mu, sd, w1, b1, w2, b2, w3.ravel(), b3):
            f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())


def main(stage):
    src = OUT / stage
    dst = src / "cpp"
    dst.mkdir(parents=True, exist_ok=True)
    res = json.loads((src / "results.json").read_text())
    names = json.loads((src / "meta.json").read_text())["features"]
    nf = len(names)
    out = {"features": names, "weighted_mid_feature": names.index("wmid_dev"), "horizons": {}}
    for h in HORIZONS_NS:
        r = res[h]
        write_model(dst / f"linear_{h}.bin", KIND_LINEAR, nf, 0.0, 0.0, linear=(np.asarray(r["linear"]["w"]), r["linear"]["b"]))
        for name in ("trees_small", "trees_big"):
            dump = lgb.Booster(model_file=str(src / f"{name}_{h}.txt")).dump_model()
            write_model(dst / f"{name}_{h}.bin", KIND_TREES, nf, 0.0, 0.0, trees=trees_from_lightgbm(dump))
        write_mlp(dst / f"mlp_{h}.bin", src / f"mlp_{h}.npz")
        out["horizons"][h] = {"weighted_mid_beta": r["weighted_mid"]["beta"], "ns": HORIZONS_NS[h]}
    (dst / "models.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {len(list(dst.glob('*.bin')))} model files to {dst}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "valid")
