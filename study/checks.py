"""Does the new evaluator reproduce the old one, image by image?

    python -m study.checks --run results/raw/smoke_lth_s15 --full ~/results/full/lowtohigh

`--full` is a folder from the earlier full-test-set run (scores.npy and img_ids.pkl). The
images of the new run are matched to it by (file name, slice). The check passes if the
largest SSIM difference is at most 1e-4.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

METRICS = ("ssim", "psnr", "nmse", "mse")


def regress(run_dir, full_dir, tol=1e-4):
    full_dir = Path(full_dir).expanduser()
    old = np.load(str(full_dir / "scores.npy"), allow_pickle=True).item()
    with open(str(full_dir / "img_ids.pkl"), "rb") as f:
        old_row = {(str(a), int(b)): row for row, (a, b) in enumerate(pickle.load(f))}
    with np.load(str(Path(run_dir).expanduser() / "scores.npz")) as f:
        new = {k: f[k] for k in f.files}

    new_pos, old_pos = [], []
    for pos, key in enumerate(zip(new["fname"], new["slice_id"])):
        key = (str(key[0]), int(key[1]))
        if key in old_row:
            new_pos.append(pos)
            old_pos.append(old_row[key])
    missing = len(new["fname"]) - len(new_pos)
    print("images in new run: {}, not found in old run: {}".format(len(new["fname"]), missing))

    ok = missing == 0
    for k in METRICS:
        diff = np.abs(new[k][new_pos] - old[k][old_pos])
        print("{:5s} max |new - old| = {:.2e}   mean = {:.2e}".format(k, diff.max(), diff.mean()))
        if k == "ssim":
            ok = ok and diff.max() <= tol
    print("PASSED" if ok else "FAILED (tolerance {})".format(tol))
    return bool(ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--full", required=True)
    args = parser.parse_args()
    sys.exit(0 if regress(args.run, args.full) else 1)
