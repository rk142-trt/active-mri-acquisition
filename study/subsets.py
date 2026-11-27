"""Seeded subsets of the validation and test volumes.

    python -m study.subsets    writes the split files, or checks existing ones against a
                               fresh draw

The volumes are drawn with numpy's RandomState(2027) from the sorted list of the upstream
split files. smoke2 is inside test_sub20. val_sub10 is for the pilot and learning curves,
test_sub20 for the main results.
"""
from pathlib import Path

import numpy as np

SPLIT_DIR = Path("activemri/data/splits/knee_singlecoil")
SUBSET_SEED = 2027
# name: (source split, number of volumes)
SUBSETS = {"val_sub10": ("val", 10), "test_sub20": ("test", 20), "smoke2": ("test", 2)}


def read_list(name):
    """Reads a split file the way upstream does."""
    with open(str(SPLIT_DIR / "{}.txt".format(name))) as f:
        return [line.rsplit("\n")[0] for line in f]


def draw():
    out = {}
    for name, (source, k) in SUBSETS.items():
        volumes = sorted(read_list(source))
        order = np.random.RandomState(SUBSET_SEED).permutation(len(volumes))
        out[name] = sorted(volumes[i] for i in order[:k])
    return out


def main():
    for name, volumes in draw().items():
        path = SPLIT_DIR / "{}.txt".format(name)
        if path.exists():
            print("{}: file matches a fresh draw: {}".format(name, read_list(name) == volumes))
        else:
            with open(str(path), "w", newline="\n") as f:
                f.write("\n".join(volumes) + "\n")
            print("wrote {} ({} volumes)".format(path, len(volumes)))


if __name__ == "__main__":
    main()
