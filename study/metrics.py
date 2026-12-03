"""Metrics from saved evaluation runs (results/raw/<name>/scores.npz).

The unit of analysis is the volume: AUC (mean SSIM over steps 0..T) is computed per image
and then averaged over the slices of each volume. Gains are paired, so the policy and the
random runs must have been evaluated on exactly the same images.
"""
import os

import numpy as np


def load_auc(run_dir):
    """AUC of every image in one run, as {(file name, slice): AUC}."""
    path = os.path.join(os.path.expanduser(str(run_dir)), "scores.npz")
    with np.load(path) as f:
        keys = list(zip(f["fname"].tolist(), f["slice_id"].tolist()))
        auc = f["ssim"].mean(axis=1)
    if len(set(keys)) != len(keys):
        raise ValueError("{}: an image appears twice".format(run_dir))
    return dict(zip(keys, auc))


def volume_gains(policy_dir, random_dirs):
    """Gain over random for each volume: AUC of the policy minus the mean AUC of the random runs.

    Returns the sorted volume names and an array with one gain per volume."""
    policy = load_auc(policy_dir)
    rnd = [load_auc(d) for d in random_dirs]
    for d, r in zip(random_dirs, rnd):
        if r.keys() != policy.keys():
            raise ValueError("{} and {} are not on the same images".format(policy_dir, d))
    per_volume = {}
    for key, auc in policy.items():
        per_volume.setdefault(key[0], []).append(auc - np.mean([r[key] for r in rnd]))
    names = sorted(per_volume)
    return names, np.array([np.mean(per_volume[n]) for n in names])


def bootstrap_ci(values, n_boot=10000, seed=0):
    """Mean of `values` and the percentile 95% CI of the mean, resampling volumes."""
    values = np.asarray(values, dtype=np.float64)
    picks = np.random.RandomState(seed).randint(0, len(values), size=(n_boot, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(values.mean()), float(low), float(high)
