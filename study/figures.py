"""Generates paper figures from results/raw and exports the plotted values.

May be used with the following command:
    python -m study.figures [--root results/raw] [--out figures] [--n_boot 10000]
                            [--conditions S15 S35 M]
                            [--val_random "results/raw/<random run>_{setting}"]

Uses the same data and hierarchical bootstrap as study.analysis, with a fixed
seed. With matching --n_boot and --conditions, figure values will match
results/tables/hypotheses.csv.
Note: Run only after the seed set is final. Excluded conditions are never loaded.

Also writes three PDFs and one CSV to --out:
    gain_by_setting.pdf
        Gain over random at S15, S25 and S35. Shows the mean across seeds,
        95% bootstrap CIs and individual seed results. S15 is the control.
    worst_case_regret.pdf
        Worst-case regret (W), the primary H2 endpoint. Lower is better;
        zero means no loss against either specialist.
    learning_curves.pdf
        Gain over random on val_sub10 across training steps, for saved
        snapshot and final policies. CIs are calculated across volumes,
        since each curve represents a single training run.
        Only generated when --val_random is provided, using {setting}
        as a placeholder for s15, s25 or s35.
    values.csv
        Numerical values behind the figures, including estimates and
        confidence interval bounds.
"""
import argparse
import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from study import analysis, metrics

# Distinct in colour and in shape, so that the figures also read in greyscale.
COLOR = {"S15": "#0072B2", "S35": "#D55E00", "M": "#009E73"}
MARKER = {"S15": "o", "S35": "s", "M": "^"}
# A policy saved as final.pt is placed at the training budget; snapshots are at their step count.
BUDGET = 200000
# val_sub10 evaluations of saved policies, e.g. S15_seed1_snapshot_0100030_s15, S35_seed2_final_s35.
CURVE_RUN = re.compile(r"^((?:S15|S35|M)_seed\d+)_(?:snapshot_(\d+)|final)_(s\d+)(?:_b4)?$")


def _point(ax, x, est, ci, condition, seeds=None, label=None):
    """One estimate with its CI, and one dot per seed just to the right of it."""
    ax.errorbar(x, est, yerr=[[est - ci[0]], [ci[1] - est]], fmt=MARKER[condition], ms=6, capsize=3,
                color=COLOR[condition], label=label, zorder=3)
    if seeds is not None:
        ax.plot(np.full(len(seeds), x + 0.07), seeds, ".", ms=4, alpha=0.5, color=COLOR[condition],
                zorder=2)


def gain_figure(data, est, ci, path):
    present = [c for c in analysis.CONDITIONS if c in data]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    rows = []
    for j, c in enumerate(present):
        shift = (j - (len(present) - 1) / 2) * 0.22
        for i, s in enumerate(analysis.SETTINGS):
            key = "G_{}_{}".format(c, s)
            seed_gains = data[c][s].mean(axis=1)
            _point(ax, i + shift, est[key], ci[key], c, seed_gains, c if i == 0 else None)
            rows.append(("gain_by_setting", c, s, "", est[key], ci[key][0], ci[key][1]))
    # The zero line is in the legend, not written on the axes, where it could sit on top of a marker.
    ax.axhline(0, ls="--", lw=0.8, color="grey", label="random policy")
    ax.set_xticks(range(len(analysis.SETTINGS)))
    ax.set_xticklabels(["s15", "s25 (held out of training)", "s35"])
    ax.set_ylabel("gain over random (AUC of SSIM)")
    ax.legend(frameon=False, ncol=len(present) + 1, loc="upper right")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return rows


def regret_figure(worst, est, ci, path):
    present = [c for c in analysis.CONDITIONS if c in worst]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    rows = []
    for x, c in enumerate(present):
        key = "W_" + c
        _point(ax, x, est[key], ci[key], c, worst[c])
        rows.append(("worst_case_regret", c, "", "", est[key], ci[key][0], ci[key][1]))
    ax.axhline(0, ls="--", lw=0.8, color="grey")
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present)
    ax.set_ylabel("worst-case regret W")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return rows


def learning_curves(root, val_random, path):
    """Gain over random on val_sub10 of every saved policy found in root, against training steps."""
    curves = {}  # (run, setting) -> [(steps, mean, low, high)]
    for run_dir in sorted(glob.glob(os.path.join(root, "*"))):
        match = CURVE_RUN.match(os.path.basename(run_dir))
        if not match:
            continue
        run, steps, setting = match.groups()
        randoms = sorted(glob.glob(val_random.format(setting=setting)))
        if not randoms:
            print("no val_sub10 random run for {}: left out {}".format(setting, run_dir))
            continue
        mean, low, high = metrics.bootstrap_ci(metrics.volume_gains(run_dir, randoms)[1])
        step = int(steps) if steps else BUDGET
        curves.setdefault((run, setting), []).append((step, mean, low, high))
    if not curves:
        print("no learning curves: found no saved policy evaluated on val_sub10 with a random run")
        return []
    settings = sorted({s for _, s in curves})
    fig, axes = plt.subplots(1, len(settings), figsize=(7.0, 2.4), squeeze=False, sharey=True)
    rows = []
    for ax, setting in zip(axes[0], settings):
        seen = set()  # one legend entry per condition, whatever the number of seeds
        for (run, s), points in sorted(curves.items()):
            if s != setting:
                continue
            condition = run.split("_")[0]
            x, mean, low, high = zip(*sorted(points))
            ax.errorbar(x, mean, yerr=[np.array(mean) - low, np.array(high) - mean],
                        marker=MARKER[condition], ms=4, capsize=2, lw=1, alpha=0.8,
                        color=COLOR[condition], label=None if condition in seen else condition)
            seen.add(condition)
            rows += [("learning_curves", run, setting, p[0]) + p[1:] for p in sorted(points)]
        ax.axhline(0, ls="--", lw=0.8, color="grey")
        ax.set_title(setting)
        ax.set_xlabel("environment steps")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:g}k".format(v / 1000)))
        ax.legend(frameon=False)
    axes[0][0].set_ylabel("gain over random (val_sub10)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="results/raw")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--conditions", nargs="+", choices=analysis.CONDITIONS,
                        default=list(analysis.CONDITIONS),
                        help="conditions to read; leaving M out never opens its results")
    parser.add_argument("--val_random",
                        help="glob of the random runs on val_sub10, with {setting} in it")
    args = parser.parse_args()
    # 8 pt text, and TrueType fonts (type 42) because some publishers reject the default type 3.
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    data, used = analysis.load(args.root, args.conditions)
    for c in used:
        print("{}: seeds {}".format(c, used[c]))
    if not set(analysis.SPECIALIST.values()) <= set(data):
        parser.error("the regrets need both specialists, S15 and S35")
    est, worst = analysis.point_estimates(data)
    draws = analysis.bootstrap(data, args.n_boot)
    ci = {name: analysis.interval(d) for name, d in draws.items()}
    os.makedirs(args.out, exist_ok=True)
    rows = gain_figure(data, est, ci, os.path.join(args.out, "gain_by_setting.pdf"))
    rows += regret_figure(worst, est, ci, os.path.join(args.out, "worst_case_regret.pdf"))
    if args.val_random:
        rows += learning_curves(os.path.expanduser(args.root), args.val_random,
                                os.path.join(args.out, "learning_curves.pdf"))
    with open(os.path.join(args.out, "values.csv"), "w") as f:
        writer = csv.writer(f)
        writer.writerow(["figure", "condition_or_run", "setting", "steps", "estimate",
                         "ci_low", "ci_high"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
