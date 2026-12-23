"""This file contains the statistics for the main results: gains, regret, hypotheses H1 to H5 and two extra added analyses.

    python -m study.analysis --check  # checks the results folder and lists out the seeds and volumes found for all runs
    python -m study.analysis --conditions S15 S35  # reports H1 and H3, and the gains of each specialist policy.
    python -m study.analysis [--root results/raw] [--out results/tables] [--n_boot 10000]  # n_boot is the number of boostrap resamples, which is 10000 by default.
    It prints out one line per each row to the terminal, and writes two CSV files: hypotheses.csv and gain_by_seed.csv.

Input (results/raw/ only): for each condition (S15, S35, M) and seed, the final policy evaluated at
s15, s25 and s35, named test_<condition>_seed<k>_final_<setting> with or without the suffix _b4
(batch size 4); and the random runs test_random<k>_<setting> for k = 1 to 3, which every gain is
measured against. A seed missing at any setting is left out and printed, so run this only once
the seed set is final.

Definitions (from HYPOTHESES.md):
    gain      AUC of the policy minus the mean AUC of the three random runs on the same images,
              averaged over the slices of each volume (study.metrics.volume_gains).
    G(c,s)   gain of condition c at setting s: computed mean over volumes, then over seeds.
    regret    r(c,s) = G(specialist,s) - gain of one seed of c at s, where the specialist is S15
              at s15 and S35 at s35, averaged over the specialist's seeds so that it is one fixed
              reference per setting.
    W         worst-case regret of one seed: the larger of its regrets at s15 and s35. The primary
              endpoint (H2) compares the mean of W across conditions.
    margin    25% of the specialist's gain at a setting, the smallest effect of interest.

"""
import argparse
import collections
import csv
import glob
import itertools
import os

import numpy as np

from study import metrics

CONDITIONS = ("S15", "S35", "M")
SETTINGS = ("s15", "s25", "s35")
SEEDS = (1, 2, 3, 4)
RANDOM_SEEDS = (1, 2, 3)
# The condition trained at a setting is the reference ("specialist") there. s25 has no
# specialist because it was held out of all training.
SPECIALIST = {"s15": "S15", "s35": "S35"}
# Snapshots at 100k steps (half of the budget) of the specialists, each judged at the setting it
# was trained for. M saw about 100k steps at each setting, so this is the matched comparison.
SNAPSHOT_100K = (("S15", "s15"), ("S35", "s35"))

# One line of the results table. p_holm and the verdict are only filled in where a test applies.
Row = collections.namedtuple("Row", "name estimate ci_low ci_high p p_holm verdict note")


# ---- loading ----------

def _find_run(paths):
    """The one evaluation that exists among `paths`, or None.

    A policy evaluated at both batch sizes is an error rather than a choice: the two copies are
    equivalent (max SSIM difference 1.2e-7), but silently picking one would hide a duplicate run."""
    found = [p for p in paths if os.path.exists(os.path.join(p, "scores.npz"))]
    if len(found) > 1:
        raise ValueError("evaluated twice, keep one: " + ", ".join(found))
    return found[0] if found else None


def _final(root, run, setting):
    stem = os.path.join(root, "test_{}_final_{}".format(run, setting))
    return _find_run([stem, stem + "_b4"])


def _snapshot_100k(root, run, setting):
    # The snapshot is saved at the first episode boundary after 100,000 steps, so its step count
    # depends on the episode length (100030 for S15, 100020 for S35). The wildcard covers both.
    stem = os.path.join(root, "test_{}_snapshot_01000??_{}".format(run, setting))
    return _find_run(sorted(glob.glob(stem) + glob.glob(stem + "_b4")))


def load(root, conditions=CONDITIONS):

    root = os.path.expanduser(root)
    randoms = {s: [os.path.join(root, "test_random{}_{}".format(k, s)) for k in RANDOM_SEEDS]
               for s in SETTINGS}
    data, used, volumes = {}, {}, None

    def gains(path, setting):
        nonlocal volumes
        names, g = metrics.volume_gains(path, randoms[setting])
        if volumes is not None and names != volumes:
            raise ValueError("{} is not on the same volumes as the other runs".format(path))
        volumes = names
        return g

    for cond in conditions:
        rows, used[cond] = {s: [] for s in SETTINGS}, []
        for seed in SEEDS:
            paths = {s: _final(root, "{}_seed{}".format(cond, seed), s) for s in SETTINGS}
            if any(p is None for p in paths.values()):
                print("left out: {} seed {} (not evaluated at every setting)".format(cond, seed))
                continue
            used[cond].append(seed)
            for s, p in paths.items():
                rows[s].append(gains(p, s))
        if used[cond]:
            data[cond] = {s: np.array(r) for s, r in rows.items()}
    if "M" in conditions:  # the 100k snapshots are only compared with M
        for cond, s in SNAPSHOT_100K:
            found = [(seed, _snapshot_100k(root, "{}_seed{}".format(cond, seed), s)) for seed in SEEDS]
            found = [(seed, p) for seed, p in found if p is not None]
            if found:
                used[cond + "_100k"] = [seed for seed, _ in found]
                data[cond + "_100k"] = {s: np.array([gains(p, s) for _, p in found])}
    return data, used


def _n_volumes(data):
    return next(iter(next(iter(data.values())).values())).shape[1]


def _n_seeds(data):
    return {c: next(iter(d.values())).shape[0] for c, d in data.items()}


# ---- statistics ----------------------------------------------------------------------------

def _means(data, volumes, seeds):

    return {c: {s: a[seeds[c]][:, volumes].mean(axis=1) for s, a in d.items()}
            for c, d in data.items()}


def endpoints(gm):
    """Every reported statistic, from per-seed mean gains gm[condition][setting] maps to (seeds,)."""

    stats, worst = {}, {}
    reference = {s: gm[c][s].mean() for s, c in SPECIALIST.items()}
    for s, g in reference.items():
        stats["margin_" + s] = 0.25 * g
    for c, per_setting in gm.items():
        for s, g in per_setting.items():
            stats["G_{}_{}".format(c, s)] = g.mean()
    for c in CONDITIONS:
        if c not in gm:
            continue
        # The reference is the mean over the specialist's seeds, including the seed being judged,
        # as pre-registered. It makes the specialist's regret at its own setting average to 0.
        regret = {s: reference[s] - gm[c][s] for s in SPECIALIST}
        for s, r in regret.items():
            stats["r_{}_{}".format(c, s)] = r.mean()
        worst[c] = np.maximum(regret["s15"], regret["s35"])
        stats["W_" + c] = worst[c].mean()
    stats["H1"] = stats["r_S35_s15"]
    stats["H3"] = stats["r_S35_s15"] - stats["r_S15_s35"]
    if "M" in gm:
        for c in ("S15", "S35"):
            stats["H2_M_" + c] = stats["W_M"] - stats["W_" + c]
            stats["H5_" + c] = stats["G_M_s25"] - stats["G_{}_s25".format(c)]
        for s in SPECIALIST:
            stats["H4_" + s] = stats["r_M_" + s] - stats["margin_" + s]
        for s, c in SPECIALIST.items():
            if c + "_100k" in gm:
                stats["step_matched_" + s] = stats["G_M_" + s] - stats["G_{}_100k_{}".format(c, s)]
    for s in SETTINGS:
        best = max(stats["G_{}_{}".format(c, s)] for c in CONDITIONS if c in gm)
        for c in CONDITIONS:
            if c in gm:
                stats["best_{}_{}".format(c, s)] = best - stats["G_{}_{}".format(c, s)]
    return stats, worst


def point_estimates(data):
    """The statistics on the data as observed: every volume and every seed, once."""
    volumes = np.arange(_n_volumes(data))
    seeds = {c: np.arange(n) for c, n in _n_seeds(data).items()}
    return endpoints(_means(data, volumes, seeds))


def bootstrap(data, n_boot=10000, seed=0):
    """Hierarchical bootstrap of every statistic in `endpoints`: draws[name] -> (n_boot,).

    Each resample first draws volumes with replacement, one draw shared by all policies. Regret
    subtracts the gains of different policies on the same volumes, so sharing the draw keeps that
    pairing and lets volume-to-volume difficulty cancel. It then draws seeds with replacement
    separately within each condition, because the seeds of different conditions are independent
    training runs. The interval therefore covers the choice of test volumes and of training seed
    (which includes the order of the training data). It does not cover a different training
    split, because the split was the same for every run."""
    rng = np.random.RandomState(seed)
    n_vol, n_seeds = _n_volumes(data), _n_seeds(data)
    draws = collections.defaultdict(list)
    for _ in range(n_boot):
        volumes = rng.randint(0, n_vol, n_vol)
        seeds = {c: rng.randint(0, n, n) for c, n in n_seeds.items()}
        stats, _ = endpoints(_means(data, volumes, seeds))
        for name, value in stats.items():
            draws[name].append(value)
    return {name: np.array(v) for name, v in draws.items()}


def interval(draws):
    """Percentile 95% confidence interval."""
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def exact_permutation_p(a, b):
    """One-sided exact p-value that mean(a) is below mean(b).
    Every way of splitting the pooled values into a group of len(a) and a group of len(b) is
    enumerated. The p-value is the share of splits whose mean difference (first group minus second)
    is at least as small as the observed one. The smallest value reachable is 1 over the number of
    splits: 1/70 for 4 against 4 seeds, 1/35 for 4 against 3, 1/15 for 2 against 4."""
    pooled, n = np.concatenate([a, b]), len(a)
    observed = np.mean(a) - np.mean(b)
    hits = total = 0
    for first in itertools.combinations(range(len(pooled)), n):
        in_first = np.zeros(len(pooled), dtype=bool)
        in_first[list(first)] = True
        # 1e-12 so that a split tied with the observed one counts despite rounding error
        hits += pooled[in_first].mean() - pooled[~in_first].mean() <= observed + 1e-12
        total += 1
    return hits / total


def p_below_zero(draws):
    """Bootstrap one-sided p-value for "the statistic is below 0": the share of resamples that
    are not. The +1 in numerator and denominator keeps p above 0 for a finite number of draws."""
    return (1 + np.sum(draws >= 0)) / (len(draws) + 1)


def p_above_zero(draws):
    """Bootstrap one-sided p-value for "the statistic is above 0" (see p_below_zero)."""
    return (1 + np.sum(draws <= 0)) / (len(draws) + 1)


def holm(p):
    """Holm step-down adjustment. The smallest p is multiplied by the number of tests, the next by
    that number minus one, and so on; a running maximum keeps adjusted values in the same order."""
    order, m = np.argsort(p), len(p)
    adjusted, running = np.empty(m), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def verdict_h1(estimate, ci, margin):
    """H1: supported if the CI lower bound is above 0 and the estimate reaches the margin;
    rejected if the CI upper bound is below the margin; otherwise inconclusive."""
    if ci[0] > 0 and estimate >= margin:
        return "supported"
    return "rejected" if ci[1] < margin else "inconclusive"


def verdict_h2(p, ci):
    """H2, with one entry in p and ci per comparison (M against S15, M against S35).

    Supported only if both permutation p-values are at most 0.05 and both bootstrap CIs lie
    entirely below 0. Rejected if either CI lies entirely above 0. With 2 seeds of M against 4 of
    a specialist the smallest p-value is 1/15, so "supported" cannot be reached."""
    if all(x <= 0.05 for x in p) and all(c[1] < 0 for c in ci):
        return "supported"
    return "rejected" if any(c[0] > 0 for c in ci) else "inconclusive"


# ---- results table -------------------------------------------------------------------------

def _holm_rows(family):
    """Holm correction over H3 to H5. family[name] = (p-values of its parts, one flag per part that
    says whether the CI excludes 0 on the claimed side).
    H4 has one part per setting and H5 one per specialist. A hypothesis made of several parts holds
    only if all parts do, so its p-value is the largest of its parts' and every CI must exclude 0."""
    names = list(family)
    raw = np.array([max(family[n][0]) for n in names])
    rows = []
    for name, p, adjusted in zip(names, raw, holm(raw)):
        verdict = "supported" if adjusted <= 0.05 and all(family[name][1]) else "not supported"
        rows.append(Row("{} (family, p = largest p of its parts)".format(name), np.nan, np.nan,
                        np.nan, p, adjusted, verdict, "Holm over H3 to H5"))
    return rows


def report(data, n_boot, seed=0):
    """The results table: H1 to H5, the two added analyses, then the gain of every condition."""
    est, worst = point_estimates(data)
    draws = bootstrap(data, n_boot, seed)
    ci = {name: interval(v) for name, v in draws.items()}

    def row(name, key, p=None, verdict="", note=""):
        return Row(name, est[key], ci[key][0], ci[key][1], p, None, verdict, note)

    rows = [row("H1 r(S35, s15)", "H1", verdict=verdict_h1(est["H1"], ci["H1"], est["margin_s15"]),
                note="margin 0.25 G(S15, s15) = {:+.5f}".format(est["margin_s15"]))]
    p3 = p_above_zero(draws["H3"])
    rows.append(row("H3 r(S35, s15) - r(S15, s35)", "H3", p3))
    if "M" in data:
        permutation = [exact_permutation_p(worst["M"], worst[c]) for c in ("S15", "S35")]
        verdict = verdict_h2(permutation, [ci["H2_M_S15"], ci["H2_M_S35"]])
        note = "{} seeds of M against {} and {}".format(
            len(worst["M"]), len(worst["S15"]), len(worst["S35"]))
        for c, p in zip(("S15", "S35"), permutation):
            rows.append(row("H2 W(M) - W({})".format(c), "H2_M_" + c, p, verdict=verdict, note=note))
        p4 = [p_below_zero(draws["H4_" + s]) for s in SPECIALIST]
        p5 = [p_above_zero(draws["H5_" + c]) for c in ("S15", "S35")]
        for s, p in zip(SPECIALIST, p4):
            rows.append(row("H4 r(M, {}) - margin".format(s), "H4_" + s, p))
        for c, p in zip(("S15", "S35"), p5):
            rows.append(row("H5 G(M) - G({}) at s25".format(c), "H5_" + c, p))
        rows += _holm_rows({
            "H3": ([p3], [ci["H3"][0] > 0]),
            "H4": (p4, [ci["H4_" + s][1] < 0 for s in SPECIALIST]),
            "H5": (p5, [ci["H5_" + c][0] > 0 for c in ("S15", "S35")]),
        })
        # Added analysis 1: M against each specialist's snapshot at 100k steps, which has seen as
        # many steps at that setting as M has.
        for s in SPECIALIST:
            if "step_matched_" + s in est:
                name = "extra: G(M) - G(S{}, 100k) at {}".format(s[1:], s)
                rows.append(row(name, "step_matched_" + s))
        # Added analysis 2: regret against whichever condition is best at each setting, which also
        # covers s25, where there is no specialist.
        for c in CONDITIONS:
            for s in SETTINGS:
                rows.append(row("extra: regret of {} against the best condition at {}".format(c, s),
                                "best_{}_{}".format(c, s)))
    for c in data:
        for s, per_seed in data[c].items():
            sd = np.std(per_seed.mean(axis=1), ddof=1) if len(per_seed) > 1 else None
            rows.append(row("gain {} at {}".format(c, s), "G_{}_{}".format(c, s),
                            note="" if sd is None else "SD across seeds {:.5f}".format(sd)))
    return rows


def seed_rows(data, used):
    """Gain of every trained seed with its own CI over volumes only, which shows how far one seed
    is from the others compared with how uncertain a single seed's gain is. used[c] lists the seed
    number of each row of data[c], so a seed that load left out does not shift the numbering."""
    rows = []
    for c in data:
        for s, per_seed in data[c].items():
            for seed, volume_gains in zip(used[c], per_seed):
                mean, low, high = metrics.bootstrap_ci(volume_gains)
                rows.append((c, s, seed, mean, low, high))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="results/raw")
    parser.add_argument("--out", default="results/tables")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS),
                        help="conditions to read; leaving M out never opens its results")
    parser.add_argument("--check", action="store_true", help="list what was found and stop")
    args = parser.parse_args()
    data, used = load(args.root, args.conditions)
    for c in used:
        print("{}: seeds {}".format(c, used[c]))
    if not data:
        parser.error("no evaluated runs found under " + args.root)
    if args.check:
        print("volumes per run: {}".format(_n_volumes(data)))
        return
    if not set(SPECIALIST.values()) <= set(data):
        parser.error("H1 and the regrets need both specialists, S15 and S35")
    rows = report(data, args.n_boot)
    for r in rows:
        print("{:58s} {:+.5f} [{:+.5f}, {:+.5f}]  p={}  holm={}  {}  {}".format(
            r.name, r.estimate, r.ci_low, r.ci_high, "-" if r.p is None else "{:.4f}".format(r.p),
            "-" if r.p_holm is None else "{:.4f}".format(r.p_holm), r.verdict, r.note))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "hypotheses.csv"), "w") as f:
        writer = csv.writer(f)
        writer.writerow(Row._fields)
        writer.writerows(rows)
    with open(os.path.join(args.out, "gain_by_seed.csv"), "w") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "setting", "seed", "gain", "ci_low", "ci_high"])
        writer.writerows(seed_rows(data, used))


if __name__ == "__main__":
    main()
