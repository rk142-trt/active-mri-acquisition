"""Gain over random with a 95% CI over volumes, and the pilot rule of HYPOTHESES.md.

    python -m study.pilot gain --policy results/raw/A --random results/raw/B [results/raw/C ...]
    python -m study.pilot verdict --s15 A --s35 B --random15 C --random35 D --released15 E

`gain` prints the gain of one run over the random run(s) on the same images. On its own it
is the check before the pilot: the released policy at s15 against random on val_sub10.
`verdict` judges the 200,000-step snapshots. A is S15 evaluated at s15, B is S35 evaluated
at s35, C and D are random runs at the same two settings, E is the released policy at s15.
All runs must be on the same split.
"""
import argparse

from study.metrics import bootstrap_ci, volume_gains


def gain(policy_dir, random_dirs):
    names, gains = volume_gains(policy_dir, random_dirs)
    mean, low, high = bootstrap_ci(gains)
    print("{}: gain over random {:+.5f}, 95% CI [{:+.5f}, {:+.5f}], {} volumes".format(
        policy_dir, mean, low, high, len(names)))
    return mean, low, high


def call(s15, s35, released):
    """The pilot rule. Each argument is (mean, CI lower bound, CI upper bound) of a gain."""
    if s15[1] <= 0:
        return "FAIL"
    level = "PASS" if released[0] > 0 and s15[0] >= 0.25 * released[0] else "MARGINAL"
    if s35[1] <= 0:
        return "S35 FAILS ONLY (S15 is at {} level)".format(level)
    return level


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("gain")
    g.add_argument("--policy", required=True)
    g.add_argument("--random", nargs="+", required=True)
    v = sub.add_parser("verdict")
    for name in ("s15", "s35", "released15"):
        v.add_argument("--" + name, required=True)
    for name in ("random15", "random35"):
        v.add_argument("--" + name, nargs="+", required=True)
    args = parser.parse_args()

    if args.command == "gain":
        gain(args.policy, args.random)
        return
    s15 = gain(args.s15, args.random15)
    s35 = gain(args.s35, args.random35)
    released = gain(args.released15, args.random15)
    if released[1] <= 0:
        print("The released policy's CI includes 0: enlarge val_sub10 to 20 volumes first "
              "(HYPOTHESES.md, section 4).")
    print("25% of the released gain: {:+.5f}".format(0.25 * released[0]))
    print("Pilot call: {}".format(call(s15, s35, released)))


if __name__ == "__main__":
    main()
