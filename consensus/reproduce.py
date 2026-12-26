"""Offline rebuild of the checked-in analyses and figure."""
import argparse
from pathlib import Path

from .fit import analyze, write_csv
from .phase import sweep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("pilot/results"))
    ap.add_argument("--reuse-phase", action="store_true", help="Reuse existing Monte Carlo tables")
    args = ap.parse_args()
    out = args.out
    for label, train, test in [("axes_fit", [101, 102], [201, 202]),
                               ("sphere_fit", [301, 302], [401, 402]),
                               ("transfer", [101, 102], [401, 402])]:
        summary = analyze([Path("pilot")/str(i) for i in train],
                          [Path("pilot")/str(i) for i in test], out/label)
        print(label, flush=True)
        for key, value in summary["test"].items():
            print(f"  {key:25s} a={value['a']:+.2f}  joint RMSE {value['joint_rmse_pp']:.3f} pp")
    if not args.reuse_phase:
        values = [-1, -.5, -.1, 0, .1, .25, .5, 1, 1.15, 1.5, 2, 3]
        for label, geometry, n, p, runs, steps, times in [
                ("axes", "axes", 3, 3, 256, 1200, [24, 120, 300, 600]),
                ("sphere3", "sphere", 3, 6, 256, 1200, [24, 120, 300, 600]),
                ("sphere", "sphere", 12, 6, 128, 6000, [96, 600, 1200, 3000])]:
            print("Simulating", label, flush=True)
            results = sweep(values, range(10000, 10000+runs), n, 3, p, steps, geometry,
                            times, batch_size=runs//2)
            write_csv(out/(label+".csv"), results)
    from .plot import plot
    plot(out)


if __name__ == "__main__":
    main()
