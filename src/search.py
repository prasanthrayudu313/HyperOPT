"""Runs one search method on one benchmark (dataset, area limit, allowed accuracy loss).

  python src/search.py --dataset ucihar --area 1 --loss 0.05 --method hyperopt
  python src/search.py --dataset ucihar --area 2 --loss 0.01 --method hyperopt --variant noprune

Needs results/stage1 (src/stage1.py) and the reference of the benchmark (src/references.py).
Output: results/search/<dataset>/area<A>/loss<L>/<method>/ with summary.csv, winner.csv, status.csv (every evaluated
design) and, for HyperOPT, steps.csv. loss005, loss010, loss050 = 0.5 %, 1 %, 5 %.
"""

import argparse

import params
from baselines import run_csbo, run_microhd, run_microhd_e
from hyperopt import run_hyperopt

METHODS = ("hyperopt", "csbo", "microhd", "microhd_e")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=params.DATASETS, required=True)
    ap.add_argument("--area", type=params.area_value, choices=params.ALL_AREAS, required=True)
    ap.add_argument("--loss", type=float, choices=params.LOSSES, required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument(
        "--variant", default="", choices=("", "noprune", "nonoise", "noshare", "norefine"), help="HyperOPT ablation"
    )
    ap.add_argument(
        "--refine-extra", type=int, default=8, help="HyperOPT: largest number of designs the refinement trains"
    )
    ap.add_argument("--seed", type=int, default=params.SEED, help="CSBO sampling seed")
    a = ap.parse_args()
    trials = params.NOISE_TRIALS
    if a.method == "hyperopt":
        run_hyperopt(a.dataset, a.area, a.loss, trials, a.refine_extra, a.variant)
    elif a.method == "csbo":
        run_csbo(a.dataset, a.area, a.loss, trials, seed=a.seed)
    elif a.method == "microhd":
        run_microhd(a.dataset, a.area, a.loss, trials)
    else:
        run_microhd_e(a.dataset, a.area, a.loss, trials)


if __name__ == "__main__":
    main()
