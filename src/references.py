"""Reference design of one benchmark (dataset, area limit) and its accuracy under RRAM noise.

The reference is the most accurate design that fits the area limit among the high-precision designs
(C_B = 3, d_b = 2, Q_B = 32; D and o_b free), by hardware-aware validation accuracy (ties: lower energy).
Its clean accuracy and its worst accuracy over the 20 noise trials set the accuracy limits of every search:
a design is accepted if its worst noisy accuracy is at least (reference worst - allowed loss).

  python src/references.py --dataset ucihar --area 1
Output: results/references/<dataset>_area<A>.json
"""

import argparse
import csv
import json

import numpy as np

import hdc
import params

FAMILY = {"CB": 3, "db": 2, "QB": 32}
KEYS = ("D", "ob", "CB", "db", "QB")


def reference_path(dataset, area):
    return params.RESULTS / ("references" + params.RESULTS_SUFFIX) / f"{dataset}_area{area}.json"


def make_reference(dataset, area, split_seed=42, trials=params.NOISE_TRIALS):
    x, y, _xt, _yt, tr, va = hdc.load_split(dataset, split_seed)
    C = params.CLASSES[dataset]
    path = params.RESULTS / "stage1" / dataset / f"area{area}" / "feasible_designs.csv"
    with open(path, newline="", encoding="utf-8") as f:
        cand = [r for r in csv.DictReader(f) if all(int(float(r[k])) == v for k, v in FAMILY.items())]
    if not cand:
        raise RuntimeError(f"no design of the reference family fits {area} mm^2 for {dataset}")

    scored, models = [], {}  # (accuracy, -energy, row); quantized model and ADC scale per D
    for D in sorted({int(float(r["D"])) for r in cand}):
        mq = hdc.quantized(hdc.train(x[tr], y[tr], D, FAMILY["CB"], FAMILY["QB"], C), FAMILY["CB"])
        inp = hdc.make_inputs(x[va], D, FAMILY["QB"], FAMILY["db"])
        inp_cal = hdc.make_inputs(x[tr][hdc.calibration_indices(len(tr))], D, FAMILY["QB"], FAMILY["db"])
        scale = hdc.adc_scale(mq, inp_cal)
        for r in cand:
            if int(float(r["D"])) == D:
                acc = hdc.accuracy_hw(mq, inp, y[va], int(float(r["ob"])), scale)
                scored.append((acc, -float(r["E_proxy_pJ"]), r))
        models[D] = mq, scale
        del inp, inp_cal  # MNIST inputs at Q_B = 32 take about 2 GB per dimension
        print(f"{dataset} {area} mm2: trained D={D}", flush=True)
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    clean, _, best = scored[0]
    D, ob, CB, db, QB = (int(float(best[k])) for k in KEYS)
    mq, scale = models[D]
    inp = hdc.make_inputs(x[va], D, QB, db)
    print(f"reference: D={D} ob={ob} (validation accuracy {clean:.4f}, best of {len(scored)} designs)", flush=True)

    noisy = []
    for t in range(trials):
        noisy.append(hdc.accuracy_hw(hdc.rram_noise(mq, hdc.noise_rng(t)), inp, y[va], ob, scale))
        print(f"noise trial {t + 1:02d}/{trials}: {noisy[-1]:.6f}", flush=True)
    noisy = np.asarray(noisy)
    out = {
        "dataset": dataset,
        "area_limit_mm2": area,
        "D": D,
        "ob": ob,
        "CB": CB,
        "db": db,
        "QB": QB,
        "reference_clean_accuracy": clean,
        "reference_noisy_mean": float(noisy.mean()),
        "reference_noisy_std": float(noisy.std()),
        "reference_noisy_worst": float(noisy.min()),
        "mc_trials_executed": trials,
        "noisy_trials": noisy.tolist(),
        "reference_proxy_energy_pJ": float(best["E_proxy_pJ"]),
        "reference_proxy_area_mm2": float(best["A_guarded_mm2"]),
        "split_seed": split_seed,
        "train_samples": len(tr),
        "validation_samples": len(va),
    }
    p = reference_path(dataset, area)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=params.DATASETS, required=True)
    ap.add_argument("--area", type=params.area_value, choices=params.ALL_AREAS, required=True)
    a = ap.parse_args()
    make_reference(a.dataset, a.area)


if __name__ == "__main__":
    main()
