"""Checks the final design of every benchmark and method on the validation set (repeats the search's check) and on
the untouched test set, with the same 20 noise draws as the search.

A method's final design is the design it returns if that design meets the accuracy and area limits (the area also
with the CiMLoop system area, cim_area.py); otherwise the method has no design for that benchmark.

  python src/final_validation.py
  python src/final_validation.py --datasets ucihar --areas 1 --losses 0.05 --methods hyperopt
Output: results/final_validation.csv (resumable: one row per benchmark and method).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import hdc
import params
from cim_area import cim_area_mm2
from evaluator import KEYS
from references import reference_path

METHODS = ("hyperopt", "microhd", "csbo", "microhd_e")


def rd(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def truthy(x):
    return str(x).lower() == "true"


def final_design(bdir, area, classes):
    summ = rd(bdir / "summary.csv")[0]
    own = tuple(int(float(summ[k])) for k in KEYS)
    ok = (
        truthy(summ["noisy_constraint_met"])
        and truthy(summ["area_constraint_met"])
        and cim_area_mm2(*own, classes) <= area + 1e-9
    )
    return (own, "own") if ok else (None, "none")


class Validator:
    def __init__(self, dataset, trials, split_seed=42):
        self.trials = trials
        self.x, self.y, self.xt, self.yt, self.tr, self.va = hdc.load_split(dataset, split_seed)
        self.classes = params.CLASSES[dataset]
        self.cache = {}

    def evaluate(self, design):
        if design in self.cache:
            return self.cache[design]
        D, ob, CB, db, QB = design
        mq = hdc.quantized(hdc.train(self.x[self.tr], self.y[self.tr], D, CB, QB, self.classes), CB)
        inp_va = hdc.make_inputs(self.x[self.va], D, QB, db)
        inp_te = hdc.make_inputs(self.xt, D, QB, db)
        scale = hdc.adc_scale(mq, hdc.make_inputs(self.x[self.tr][hdc.calibration_indices(len(self.tr))], D, QB, db))
        out, va_n, te_n = {}, [], []
        for t in range(self.trials):
            w = hdc.rram_noise(mq, hdc.noise_rng(t))
            va_n.append(hdc.accuracy_hw(w, inp_va, self.y[self.va], ob, scale))
            if t == 0:
                out["adc_saturation"] = hdc.LAST_SATURATION[0]
            te_n.append(hdc.accuracy_hw(w, inp_te, self.yt, ob, scale))
        for tag, a in (("val", np.asarray(va_n)), ("test", np.asarray(te_n))):
            out.update(
                {
                    f"{tag}_noisy_mean": float(a.mean()),
                    f"{tag}_noisy_std": float(a.std()),
                    f"{tag}_noisy_min": float(a.min()),
                    f"{tag}_noisy_p5": float(np.percentile(a, 5)),
                }
            )
        self.cache[design] = out
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--datasets", nargs="+", default=list(params.DATASETS))
    ap.add_argument("--areas", nargs="+", type=params.area_value, default=list(params.AREAS))
    ap.add_argument("--losses", nargs="+", type=float, default=list(params.LOSSES))
    ap.add_argument("--out", default=str(params.RESULTS / f"final_validation{params.RESULTS_SUFFIX}.csv"))
    a = ap.parse_args()

    out_path = Path(a.out)
    rows_out = rd(out_path) if out_path.exists() else []
    done = {(r["dataset"], r["area_limit_mm2"], r["loss"], r["method"]) for r in rows_out}
    search = params.RESULTS / ("search" + params.RESULTS_SUFFIX)
    for ds in a.datasets:
        val = Validator(ds, params.NOISE_TRIALS)
        for area in a.areas:
            ref = json.loads(reference_path(ds, area).read_text())
            for loss in a.losses:
                for m in a.methods:
                    bdir = search / ds / f"area{area}" / f"loss{int(round(loss * 1000)):03d}" / m
                    if (ds, str(area), str(loss), m) in done or not (bdir / "summary.csv").exists():
                        continue
                    design, source = final_design(bdir, area, val.classes)
                    row = {
                        "dataset": ds,
                        "area_limit_mm2": area,
                        "loss": loss,
                        "method": m,
                        "seed": params.SEED,
                        "source": source,
                        "ref_noisy_worst": ref["reference_noisy_worst"],
                        "noisy_min": ref["reference_noisy_worst"] - loss,
                    }
                    if design is not None:
                        t0 = time.time()
                        row.update({k: int(v) for k, v in zip(KEYS, design)})
                        row.update(val.evaluate(design))
                        row["wall_s"] = round(time.time() - t0, 1)
                    rows_out.append(row)
                    fields = []
                    for r in rows_out:
                        fields += [k for k in r if k not in fields]
                    with open(out_path, "w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=fields)
                        w.writeheader()
                        w.writerows(rows_out)
                    print(ds, area, loss, m, source, design, flush=True)


if __name__ == "__main__":
    main()
