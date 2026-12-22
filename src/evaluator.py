"""Design evaluation shared by HyperOPT and the baselines, and the result files of a search.

Every method trains and scores a design the same way: noise-free training on the training split, hardware-aware
validation accuracy, and up to 20 noisy copies of the model (common noise draws for all designs and methods).
"""

import csv
import json
import time

import numpy as np

import hdc
import params
from references import reference_path

KEYS = ("D", "ob", "CB", "db", "QB")


def config_key(row):
    return tuple(int(float(row[k])) for k in KEYS)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_stage1(dataset, area):
    """Designs that fit the area limit, ranked by energy (Stage 1 output)."""
    path = params.RESULTS / "stage1" / dataset / f"area{area}" / "feasible_designs.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"{path}: no design fits the area limit")
    for row in rows:
        for k in KEYS:
            row[k] = int(float(row[k]))
        for k in ("E_proxy_pJ", "A_guarded_mm2", "latency_ns", "throughput_inf_per_s"):
            row[k] = float(row[k])
        row["proxy_rank"] = int(float(row["proxy_rank"]))
    return [r for r in rows if r["A_guarded_mm2"] <= area + 1e-12]


def load_grid(dataset, area):
    """All 5,760 designs with their energy, area and latency (the baselines search this grid, not Stage 1's list)."""
    path = params.RESULTS / "stage1" / dataset / f"area{area}" / "all_designs.csv"
    with path.open(newline="") as f:
        grid = [
            {
                **{k: int(float(r[k])) for k in KEYS},
                "E_proxy_pJ": float(r["E_proxy_pJ"]),
                "A_guarded_mm2": float(r["A_guarded_mm2"]),
                "latency_ns": float(r["latency_ns"]),
            }
            for r in csv.DictReader(f)
        ]
    size = len(params.D_GRID) * len(params.OB_GRID) * len(params.CB_GRID) * len(params.DB_GRID) * len(params.QB_GRID)
    if len(grid) != size:
        raise RuntimeError(f"{path}: expected {size} designs, found {len(grid)}")
    return grid


def load_reference(dataset, area):
    path = reference_path(dataset, area)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run src/references.py --dataset {dataset} --area {area}")
    return json.loads(path.read_text())


def out_dir(dataset, area, loss, method):
    path = (
        params.RESULTS
        / ("search" + params.RESULTS_SUFFIX)
        / dataset
        / f"area{area}"
        / f"loss{int(round(loss * 1000)):03d}"
        / method
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def memory_bits(row, dataset):
    """MicroHD's memory objective: D * (F * Q_B + C * C_B)."""
    return float(row["D"]) * (params.FEATURES[dataset] * float(row["QB"]) + params.CLASSES[dataset] * float(row["CB"]))


def select_winner(results):
    """Lowest-energy design that met the constraints; if none did, the one closest to meeting them."""
    feasible = [r for r in results if r["passed"]]
    if feasible:
        return min(feasible, key=lambda r: r["E_proxy_pJ"]), "FEASIBLE_WINNER"
    winner = min(
        results,
        key=lambda r: (
            r["accuracy_deficit"],
            -(r["worst_noisy_accuracy"] if r.get("worst_noisy_accuracy") is not None else 0.0),
            r["E_proxy_pJ"],
        ),
    )
    return winner, "INFEASIBLE_BEST"


def finish(results, method, dataset, area, loss, runtime, hw_rows):
    """Writes status.csv (every evaluated design), summary.csv and winner.csv (or best_effort.csv)."""
    for r in results:
        r.setdefault("E_hw_pJ", hw_rows[config_key(r)]["E_proxy_pJ"])
        r.setdefault("acc_noise_ok", bool(r["passed"]))
        r.setdefault("area_ok", True)
        r.setdefault("feasible_all", bool(r["passed"]))
    winner, status = select_winner(results)
    winner = dict(winner)
    key = config_key(winner)
    hw = hw_rows[key]
    winner["E_hw_pJ"] = hw["E_proxy_pJ"]
    winner["A_hw_mm2"] = hw["A_guarded_mm2"]
    winner["method"] = method
    winner["stage2_status"] = status
    summary = {
        "dataset": dataset,
        "area_limit_mm2": area,
        "allowed_degradation": loss,
        "method": method,
        "status": status,
        "evaluations": len({config_key(r) for r in results}),
        "search_runtime_s": runtime,
        "D": winner["D"],
        "ob": winner["ob"],
        "CB": winner["CB"],
        "db": winner["db"],
        "QB": winner["QB"],
        "E_proxy_pJ": winner["E_hw_pJ"],
        "A_guarded_mm2": winner["A_hw_mm2"],
        "memory_bits": memory_bits(winner, dataset),
        "clean_accuracy": winner["clean_accuracy"],
        "worst_noisy_accuracy": winner["worst_noisy_accuracy"],
        "noisy_constraint_met": winner["acc_noise_ok"],
        "area_constraint_met": winner["A_hw_mm2"] <= area + 1e-12,
        "all_constraints_met": winner["feasible_all"],
    }
    d = out_dir(dataset, area, loss, method)
    write_csv(d / "status.csv", results)
    write_csv(d / "summary.csv", [summary])
    write_csv(d / ("winner.csv" if status == "FEASIBLE_WINNER" else "best_effort.csv"), [winner])
    print(
        f"\n{method} {dataset} area{area} loss{loss}: {status}, design {key}, energy {summary['E_proxy_pJ']:.4f} pJ, "
        f"area {summary['A_guarded_mm2']:.4f} mm2, worst noisy accuracy {summary['worst_noisy_accuracy']}, "
        f"{summary['evaluations']} evaluations, {runtime:.1f} s",
        flush=True,
    )
    return summary


class Evaluator:
    """Trains and scores any design of the grid against the reference limits of one benchmark.

    reuse_models: the trained model depends only on (D, C_B, Q_B), so designs that differ only in o_b or d_b can share
        one training (HyperOPT does; the baselines train every design).
    need_clean:   also compute the clean accuracy (MicroHD's accuracy control). HyperOPT and CSBO use the noisy accuracy.
    noise_off:    ablation that accepts designs on clean accuracy and area only.
    The noise Monte Carlo is timed separately (mc_runtime_s) because the baselines use it only for scoring."""

    def __init__(
        self, dataset, area, loss, noise_trials, split_seed=42, reuse_models=False, need_clean=True, noise_off=False
    ):
        self.dataset, self.area, self.loss = dataset, area, loss
        self.need_clean = need_clean or noise_off
        self.noise_off = noise_off
        self.noise_trials, self.split_seed = noise_trials, split_seed
        self.reuse_models = reuse_models
        ref = load_reference(dataset, area)
        if int(ref["mc_trials_executed"]) != noise_trials or int(ref["split_seed"]) != split_seed:
            raise ValueError("noise trials or split seed differ from the reference")
        self.reference_key = config_key(ref)
        self.clean_ref, self.noisy_ref = float(ref["reference_clean_accuracy"]), float(ref["reference_noisy_worst"])
        self.clean_min, self.noisy_min = self.clean_ref - loss, self.noisy_ref - loss
        self.x, self.y, _xt, _yt, self.tr, self.va = hdc.load_split(dataset, split_seed)
        self.classes = params.CLASSES[dataset]
        self.cache, self.models, self.trainings = {}, {}, 0
        self._inputs_key, self._inputs = None, None

    def _train(self, D, CB, QB):
        self.trainings += 1
        return hdc.quantized(hdc.train(self.x[self.tr], self.y[self.tr], D, CB, QB, self.classes), CB)

    def run(self, candidate):
        key = config_key(candidate)
        if key in self.cache:
            return dict(self.cache[key])
        D, ob, CB, db, QB = key
        print(f"\n[evaluate] {key}", flush=True)
        t0 = time.perf_counter()
        mkey = (D, CB, QB)
        if self.reuse_models and mkey in self.models:
            mq = self.models[mkey]
        else:
            mq = self._train(D, CB, QB)
            if self.reuse_models:
                self.models[mkey] = mq
        ikey = (D, QB, db)
        if self._inputs_key != ikey:
            self._inputs = (
                hdc.make_inputs(self.x[self.va], D, QB, db),
                hdc.make_inputs(self.x[self.tr][hdc.calibration_indices(len(self.tr))], D, QB, db),
            )
            self._inputs_key = ikey
        inp, inp_cal = self._inputs
        y_va = self.y[self.va]
        scale = hdc.adc_scale(mq, inp_cal)
        if self.need_clean:
            clean = hdc.accuracy_hw(mq, inp, y_va, ob, scale)
            saturation = hdc.LAST_SATURATION[0]
        else:
            clean, saturation = float("nan"), None
        t_train = time.perf_counter() - t0

        noisy = []
        if not self.noise_off:
            for trial in range(self.noise_trials):
                a = hdc.accuracy_hw(hdc.rram_noise(mq, hdc.noise_rng(trial)), inp, y_va, ob, scale)
                noisy.append(a)
                if a + 1e-12 < self.noisy_min:  # the worst case already misses the limit: stop
                    break
        worst = min(noisy) if noisy else None
        if saturation is None:
            saturation = hdc.LAST_SATURATION[0]

        clean_min, noisy_min = self.clean_min, self.noisy_min
        if self.noise_off:
            acc_noise_ok = bool(clean + 1e-12 >= clean_min)
        else:
            acc_noise_ok = bool(len(noisy) == self.noise_trials and worst is not None and worst + 1e-12 >= noisy_min)
        area_ok = bool(candidate["A_guarded_mm2"] <= self.area + 1e-12)
        mc_time = time.perf_counter() - t0 - t_train
        out = dict(candidate)
        out.update(
            {
                "dataset": self.dataset,
                "area_limit_mm2": self.area,
                "allowed_degradation": self.loss,
                "reference_clean_accuracy": self.clean_ref,
                "reference_noisy_worst": self.noisy_ref,
                "clean_min": clean_min,
                "noisy_min": noisy_min,
                "clean_accuracy": clean,
                "worst_noisy_accuracy": worst,
                "noisy_first": noisy[0] if noisy else None,
                "adc_saturation": saturation,
                "noisy_accuracy": float(np.mean(noisy)) if noisy else None,
                "noisy_std": float(np.std(noisy)) if noisy else None,
                "mc_trials_requested": self.noise_trials,
                "mc_trials_executed": len(noisy),
                "mc_early_stopped": bool(noisy and len(noisy) < self.noise_trials),
                "noise_evaluated": bool(noisy),
                "acc_noise_ok": acc_noise_ok,
                "area_ok": area_ok,
                "feasible_all": acc_noise_ok and area_ok,
                "passed": acc_noise_ok and area_ok,
                "label": "PASS" if acc_noise_ok and area_ok else "FAIL",
                "accuracy_deficit": (
                    max(0.0, clean_min - clean)
                    if self.noise_off
                    else (max(0.0, noisy_min - worst) if worst is not None else 0.0)
                )
                + max(0.0, candidate["A_guarded_mm2"] / self.area - 1.0),
                "clean_ok": bool(clean + 1e-12 >= clean_min) if self.need_clean else None,
                "evaluation_runtime_s": t_train,
                "mc_runtime_s": mc_time,
                "elapsed_s": t_train + mc_time,
                "total_candidate_runtime_s": t_train + mc_time,
                "monte_carlo_runtime_s": mc_time,
            }
        )
        self.cache[key] = dict(out)
        print(
            f"clean={clean:.6f} worst={worst} area={candidate['A_guarded_mm2']:.4f} "
            f"energy={candidate['E_proxy_pJ']:.4f} {out['label']}",
            flush=True,
        )
        return out
