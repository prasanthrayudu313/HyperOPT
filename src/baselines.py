"""Baselines, re-implemented under the same evaluator and design grid as HyperOPT.

microhd    MicroHD (Ponzina and Rosing, tinyML 2024): binary search on D, C_B, Q_B, greedy choice of the parameter
           with the largest memory saving D * (F * Q_B + C * C_B), clean accuracy as its accuracy control.
           o_b and d_b stay at the reference design.
microhd_e  my extension of MicroHD: the same loop over all five parameters with the analytical energy as the
           objective (not part of the MicroHD paper).
csbo       CSBO (Yang et al., IEEE ESL 2026): constrained multi-objective Bayesian optimization, one Gaussian process
           per objective (accuracy, energy, delay, area), Monte Carlo expected hypervolume improvement times the
           probability of meeting the scheduled thresholds, 10 random + 40 BO evaluations. One noisy inference per
           design is its accuracy metric, as the CSBO paper evaluates ReRAM non-idealities.
The baselines see the full grid with its analytical energy, delay and area. The 20-trial noise check is still run
on every evaluated design for scoring; its time is not counted in their search time.
"""

import time
import warnings

import numpy as np
from scipy.special import ndtr

import params
from evaluator import KEYS, Evaluator, config_key, finish, load_grid, memory_bits


def run_microhd(dataset, area, loss, trials):
    grid = load_grid(dataset, area)
    table = {config_key(r): r for r in grid}
    ref = Evaluator(dataset, area, loss, trials)
    ref_ob, ref_db = ref.reference_key[1], ref.reference_key[3]
    levels = {"D": sorted(params.D_GRID), "CB": sorted(params.CB_GRID), "QB": sorted(params.QB_GRID)}

    def design(idx):
        d = {h: levels[h][i] for h, i in idx.items()}
        return table[(d["D"], ref_ob, d["CB"], min(ref_db, d["QB"]), d["QB"])]

    ev, results = ref, []

    def evaluate(idx):
        res = dict(ev.run(design(idx)))
        res["E_hw_pJ"] = res["E_proxy_pJ"]
        res["E_proxy_pJ"] = memory_bits(res, dataset)  # MicroHD's objective is memory
        res["passed"] = bool(res["clean_ok"])  # MicroHD's accuracy control is clean accuracy only
        res["label"] = "PASS" if res["passed"] else "FAIL"
        res["iteration"] = len(results) + 1
        results.append(res)
        return res["passed"]

    lo = {h: 0 for h in levels}
    hi = {h: len(v) - 1 for h, v in levels.items()}
    cur = dict(hi)  # start from the largest value of every parameter
    start = time.perf_counter()
    evaluate(cur)
    while True:
        targets = []
        for h in levels:
            if lo[h] < hi[h]:
                mid = (lo[h] + hi[h]) // 2
                targets.append(
                    (memory_bits(design(cur), dataset) - memory_bits(design({**cur, h: mid}), dataset), h, mid)
                )
        if not targets:
            break
        _, h, mid = max(targets, key=lambda t: t[0])  # largest memory saving
        if evaluate({**cur, h: mid}):
            cur[h] = hi[h] = mid
        else:
            lo[h] = mid + 1
    runtime = time.perf_counter() - start - sum(r["mc_runtime_s"] for r in results)
    return finish(results, "microhd", dataset, area, loss, runtime, table)


def run_microhd_e(dataset, area, loss, trials):
    grid = load_grid(dataset, area)
    table = {config_key(r): r for r in grid}
    levels = {
        "D": sorted(params.D_GRID),
        "ob": sorted(params.OB_GRID),
        "CB": sorted(params.CB_GRID),
        "db": sorted(params.DB_GRID),
        "QB": sorted(params.QB_GRID),
    }

    def design(idx):
        d = {h: levels[h][i] for h, i in idx.items()}
        return table[
            (d["D"], d["ob"], d["CB"], min(d["db"], d["QB"]), d["QB"])
        ]  # a DAC wider than the query adds nothing

    ev, results = Evaluator(dataset, area, loss, trials), []

    def evaluate(idx):
        res = dict(ev.run(design(idx)))
        res["E_hw_pJ"] = res["E_proxy_pJ"]
        res["passed"] = bool(res["clean_ok"])
        res["label"] = "PASS" if res["passed"] else "FAIL"
        res["iteration"] = len(results) + 1
        results.append(res)
        return res["passed"]

    lo = {h: 0 for h in levels}
    hi = {h: len(v) - 1 for h, v in levels.items()}
    cur = dict(hi)
    start = time.perf_counter()
    evaluate(cur)
    while True:
        targets = []
        for h in levels:
            if lo[h] < hi[h]:
                mid = (lo[h] + hi[h]) // 2
                gain = float(design(cur)["E_proxy_pJ"]) - float(design({**cur, h: mid})["E_proxy_pJ"])
                if gain > 1e-12:  # a smaller d_b can need more DAC passes: only energy-saving moves count
                    targets.append((gain, h, mid))
        if not targets:
            break
        _, h, mid = max(targets, key=lambda t: t[0])
        if evaluate({**cur, h: mid}):
            cur[h] = hi[h] = mid
        else:
            lo[h] = mid + 1
    runtime = time.perf_counter() - start - sum(r["mc_runtime_s"] for r in results)
    return finish(results, "microhd_e", dataset, area, loss, runtime, table)


def encode_population(rows):
    """Grid index of every parameter, scaled to [0, 1]."""
    grids = {"D": params.D_GRID, "ob": params.OB_GRID, "CB": params.CB_GRID, "db": params.DB_GRID, "QB": params.QB_GRID}
    return np.asarray(
        [[list(grids[k]).index(int(row[k])) / max(len(grids[k]) - 1, 1) for k in KEYS] for row in rows], dtype=float
    )


def fit_gp(x, y):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(x.shape[1]), nu=2.5) + WhiteKernel(1e-5)
    model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=42, n_restarts_optimizer=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x, y)
    return model


def run_csbo(
    dataset,
    area,
    loss,
    trials,
    budget=50,
    seed=42,
    relax=0.05,
    init=10,
    sched_frac=0.75,
    area_relax=1.0,
    samples=8,
    mc_points=3000,
):
    """relax: initial accuracy threshold T0 = T - relax. area_relax: initial area limit (1 + area_relax) x target.
    sched_frac: fraction of the BO iterations over which both thresholds tighten linearly (30 of 40)."""
    rows = load_grid(dataset, area)
    table = {config_key(r): r for r in rows}
    ev = Evaluator(dataset, area, loss, trials, need_clean=False)

    X = encode_population(rows)
    E = np.asarray([r["E_proxy_pJ"] for r in rows], dtype=float)
    A = np.asarray([r["A_guarded_mm2"] for r in rows], dtype=float)

    def goodness(v):  # energy, delay, area: minimized -> score in [0, 1] on a log scale
        lv = np.log(np.asarray(v, dtype=float))
        return 1.0 - (lv - lv.min()) / (lv.max() - lv.min())

    G = np.c_[goodness(E), goodness([r["latency_ns"] for r in rows]), goodness(A)]
    g_area_of = lambda a: 1.0 - (np.log(a) - np.log(A).min()) / (np.log(A).max() - np.log(A).min())

    n = len(rows)
    rng = np.random.default_rng(seed)
    budget = min(budget, n)
    init = min(init, budget)
    n_bo = budget - init
    n_sched = max(1, int(round(sched_frac * n_bo)))
    acc_anchor = ev.noisy_ref
    acc_ref = acc_anchor - loss - relax - 0.2  # hypervolume reference point on the accuracy axis

    def thresholds(i):
        # CSBO eq. (6): H(i) = T0 + i / I_sched * (T - T0), fixed at T afterwards
        frac = min(i / n_sched, 1.0)
        return acc_anchor - (loss + relax * (1.0 - frac)), area * (1.0 + area_relax * (1.0 - frac))

    evaluated, results = {}, []

    def evaluate_idx(idx):
        res = dict(ev.run(rows[idx]))
        res["passed"] = bool(res["noisy_first"] + 1e-12 >= res["noisy_min"] and res["area_ok"])
        res["label"] = "PASS" if res["passed"] else "FAIL"
        res["iteration"] = len(results) + 1
        evaluated[idx] = res
        results.append(res)

    def pareto(P):  # maximization
        keep = [
            i
            for i in range(len(P))
            if not any(np.all(P[j] >= P[i]) and np.any(P[j] > P[i]) for j in range(len(P)) if j != i)
        ]
        return P[keep]

    start = time.perf_counter()
    for idx in rng.choice(n, size=init, replace=False):
        evaluate_idx(int(idx))

    for i in range(n_bo):
        tc, ta = thresholds(i)
        observed = np.asarray(sorted(evaluated), dtype=int)
        remaining = np.asarray([j for j in range(n) if j not in evaluated], dtype=int)
        if len(remaining) == 0:
            break
        acc_y = np.asarray([evaluated[j]["noisy_first"] for j in observed])
        post = [
            fit_gp(X[observed], y).predict(X[remaining], return_std=True)
            for y in (acc_y, G[observed, 0], G[observed, 1], G[observed, 2])
        ]
        mu = np.stack([p[0] for p in post], axis=1)
        sd = np.maximum(np.stack([p[1] for p in post], axis=1), 1e-9)
        p_feasible = ndtr((mu[:, 0] - tc) / sd[:, 0]) * ndtr((mu[:, 3] - g_area_of(ta)) / sd[:, 3])

        feas = [j for j in observed if evaluated[j]["noisy_first"] >= tc - 1e-12 and A[j] <= ta + 1e-12]
        front = pareto(np.asarray([[evaluated[j]["noisy_first"], *G[j]] for j in feas])) if feas else None

        pool = np.arange(len(remaining))
        if i < n_sched and len(observed) >= 3:
            # CSBO's linear accuracy model keeps a high-accuracy subset before the acquisition is maximized
            Xl = np.c_[X[observed], np.ones(len(observed))]
            w_lin, *_ = np.linalg.lstsq(Xl, acc_y, rcond=None)
            predicted = np.c_[X[remaining], np.ones(len(remaining))] @ w_lin
            pool = np.argsort(-predicted)[: max(30, int(np.ceil(0.25 * len(remaining))))]

        # Monte Carlo expected hypervolume improvement over the feasible Pareto front
        lo_box, hi_box = np.array([acc_ref, 0.0, 0.0, 0.0]), np.ones(4)
        Q = lo_box + rng.random((mc_points, 4)) * (hi_box - lo_box)
        free = (
            np.ones(mc_points, dtype=bool)
            if front is None
            else ~np.any(np.all(front[None, :, :] >= Q[:, None, :], axis=2), axis=1)
        )
        hvi = np.zeros(len(pool))
        for _ in range(samples):
            y = mu[pool] + sd[pool] * rng.standard_normal((len(pool), 4))
            for c in range(0, len(pool), 200):
                dom = np.all(Q[None, :, :] <= y[c : c + 200, None, :], axis=2)
                hvi[c : c + 200] += (dom & free[None, :]).sum(axis=1) / mc_points
        score = p_feasible[pool] * (hvi / samples + 1e-9)
        evaluate_idx(int(remaining[pool[int(np.argmax(score))]]))

    mc = sum(r["mc_runtime_s"] for r in results)
    in_loop = sum(
        r["mc_runtime_s"] / max(r["mc_trials_executed"], 1) for r in results
    )  # one noisy inference per design
    runtime = time.perf_counter() - start - mc + in_loop
    return finish(results, "csbo", dataset, area, loss, runtime, table)
