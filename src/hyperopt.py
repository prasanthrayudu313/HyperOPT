"""HyperOPT Stage 2: greedy energy-opportunity search with binary search, then neighbour refinement.

Search loop (over D, o_b, C_B, Q_B; d_b is always the cheapest legal value for the other four):
  1. For every parameter, the largest energy saving any smaller value could give (Stage 1 numbers, no training).
  2. Take the parameter with the largest saving and binary-search its values; every probe is trained and checked
     with the worst of the 20 noisy inferences.
  3. Accept the lowest-energy design that passes; if the start fails, accept a design only if it gets closer to
     the accuracy limit. Repeat until no parameter can move.
Refinement then tries the cheaper neighbours of the winner (one grid step down in one parameter, optionally one
step up in another), cheapest first, skipping designs that are dominated by one that already failed.
"""

import time
from types import SimpleNamespace

from evaluator import Evaluator, config_key, finish, load_grid, load_stage1, out_dir, write_csv

SEARCH_PARAMS = ["D", "ob", "CB", "QB"]


def short_config(c):
    return f"D={c['D']} ob={c['ob']} CB={c['CB']} db={c['db']} QB={c['QB']}"


class Stage1Space:
    """Designs that survived Stage 1, indexed for the search."""

    def __init__(self, rows):
        self.rows = rows
        self.by_key = {config_key(row): row for row in rows}
        self.values = {p: sorted({int(row[p]) for row in rows}) for p in SEARCH_PARAMS}

    def cheapest_db(self, D, ob, CB, QB):
        candidates = [
            row
            for row in self.rows
            if int(row["D"]) == int(D)
            and int(row["ob"]) == int(ob)
            and int(row["CB"]) == int(CB)
            and int(row["QB"]) == int(QB)
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda row: (float(row["E_proxy_pJ"]), float(row["latency_ns"])))

    def make_candidate(self, current, parameter, value):
        """Change one parameter; d_b is chosen automatically."""
        trial = dict(current)
        trial[parameter] = int(value)
        row = self.cheapest_db(D=trial["D"], ob=trial["ob"], CB=trial["CB"], QB=trial["QB"])
        return None if row is None else dict(row)

    def legal_values(self, current, parameter):
        return sorted(
            {int(v) for v in self.values[parameter] if self.make_candidate(current, parameter, v) is not None}
        )

    def reducible_values(self, current, parameter):
        return [v for v in self.legal_values(current, parameter) if v <= int(current[parameter])]


def record_evaluation(result, status_rows, status_file):
    if all(config_key(r) != config_key(result) for r in status_rows):
        status_rows.append(result)
    write_csv(status_file, status_rows)


def is_pass(result):
    return result["label"] == "PASS"


def accuracy_deficit(result, limits):
    """Distance to the accuracy limit (0 when met): worst noisy accuracy, or clean accuracy in the no-noise ablation."""
    if result.get("noise_evaluated", False):
        worst = result.get("worst_noisy_accuracy")
        worst = float(result["noisy_accuracy"]) if worst in (None, "") else float(worst)
        return max(0.0, limits.noisy_min - worst)
    return max(0.0, limits.clean_min - float(result["clean_accuracy"]))


def better_accuracy_result(a, b, limits):
    """PASS beats FAIL; two PASSes: lower energy; two FAILs: smaller deficit, then higher mean noisy accuracy,
    then lower energy."""
    if a is None:
        return False
    if b is None:
        return True
    a_pass, b_pass = is_pass(a), is_pass(b)
    if a_pass != b_pass:
        return a_pass
    if a_pass:
        return float(a["E_proxy_pJ"]) < float(b["E_proxy_pJ"])
    a_deficit, b_deficit = accuracy_deficit(a, limits), accuracy_deficit(b, limits)
    if abs(a_deficit - b_deficit) > 1e-12:
        return a_deficit < b_deficit
    if a.get("noise_evaluated", False) and b.get("noise_evaluated", False):
        a_noisy, b_noisy = float(a["noisy_accuracy"]), float(b["noisy_accuracy"])
        if a_noisy != b_noisy:
            return a_noisy > b_noisy
    return float(a["E_proxy_pJ"]) < float(b["E_proxy_pJ"])


def greedy_opportunity(space, current, parameter):
    """Largest energy saving a smaller value of this parameter could give (no training)."""
    current_value = int(current[parameter])
    lower = [v for v in space.reducible_values(current, parameter) if v < current_value]
    possible = [c for c in (space.make_candidate(current, parameter, v) for v in lower) if c is not None]
    if not possible:
        return None
    cheapest = min(possible, key=lambda row: float(row["E_proxy_pJ"]))
    saving = float(current["E_proxy_pJ"]) - float(cheapest["E_proxy_pJ"])
    if saving <= 1e-12:
        return None
    return {"parameter": parameter, "saving_pJ": saving, "saving_fraction": saving / float(current["E_proxy_pJ"])}


def binary_search_parameter(space, current, current_result, parameter, ctx):
    """Binary search over the smaller values of one parameter.
    Current design passes: PASS -> try smaller values, FAIL -> larger values.
    Current design fails:  a probe that improves the accuracy -> smaller values, otherwise larger values.
    Returns the lowest-energy PASS found, else the most accurate probe, and whether a PASS was found."""
    values = space.reducible_values(current, parameter)
    current_value = int(current[parameter])
    if current_value not in values:
        values = sorted(values + [current_value])
    if len(values) <= 1:
        return dict(current), dict(current_result), is_pass(current_result)
    print(f"\nbinary search on {parameter}, values {values}")

    lo, hi = 0, values.index(current_value)
    best_pass_config = best_pass_result = None
    best_accuracy_config, best_accuracy_result = dict(current), dict(current_result)
    if is_pass(current_result):
        best_pass_config, best_pass_result = dict(current), dict(current_result)
    tested = set()
    while lo <= hi:
        mid = (lo + hi) // 2
        value = values[mid]
        if value in tested:
            break
        tested.add(value)
        candidate = space.make_candidate(current, parameter, value)
        if candidate is None:
            lo = mid + 1
            continue
        if config_key(candidate) == config_key(current):
            result = dict(current_result)
        else:
            result = ctx.evaluate(candidate)
            record_evaluation(result, ctx.status_rows, ctx.status_file)
        if better_accuracy_result(result, best_accuracy_result, ctx.limits):
            best_accuracy_config, best_accuracy_result = dict(candidate), dict(result)
        if is_pass(result):
            if best_pass_result is None or float(candidate["E_proxy_pJ"]) < float(best_pass_config["E_proxy_pJ"]):
                best_pass_config, best_pass_result = dict(candidate), dict(result)
            hi = mid - 1
        elif is_pass(current_result) or not better_accuracy_result(result, current_result, ctx.limits):
            lo = mid + 1
        else:
            hi = mid - 1
    if best_pass_config is not None:
        return best_pass_config, best_pass_result, True
    return best_accuracy_config, best_accuracy_result, False


def log_step(ctx, iteration, mode, parameter, before, before_result, current, current_result):
    step = {
        "iteration": iteration,
        "mode": mode,
        "parameter": parameter,
        "old_D": before["D"],
        "old_ob": before["ob"],
        "old_CB": before["CB"],
        "old_db": before["db"],
        "old_QB": before["QB"],
        "old_energy_pJ": before["E_proxy_pJ"],
        "old_clean_accuracy": before_result["clean_accuracy"],
    }
    if mode == "FEASIBLE_ENERGY":
        step["old_noisy_accuracy"] = before_result["noisy_accuracy"]
    else:
        step["old_deficit"] = accuracy_deficit(before_result, ctx.limits)
    step.update(
        {
            "new_D": current["D"],
            "new_ob": current["ob"],
            "new_CB": current["CB"],
            "new_db": current["db"],
            "new_QB": current["QB"],
            "new_energy_pJ": current["E_proxy_pJ"],
            "new_clean_accuracy": current_result["clean_accuracy"],
        }
    )
    if mode == "BEST_EFFORT_RECOVERY":
        step["new_deficit"] = accuracy_deficit(current_result, ctx.limits)
    else:
        step["new_noisy_accuracy"] = current_result["noisy_accuracy"]
        if mode == "FEASIBLE_ENERGY":
            step["saving_pJ"] = float(before["E_proxy_pJ"]) - float(current["E_proxy_pJ"])
        else:
            step["new_deficit"] = 0.0
    ctx.steps.append(step)
    write_csv(ctx.steps_file, ctx.steps)
    print(f"accepted ({mode}, {parameter}): {short_config(before)} -> {short_config(current)}")


def greedy_iteration(space, current, current_result, ctx, iteration):
    """One accepted move. Parameters are tried in order of energy opportunity until one can move."""
    opportunities = [o for o in (greedy_opportunity(space, current, p) for p in SEARCH_PARAMS) if o is not None]
    if not opportunities:
        return current, current_result, False
    opportunities.sort(key=lambda item: item["saving_pJ"], reverse=True)
    print("energy opportunities: " + ", ".join(f"{o['parameter']} {o['saving_pJ']:.4f} pJ" for o in opportunities))
    for opportunity in opportunities:
        parameter = opportunity["parameter"]
        before, before_result = dict(current), dict(current_result)
        candidate, candidate_result, pass_found = binary_search_parameter(
            space, current, current_result, parameter, ctx
        )
        if is_pass(current_result):
            if pass_found and float(candidate["E_proxy_pJ"]) < float(current["E_proxy_pJ"]) - 1e-12:
                log_step(
                    ctx, iteration, "FEASIBLE_ENERGY", parameter, before, before_result, candidate, candidate_result
                )
                return dict(candidate), dict(candidate_result), True
            continue
        if pass_found:
            log_step(
                ctx, iteration, "RECOVERY_TO_FEASIBLE", parameter, before, before_result, candidate, candidate_result
            )
            return dict(candidate), dict(candidate_result), True
        old_deficit = accuracy_deficit(current_result, ctx.limits)
        new_deficit = accuracy_deficit(candidate_result, ctx.limits)
        if better_accuracy_result(candidate_result, current_result, ctx.limits) and new_deficit < old_deficit - 1e-12:
            log_step(
                ctx, iteration, "BEST_EFFORT_RECOVERY", parameter, before, before_result, candidate, candidate_result
            )
            return dict(candidate), dict(candidate_result), True
    return current, current_result, False


def greedy_search(rows, evaluator, output_dir):
    """Greedy + binary search from the reference design. Returns every evaluated design."""
    space = Stage1Space(rows)
    start = space.by_key.get(evaluator.reference_key)
    if start is None:
        raise RuntimeError("the reference design is not in the Stage 1 list")
    ctx = SimpleNamespace(
        evaluate=evaluator.run,
        limits=evaluator,
        status_rows=[],
        steps=[],
        status_file=output_dir / "status.csv",
        steps_file=output_dir / "steps.csv",
    )
    current = dict(start)
    print(f"start: {short_config(current)}, {current['E_proxy_pJ']:.4f} pJ, {current['A_guarded_mm2']:.4f} mm2")
    current_result = evaluator.run(current)
    record_evaluation(current_result, ctx.status_rows, ctx.status_file)
    visited, iteration = set(), 0
    while True:
        iteration += 1
        state = config_key(current)
        if state in visited:
            break
        visited.add(state)
        print(
            f"\niteration {iteration}: {short_config(current)}, {current['E_proxy_pJ']:.4f} pJ, {current_result['label']}"
        )
        current, current_result, moved = greedy_iteration(space, current, current_result, ctx, iteration)
        if not moved:
            break
    return ctx.status_rows


PARAMS4 = ("D", "ob", "CB", "QB")


def refine_winner(results, rows, ev, extra, dominance=PARAMS4):
    """Trains up to `extra` cheaper neighbours of the winner; the first one that passes becomes the winner and the
    refinement continues around it. A neighbour is skipped if a failed design is at least as large in every
    parameter of `dominance`."""
    grids = {p: sorted({r[p] for r in rows}) for p in PARAMS4}
    cheapest = {}
    for r in sorted(rows, key=lambda r: (r["E_proxy_pJ"], r["proxy_rank"])):
        cheapest.setdefault(tuple(r[p] for p in PARAMS4), r)  # cheapest d_b for each (D, o_b, C_B, Q_B)
    tried = {config_key(r) for r in results}
    failed = [r for r in results if not r["passed"]]
    feasible = [r for r in results if r["passed"]]
    if not feasible or extra <= 0:
        return 0
    win = min(feasible, key=lambda r: r["E_proxy_pJ"])

    def shift(point, p, d):
        i = grids[p].index(point[p]) + d
        return grids[p][i] if 0 <= i < len(grids[p]) else None

    used, improved = 0, True
    while used < extra and improved:
        improved = False
        base = {p: win[p] for p in PARAMS4}
        cands = {}
        for down in PARAMS4:
            lo = shift(base, down, -1)
            if lo is None:
                continue
            for up in (None,) + tuple(p for p in PARAMS4 if p != down):
                point = dict(base, **{down: lo})
                if up is not None:
                    hi = shift(base, up, +1)
                    if hi is None:
                        continue
                    point[up] = hi
                row = cheapest.get(tuple(point[p] for p in PARAMS4))
                if row is not None and row["E_proxy_pJ"] < win["E_proxy_pJ"] - 1e-9:
                    cands[config_key(row)] = row
        ordered = sorted(
            (r for k, r in cands.items() if k not in tried), key=lambda r: (r["E_proxy_pJ"], r["proxy_rank"])
        )
        for row in ordered:
            if used >= extra:
                break
            if any(all(row[p] <= f[p] for p in dominance) for f in failed):
                continue
            res = ev.run(row)
            res["refine"] = True
            res["iteration"] = len(results) + 1
            results.append(res)
            tried.add(config_key(row))
            used += 1
            if res["passed"]:
                win, improved = res, True
                break
            failed.append(res)
    return used


def unpruned_rows(dataset, area):
    """Ablation without Stage 1 pruning: every design with d_b <= Q_B, ranked by energy."""
    grid = [r for r in load_grid(dataset, area) if r["db"] <= r["QB"]]
    for i, r in enumerate(sorted(grid, key=lambda r: (r["E_proxy_pJ"], r["QB"], r["db"])), start=1):
        r["proxy_rank"] = i
        r["throughput_inf_per_s"] = 1e9 / r["latency_ns"] if r["latency_ns"] else 0.0
    return grid


def run_hyperopt(dataset, area, loss, trials, refine_extra=8, variant=""):
    """variant (ablations): 'noprune' no area pruning, 'nonoise' clean accuracy only, 'noshare' one training per
    design, 'norefine' greedy search only."""
    name = "hyperopt" + (f"_{variant}" if variant else "")
    if variant == "norefine":
        refine_extra = 0
    t_prune = time.perf_counter()
    rows = unpruned_rows(dataset, area) if variant == "noprune" else load_stage1(dataset, area)
    hw_rows = {config_key(r): r for r in rows}
    t_prune = time.perf_counter() - t_prune
    ev = Evaluator(
        dataset,
        area,
        loss,
        trials,
        reuse_models=(variant != "noshare"),
        need_clean=False,
        noise_off=(variant == "nonoise"),
    )
    start = time.perf_counter() - t_prune  # the pruning step counts as search time
    results = greedy_search(rows, ev, out_dir(dataset, area, loss, name))
    for i, r in enumerate(results, start=1):
        r.setdefault("iteration", i)
    # accuracy under noise is not monotone in the query and DAC bits, so a failure only rules out smaller D, o_b, C_B
    added = refine_winner(results, rows, ev, refine_extra, dominance=("D", "ob", "CB"))
    runtime = time.perf_counter() - start
    print(
        f"[{name}] greedy evaluations: {len(results) - added}, refinement evaluations: {added}, trainings: {ev.trainings}"
    )
    return finish(results, name, dataset, area, loss, runtime, hw_rows)
