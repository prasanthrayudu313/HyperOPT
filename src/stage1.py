"""Stage 1: energy and area of every design in closed form, area pruning, energy ranking. No training, no CiMLoop run.

The constants come from one CiMLoop characterization of the macro components (stage1_components.json, made by
cimloop_components.py and make_stage1_components.py). Per pass, a tile with r active rows and c active columns costs
    E_pass = c * eps_adc(o_b) + r * eps_row(d_b) + r * c * eps_cell(d_b)
and a design costs  E = N_passes * sum over tiles E_pass,  A = 1.1 * (N_macro * A_macro(o_b) + A_digital).

  python src/stage1.py                      all datasets and area limits
  python src/stage1.py --dataset ucihar

Output: results/stage1/<dataset>/area<A>/all_designs.csv (5,760 rows) and feasible_designs.csv (energy-ranked).
"""

import argparse
import csv
import itertools
import json
import math
import time

import params

COMP = json.loads((params.ROOT / "stage1_components.json").read_text(encoding="utf-8"))
KEYS = ("D", "ob", "CB", "db", "QB")


def table_dir(dataset, area):
    return params.RESULTS / "stage1" / dataset / f"area{area}"


def global_digital_area(D, QB, ob, C, dimension_tiles):
    """Digital area outside the macros: query buffer, class accumulators, winner-take-all and control."""
    b_acc = math.ceil(math.log2(dimension_tiles * (2**ob - 1) + 1))
    A_qbuf = D * QB * params.A_QBUF_PER_BIT_MM2
    A_acc = C * b_acc * params.A_FF_PER_BIT_MM2
    return {
        "b_acc": b_acc,
        "A_qbuf_mm2": A_qbuf,
        "A_acc_mm2": A_acc,
        "A_global_mm2": A_qbuf + A_acc + params.A_WTA_CTRL_MM2,
    }


def n_macros(D, CB, C):
    s_c = math.ceil(CB / params.B_CELL)
    return math.ceil(D / params.R) * math.ceil(params.RHO_C * C * s_c / params.K), params.RHO_C * C * s_c


def tiles(D, n_col):
    """(rows, columns, count) of every distinct tile: full 128-row tiles and one partial tile"""
    R, K = int(params.R), int(params.K)
    fr, pr = divmod(int(D), R)
    col_tiles = ([(K, n_col // K)] if n_col // K else []) + ([(n_col % K, 1)] if n_col % K else [])
    row_tiles = ([(R, fr)] if fr else []) + ([(pr, 1)] if pr else [])
    return [(r, c, nr * nc) for r, nr in row_tiles for c, nc in col_tiles]


def energy_pJ(D, ob, CB, db, QB, C):
    _, n_col = n_macros(D, CB, C)
    db = min(db, QB)  # a DAC wider than the query applies only Q_B bits per pass
    ns = math.ceil(QB / db)
    e = COMP["eps_adc_pJ"][str(ob)]
    row, cell = COMP["eps_row_pJ"][str(db)], COMP["eps_cell_pJ"][str(db)]
    return ns * sum(count * (c * e + r * row + r * c * cell) for r, c, count in tiles(D, n_col))


def area_mm2(D, ob, CB, db, QB, C):
    nm, _ = n_macros(D, CB, C)
    a_macro = COMP["A_cell_mm2"] + COMP["A_row_mm2"] + COMP["A_col_mm2"] + COMP["A_adc_mm2"][str(ob)]
    a_glob = global_digital_area(D=D, QB=QB, ob=ob, C=C, dimension_tiles=math.ceil(D / params.R))["A_global_mm2"]
    return params.HW_BUFFER * (nm * a_macro + a_glob), nm * a_macro, a_glob


def design_row(D, ob, CB, db, QB, C, area):
    e = energy_pJ(D, ob, CB, db, QB, C)
    a, a_mac, a_glob = area_mm2(D, ob, CB, db, QB, C)
    nm, _ = n_macros(D, CB, C)
    ns = math.ceil(QB / db)
    reasons = (["AREA"] if a > area + 1e-12 else []) + (["DOMINATED_DAC_WIDTH"] if db > QB else [])
    return {
        "proxy_rank": "",
        "D": D,
        "ob": ob,
        "CB": CB,
        "db": db,
        "QB": QB,
        "N_macro": nm,
        "temporal_passes": ns,
        "E_proxy_pJ": e,
        "E_macro_pJ": e / (nm * ns),
        "A_macro_mm2": a_mac / nm,
        "A_adc_mm2": COMP["A_adc_mm2"][str(ob)],
        "system_macro_area_mm2": a_mac,
        "A_global_mm2": a_glob,
        "A_raw_mm2": a / params.HW_BUFFER,
        "A_guarded_mm2": a,
        "latency_ns": ns * 100.0,
        "throughput_inf_per_s": 1.0 / (ns * 1e-7),
        "prune_reason": "|".join(reasons) if reasons else "none",
        "feasible_stage1": not reasons,
        "area_limit_mm2": area,
    }


def build(dataset, area, order):
    """Writes both tables. `order` lists the designs; designs that miss the limit keep this order in all_designs.csv."""
    C = params.CLASSES[dataset]
    rows = [design_row(*k, C, area) for k in order]
    feas = sorted(
        (r for r in rows if r["feasible_stage1"]),
        key=lambda r: (r["E_proxy_pJ"], r["A_guarded_mm2"], r["D"], r["ob"], r["CB"], r["db"], r["QB"]),
    )
    for i, r in enumerate(feas, start=1):
        r["proxy_rank"] = i
    out = table_dir(dataset, area)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("all_designs.csv", feas + [r for r in rows if not r["feasible_stage1"]]),
        ("feasible_designs.csv", feas),
    ):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(data)
    return [tuple(r[k] for k in KEYS) for r in feas + [r for r in rows if not r["feasible_stage1"]]], len(feas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=params.DATASETS)
    a = ap.parse_args()
    grid = list(itertools.product(params.D_GRID, params.OB_GRID, params.CB_GRID, params.DB_GRID, params.QB_GRID))
    for ds in [a.dataset] if a.dataset else params.DATASETS:
        t = time.perf_counter()
        order_1mm2, _ = build(ds, 1, grid)
        for area in params.ALL_AREAS:
            # the tight limits list their infeasible designs in the order of the 1 mm^2 table, as in the saved runs
            # (the order matters for CSBO, which draws its first designs by row index)
            order = order_1mm2 if area in params.TIGHT_AREAS else grid
            _, n = build(ds, area, order)
            print(f"{ds} {area} mm2: {n} of {len(grid)} designs fit")
        print(f"{ds}: {time.perf_counter() - t:.2f} s")


if __name__ == "__main__":
    main()
