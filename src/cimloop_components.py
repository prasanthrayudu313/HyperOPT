"""One-time CiMLoop characterization of the 128 x 128 macro components (run inside the CiMLoop container).

Records the per-component energy of one pass and the per-component area for a grid of ADC bits, DAC bits, weight bits
per cell and active rows and columns. make_stage1_components.py turns it into the Stage 1 constants.

  python3 src/cimloop_components.py --out components.json
"""

import argparse
import json
import time

import stage3_cimloop as s3

COMPS = ("adc", "row_drivers", "column_drivers", "cim_unit")


def run(ob, db, cb, rows, cols):
    m = s3.mapping(D=rows, CB=cb, db=db, QB=db, C=10)  # one pass: Q_B = d_b
    r = s3.run_mapper(s3.spec_for(s3.overrides(ob, m), False, rows, cols))
    e, a = r.per_component_energy, r.per_component_area
    return {
        "ob": ob,
        "db": db,
        "cb": cb,
        "rows": rows,
        "cols": cols,
        "energy_J": {c: float(e.get(c, 0.0)) for c in COMPS},
        "area_m2": {c: float(a.get(c, 0.0)) for c in COMPS},
        "total_energy_J": float(r.energy),
        "total_area_m2": float(r.area),
        "cycles": float(r.cycles),
        "cycle_s": float(r.cycle_seconds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="components.json")
    a = ap.parse_args()
    t0 = time.time()
    rows_out = [
        run(ob, db, 3, 128, 128) for ob in range(1, 9) for db in (1, 2, 4, 8)
    ]  # ADC bits x DAC bits, full macro
    rows_out += [
        run(4, 2, 3, r, c)
        for r, c in ((128, 128), (128, 64), (128, 26), (128, 10), (128, 6), (64, 128), (80, 128), (16, 128), (8, 10))
    ]  # activity scaling
    rows_out += [run(4, 2, cb, 128, 128) for cb in (1, 2, 3)]  # weight bits per cell
    with open(a.out, "w") as f:
        json.dump(rows_out, f, indent=1)
    print(len(rows_out), "runs in", round(time.time() - t0), "s ->", a.out)


if __name__ == "__main__":
    main()
