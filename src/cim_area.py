"""System area of a design as Stage 3 computes it with CiMLoop, without running CiMLoop.

The CiMLoop macro area depends only on the ADC bits; MACRO_AREA_MM2 holds the values of the CiMLoop runs
(128 x 128 analog macro, 3 bits per cell).

  python src/cim_area.py saved_results/stage3_cimloop.csv      # check against every CiMLoop result
"""

import math
import sys

import params
from stage1 import global_digital_area

MACRO_AREA_MM2 = {
    1: 0.004879307,
    2: 0.011405667,
    3: 0.024783317,
    4: 0.051931917,
    5: 0.052134617,
    6: 0.054121117,
    7: 0.057502217,
    8: 0.062148017,
}


def cim_area_mm2(D, ob, CB, db, QB, C):
    dimension_tiles = math.ceil(D / params.R)
    columns_required = params.RHO_C * C * math.ceil(CB / params.B_CELL)
    n_macros = dimension_tiles * math.ceil(columns_required / params.K)
    a_global = global_digital_area(D=D, QB=QB, ob=ob, C=C, dimension_tiles=dimension_tiles)["A_global_mm2"]
    return params.HW_BUFFER * (n_macros * MACRO_AREA_MM2[ob] + a_global)


if __name__ == "__main__":
    import csv

    worst, n = 0.0, 0
    with open(sys.argv[1], newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r["success"]).lower() == "true":
                a = cim_area_mm2(*(int(r[k]) for k in ("D", "ob", "CB", "db", "QB")), int(r["class_count"]))
                worst = max(worst, abs(a - float(r["system_total_area_guarded_mm2"])))
                n += 1
    print(f"{n} designs, largest difference {worst:.2e} mm2")
    assert worst < 1e-6
