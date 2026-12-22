"""Stage 3: CiMLoop energy, area and latency of one design. Runs inside the CiMLoop Docker container.

Energy: one CiMLoop run per distinct tile with its active rows and columns, times the number of such tiles and the
number of passes. The full-utilization number (every macro charged for all 128 x 128 cells) is kept for reference.

  python3 src/stage3_cimloop.py --dataset ucihar --D 1000 --ob 3 --CB 3 --db 1 --QB 1
"""

import argparse
import math
import os
import sys

import params
from stage1 import global_digital_area

CIMLOOP_WORKSPACE = os.environ.get("CIMLOOP_WORKSPACE", "/home/workspace")
if CIMLOOP_WORKSPACE not in sys.path:
    sys.path.insert(0, CIMLOOP_WORKSPACE)
try:
    from scripts.notebook_utils import get_spec, run_mapper
except ImportError as e:
    raise ImportError(f"CiMLoop not found in {CIMLOOP_WORKSPACE}; run this inside the CiMLoop container ({e})")

FIELDS = [
    "D",
    "ob",
    "CB",
    "db",
    "QB",
    "dataset",
    "success",
    "macro_energy_pJ",
    "macro_area_mm2",
    "macro_latency_s",
    "n_macros",
    "temporal_passes",
    "system_energy_pJ",
    "system_energy_pJ_maxutil",
    "tiles_rows_x_cols_x_count",
    "physical_rows",
    "physical_columns",
    "active_columns",
    "adc_bits",
    "dac_bits",
    "input_slices",
    "weight_slices",
    "system_macro_area_mm2",
    "global_digital_area_proxy_mm2",
    "system_total_area_guarded_mm2",
    "system_latency_s",
    "throughput_inf_per_s",
    "tops_per_mm2_macro",
    "tops_per_w_macro",
    "error",
]


def mapping(D, CB, db, QB, C):
    class_slices = math.ceil(CB / params.B_CELL)
    dimension_tiles = math.ceil(D / params.R)
    columns_required = params.RHO_C * C * class_slices
    column_tiles = math.ceil(columns_required / params.K)
    input_bits_per_slice = max(1, min(QB, db))
    weight_bits_per_slice = max(1, min(CB, params.B_CELL))
    return {
        "class_slices": class_slices,
        "dimension_tiles": dimension_tiles,
        "columns_required": columns_required,
        "column_tiles": column_tiles,
        "n_macros": dimension_tiles * column_tiles,
        "n_adc_per_macro": math.ceil(params.K / params.S_ADC),
        "n_dac_per_macro": math.ceil(params.R / params.S_DAC),
        "input_bits_per_slice": input_bits_per_slice,
        "n_input_slices": math.ceil(QB / input_bits_per_slice),
        "weight_bits_per_slice": weight_bits_per_slice,
        "n_weight_slices": math.ceil(CB / weight_bits_per_slice),
    }


def overrides(ob, m):
    """CiMLoop variables of the macro for one pass."""
    i, w = m["input_bits_per_slice"], m["weight_bits_per_slice"]
    return {
        "TECHNOLOGY": params.TECHNOLOGY_NM,
        "BITS_PER_CELL": params.B_CELL,
        "INPUT_BITS": i,
        "WEIGHT_BITS": w,
        "OUTPUT_BITS": ob,
        "ENCODED_INPUT_BITS": i,
        "ENCODED_WEIGHT_BITS": w,
        "ENCODED_OUTPUT_BITS": ob,
        "ADC_RESOLUTION": ob,
        "N_ADC_PER_BANK": m["n_adc_per_macro"],
        "VOLTAGE_DAC_RESOLUTION": 1,
        "TEMPORAL_DAC_RESOLUTION": i,
        "DAC_RESOLUTION": i,
        "READ_PULSE_WIDTH": params.READ_PULSE_WIDTH_S,
        "VOLTAGE": params.VOLTAGE,
    }


def tile_layout(D, columns_required):
    """(active rows, active columns, count) of every distinct tile"""
    fr, pr = divmod(int(D), int(params.R))
    fc, pc = divmod(int(columns_required), int(params.K))
    rows = ([(int(params.R), fr)] if fr else []) + ([(pr, 1)] if pr else [])
    cols = ([(int(params.K), fc)] if fc else []) + ([(pc, 1)] if pc else [])
    return [(r, c, nr * nc) for r, nr in rows for c, nc in cols]


def spec_for(ov, max_utilization, rows=None, cols=None):
    spec = get_spec(macro=params.CIMLOOP_MACRO, system=params.CIMLOOP_SYSTEM, max_utilization=max_utilization)
    spec.variables.update(ov)
    for k in list(spec.variables.keys()):  # move CiMLoop's derived variables after the overridden ones
        if k not in ov:
            spec.variables[k] = spec.variables.pop(k)
    if rows is not None:
        spec.problem.instance["C"] = int(rows)  # active wordlines
        spec.problem.instance["M"] = int(cols)  # active bitlines
    return spec


def run_candidate(D, ob, CB, db, QB, dataset):
    C = params.CLASSES[dataset]
    m = mapping(D, CB, db, QB, C)
    ov = overrides(ob, m)
    print(f"{dataset}: D={D} ob={ob} CB={CB} db={db} QB={QB}, {params.R}x{params.K} macro, {params.TECHNOLOGY_NM} nm")
    out = {"D": D, "ob": ob, "CB": CB, "db": db, "QB": QB, "dataset": dataset}
    try:
        result = run_mapper(spec_for(ov, True))
        macro_energy_pj = float(result.energy) * 1e12
        macro_area_mm2 = float(result.area) * 1e6
        macro_latency_s = float(result.cycles) * float(result.cycle_seconds)
        passes = m["n_input_slices"] * m["n_weight_slices"]
        tile_log, system_energy_pj = [], 0.0
        for rows_a, cols_a, count in tile_layout(D, m["columns_required"]):
            tr = run_mapper(spec_for(ov, False, rows_a, cols_a))
            e_tile = float(tr.energy) * 1e12
            system_energy_pj += e_tile * count * passes
            tile_log.append(f"{rows_a}x{cols_a}x{count}:{e_tile:.4f}pJ")
            assert abs(float(tr.area) * 1e6 - macro_area_mm2) < 1e-9, "macro area must not depend on the workload"
        a_global = global_digital_area(D=D, QB=QB, ob=ob, C=C, dimension_tiles=m["dimension_tiles"])["A_global_mm2"]
        system_latency_s = macro_latency_s * passes
        out.update(
            {
                "success": True,
                "macro_energy_pJ": macro_energy_pj,
                "macro_area_mm2": macro_area_mm2,
                "macro_latency_s": macro_latency_s,
                "n_macros": m["n_macros"],
                "temporal_passes": passes,
                "system_energy_pJ": system_energy_pj,
                "system_energy_pJ_maxutil": macro_energy_pj * m["n_macros"] * passes,
                "tiles_rows_x_cols_x_count": ";".join(tile_log),
                "physical_rows": params.R,
                "physical_columns": params.K,
                "active_columns": m["columns_required"],
                "adc_bits": ob,
                "dac_bits": m["input_bits_per_slice"],
                "input_slices": m["n_input_slices"],
                "weight_slices": m["n_weight_slices"],
                "system_macro_area_mm2": macro_area_mm2 * m["n_macros"],
                "global_digital_area_proxy_mm2": a_global,
                "system_total_area_guarded_mm2": params.HW_BUFFER * (macro_area_mm2 * m["n_macros"] + a_global),
                "system_latency_s": system_latency_s,
                "throughput_inf_per_s": 1.0 / system_latency_s if system_latency_s > 0 else float("inf"),
                "tops_per_mm2_macro": getattr(result, "tops_per_mm2", ""),
                "tops_per_w_macro": getattr(result, "tops_per_w", ""),
                "error": "",
            }
        )
        print(
            f"energy {system_energy_pj:.4f} pJ, area {out['system_total_area_guarded_mm2']:.6f} mm2, latency {system_latency_s:.3e} s"
        )
    except Exception as e:  # a failed design is recorded, the batch goes on
        out.update({"success": False, "error": repr(e)})
        print(f"CiMLoop failed: {e!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=params.DATASETS, required=True)
    for k in ("D", "ob", "CB", "db", "QB"):
        ap.add_argument(f"--{k}", type=int, required=True)
    a = ap.parse_args()
    run_candidate(a.D, a.ob, a.CB, a.db, a.QB, a.dataset)


if __name__ == "__main__":
    main()
