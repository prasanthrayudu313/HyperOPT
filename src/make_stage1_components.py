"""components.json (cimloop_components.py, run once in the CiMLoop container) -> stage1_components.json, the constants
of the Stage 1 energy and area model.

  python src/make_stage1_components.py
"""

import json
import statistics as st

import params

d = json.loads((params.ROOT / "components.json").read_text(encoding="utf-8"))
full = [r for r in d if r["rows"] == 128 and r["cols"] == 128 and r["cb"] == 3]
pJ = 1e12
eps_adc = {str(ob): st.mean(r["energy_J"]["adc"] for r in full if r["ob"] == ob) * pJ / 128 for ob in range(1, 9)}
eps_row = {
    str(db): st.mean(r["energy_J"]["row_drivers"] for r in full if r["db"] == db) * pJ / 128 for db in (1, 2, 4, 8)
}
eps_cell = {
    str(db): st.mean(r["energy_J"]["cim_unit"] for r in full if r["db"] == db) * pJ / (128 * 128) for db in (1, 2, 4, 8)
}
a_adc = {str(ob): st.mean(r["area_m2"]["adc"] for r in full if r["ob"] == ob) * 1e6 for ob in range(1, 9)}
out = {
    "eps_adc_pJ": eps_adc,
    "eps_row_pJ": eps_row,
    "eps_cell_pJ": eps_cell,
    "A_adc_mm2": a_adc,
    "A_row_mm2": st.mean(r["area_m2"]["row_drivers"] for r in d) * 1e6,
    "A_col_mm2": st.mean(r["area_m2"]["column_drivers"] for r in d) * 1e6,
    "A_cell_mm2": st.mean(r["area_m2"]["cim_unit"] for r in d) * 1e6,
    "source": "components.json: CiMLoop component characterization of the 128x128 analog macro (cimloop_components.py)",
}
(params.ROOT / "stage1_components.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
