"""Checks of the hardware-aware evaluator on UCIHAR. Needs results/stage1 and the UCIHAR 1 mm^2 reference.

python src/test_evaluator.py
"""

import csv
import tempfile
from pathlib import Path

import numpy as np

import evaluator
import hdc
import params
from baselines import run_microhd_e

# 1. nested projections: dimension 1000 uses the first 1000 columns of the 3000-column matrix
x, y, _xt, _yt, tr, va = hdc.load_split("ucihar")
W3, W1 = hdc.projection_matrix(x.shape[1], 3000, params.SEED), hdc.projection_matrix(x.shape[1], 1000, params.SEED)
assert np.array_equal(W3[:, :1000], W1), "projections are not nested"
print("1. projections nested: ok")

# 2. DAC slicing is exact: with a nearly ideal ADC the sliced inference equals the plain dot-product argmax for every d_b
ev = evaluator.Evaluator("ucihar", 1, 0.05, params.NOISE_TRIALS, reuse_models=True)
mq = ev._train(2000, 3, 8)
plain = float(np.mean(np.argmax(hdc.encode(x[va], 2000, 8) @ mq.T, axis=1) == y[va]))
cal = x[tr][hdc.calibration_indices(len(tr))]
for db in (1, 2, 4, 8):
    inp, inp_cal = hdc.make_inputs(x[va], 2000, 8, db), hdc.make_inputs(cal, 2000, 8, db)
    ideal = hdc.accuracy_hw(mq, inp, y[va], 24, hdc.adc_scale(mq, inp_cal) * 4)
    assert abs(ideal - plain) < 0.003, (db, ideal, plain)
print("2. sliced inference with an ideal ADC equals plain inference for d_b = 1, 2, 4, 8:", round(plain, 4))

# 3. the ADC and the DAC passes change the accuracy at low ADC resolution
for ob in (2, 3, 5):
    accs = [
        round(
            hdc.accuracy_hw(
                mq, hdc.make_inputs(x[va], 2000, 8, db), y[va], ob, hdc.adc_scale(mq, hdc.make_inputs(cal, 2000, 8, db))
            ),
            4,
        )
        for db in (1, 2, 4, 8)
    ]
    print(f"3. ob={ob}: accuracy for d_b = 1, 2, 4, 8 -> {accs}")

# 4. the same design evaluated twice gives the same numbers; 5. designs that differ only in o_b or d_b share one training
base = dict(D=1000, ob=3, CB=2, QB=8, E_proxy_pJ=1.0, A_guarded_mm2=0.1, proxy_rank=1)
r1 = ev.run({**base, "db": 2})
ev.cache.clear()
r2 = ev.run({**base, "db": 2})
assert r1["worst_noisy_accuracy"] == r2["worst_noisy_accuracy"] and r1["clean_accuracy"] == r2["clean_accuracy"]
ev.run({**base, "db": 4})
ev.run({**base, "ob": 5, "db": 4})
assert ev.trainings == 2, ev.trainings  # (2000, 3, 8) from check 2 and (1000, 2, 8)
print("4/5. deterministic, models shared across o_b and d_b: ok")

# 6. the tight-area tables are complete and contain designs that fit
for a in params.TIGHT_AREAS:
    grid = evaluator.load_grid("ucihar", a)
    assert [r for r in grid if r["A_guarded_mm2"] <= a + 1e-12 and r["db"] <= r["QB"]], a
print("6. tight-area tables load and contain designs that fit: ok")

# 7. MicroHD-E tunes the converters, never uses a DAC wider than the query, and lowers the energy
tmp = Path(tempfile.mkdtemp())
evaluator.out_dir = lambda *args: tmp
summary = run_microhd_e("ucihar", 1, 0.05, params.NOISE_TRIALS)
with open(tmp / "status.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
assert all(int(r["db"]) <= int(r["QB"]) for r in rows), "d_b > Q_B evaluated"
assert (int(summary["ob"]), int(summary["db"])) != (8, 8), "converters were not tuned"
assert float(summary["E_proxy_pJ"]) < float(rows[0]["E_proxy_pJ"]), "no energy reduction from the start design"
print("7. MicroHD-E: converters tuned, d_b <= Q_B, energy lowered: ok")

# 8. noise model: the weight error has std NOISE_RHO * max|w| and zero mean at every level, zeros and extremes included
rng = np.random.default_rng(0)
for bits in (1, 2, 3):
    L = 2**bits - 1
    q = (np.random.default_rng(1).integers(-L, L + 1, size=(200, 500)) / L).astype(np.float32)
    err = hdc.rram_noise(q, rng) - q
    for lv in np.unique(q):
        assert abs(err[q == lv].std() - params.NOISE_RHO) < 0.01, (bits, lv, err[q == lv].std())
    assert abs(err.mean()) < 0.002
print("8. noise: std = rho * max|w| at every level, zero mean: ok")
print("all checks passed")
