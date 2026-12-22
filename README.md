# HyperOPT

Hardware-aware and variation-aware co-design of hyperdimensional computing (HDC) classifiers and RRAM compute-in-memory
converters. HyperOPT picks the design `(D, o_b, C_B, d_b, Q_B)` (hypervector dimension, ADC bits, bits per class element,
DAC bits per pass, query bits) with the lowest inference energy that meets an area limit and an accuracy-loss limit,
with RRAM conductance variation in the accuracy check.

| Stage | What it does | Script |
|---|---|---|
| 1 | Closed-form energy and area of all 5,760 designs (constants from CiMLoop), area pruning, energy ranking | `src/stage1.py` |
| 2 | Greedy search on the largest energy opportunity with binary search; every probe is trained and checked with the worst of 20 noisy inferences; refinement around the winner | `src/hyperopt.py` |
| 3 | CiMLoop energy and area of the chosen designs (Docker) | `src/stage3_batch.py` |

## Setup

Python 3.10 or newer on Linux, macOS or WSL. No GPU needed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The datasets (MNIST, Fashion-MNIST, UCIHAR, ISOLET) download to `data/` on first use.

## Run the search (Python)

```bash
# one benchmark, a few minutes: UCIHAR, 1 mm^2, 5 % accuracy loss
# expected design: D=1000, ob=3, CB=3, db=1, QB=1, 16.42 pJ
DATASETS="ucihar" AREAS="1" LOSSES="0.05" METHODS="hyperopt" ./run_hyperopt.sh 1

# all 36 benchmarks (4 datasets x 3 area limits x 3 loss limits), HyperOPT and the three baselines, 8 jobs in parallel
./run_hyperopt.sh 8
```

The script runs Stage 1, the reference design of every benchmark, the searches, and writes the design list for
Stage 3. Finished steps are skipped, so it can be stopped and restarted. MNIST and Fashion-MNIST need a few GB of
memory per job while their references are trained; use fewer jobs on a small machine.

The steps can also be run one by one:

```bash
python src/stage1.py
python src/references.py --dataset ucihar --area 1
python src/search.py --dataset ucihar --area 1 --loss 0.05 --method hyperopt
python src/final_validation.py --datasets ucihar --areas 1     # same check on the held-out test set
python src/test_evaluator.py                                    # unit checks (after the UCIHAR 1 mm^2 reference)
```

Methods: `hyperopt`, `csbo` (CSBO, Yang et al.), `microhd` (MicroHD, Ponzina and Rosing), `microhd_e` (MicroHD with an
energy objective, my extension). HyperOPT ablations: `--variant noprune | nonoise | noshare | norefine`.

Results are written to `results/`:

```
results/stage1/<dataset>/area<A>/all_designs.csv, feasible_designs.csv
results/references/<dataset>_area<A>.json        reference design and its accuracy limits
results/search/<dataset>/area<A>/loss<L>/<method>/summary.csv, winner.csv, status.csv, steps.csv
results/cimloop_designs.csv                       input of Stage 3
```

`loss005`, `loss010` and `loss050` are 0.5 %, 1 % and 5 %. Other seeds and noise levels:
`HYPEROPT_SEED=43 ./run_hyperopt.sh 8` writes to `results/search_s43`; `HYPEROPT_NOISE_RHO=0.05 HYPEROPT_TAG=_rho05`
runs with a 5 % conductance spread instead of 10 %. All settings are in `src/params.py`.

## Run Stage 3 (CiMLoop)

Stage 3 needs [CiMLoop](https://github.com/mit-emze/cimloop) with the 128 x 128 macro in `cimloop/basic_analog_128`
(the stock `basic_analog` macro is 32 x 32).

```bash
git clone https://github.com/mit-emze/cimloop.git && cd cimloop && git checkout e482c83
cp -r /path/to/HyperOPT/cimloop/basic_analog_128 workspace/models/arch/1_macro/
cp -r /path/to/HyperOPT workspace/HyperOPT          # after the Python run, so results/cimloop_designs.csv exists
export DOCKER_ARCH=amd64
docker compose up -d
docker compose exec -w /home/workspace/HyperOPT tutorial \
    python3 src/stage3_batch.py --designs results/cimloop_designs.csv --out results/stage3_cimloop.csv
```

About 6 s per design. Energy is in `system_energy_pJ`, area in `system_total_area_guarded_mm2`.
`python src/cim_area.py results/stage3_cimloop.csv` checks the area model used in the search against CiMLoop.

The Stage 1 constants (`stage1_components.json`) come from `src/cimloop_components.py`, run once in the container,
and `src/make_stage1_components.py`. Rerun both only if the macro or the technology changes.

## Files

| File | Content |
|---|---|
| `src/params.py` | design grid, macro, training and noise settings, file locations |
| `src/datasets.py` | dataset download and loading |
| `src/hdc.py` | encoding, training, RRAM noise model, hardware-aware inference (DAC passes, ADC) |
| `src/stage1.py` | Stage 1 energy and area model |
| `src/references.py` | reference design and accuracy limits of a benchmark |
| `src/evaluator.py` | design evaluation shared by all methods, result files |
| `src/hyperopt.py` | HyperOPT search (Stage 2) |
| `src/baselines.py` | CSBO, MicroHD, MicroHD-E |
| `src/search.py` | command line for one search |
| `src/final_validation.py` | validation and test-set check of the final designs |
| `src/make_cimloop_list.py`, `src/stage3_cimloop.py`, `src/stage3_batch.py` | Stage 3 |
| `src/cim_area.py` | CiMLoop system area without running CiMLoop |
| `src/cimloop_components.py`, `src/make_stage1_components.py` | Stage 1 constants from CiMLoop |
| `cimloop/basic_analog_128/` | CiMLoop macro, 128 x 128 |

## Saved results

`saved_results/` holds the runs reported in the paper, in the same layout as `results/`: searches for seeds 42, 43
and 44 (`search`, `search_s43`, `search_s44`; seed 42 also has the 0.25 and 0.5 mm^2 limits), the reference designs,
the test-set check (`final_validation*.csv`) and the CiMLoop results (`stage3_cimloop.csv`).

Reproducing them:
- UCIHAR gives the saved HyperOPT, MicroHD and MicroHD-E results exactly, including the 0.5 mm^2 limit, the ablations
  and the test-set check.
- Floating-point rounding depends on the CPU and on the number of math-library threads. `run_hyperopt.sh` uses 4 threads
  per job, as the saved runs did. ISOLET training is sensitive to rounding: another CPU or thread count can move its
  reference accuracy by about one point, and then some ISOLET designs differ.
- CSBO's Gaussian-process fits depend on the scikit-learn version. With scikit-learn 1.8 its first 10 (random) designs
  match the saved runs and later choices can differ; on UCIHAR 1 mm^2, 5 % it ends at 16.4 pJ instead of the saved 49.3 pJ.
