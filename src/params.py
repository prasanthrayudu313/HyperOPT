"""Settings of HyperOPT: design grid, macro, Stage 1 area constants, HDC training, RRAM noise, file locations.

Environment variables:
  HYPEROPT_SEED       training, projection and noise seed (default 42)
  HYPEROPT_NOISE_RHO  RRAM conductance spread as a fraction of the conductance range (default 0.10)
  HYPEROPT_TAG        suffix added to the result folders, e.g. _rho05 for a noise-sensitivity run
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results"

SEED = int(os.environ.get("HYPEROPT_SEED", "42"))
RESULTS_SUFFIX = ("" if SEED == 42 else f"_s{SEED}") + os.environ.get("HYPEROPT_TAG", "")

# Benchmarks
DATASETS = ("mnist", "fashion_mnist", "ucihar", "isolet")
CLASSES = {"mnist": 10, "fashion_mnist": 10, "ucihar": 6, "isolet": 26}
FEATURES = {"mnist": 784, "fashion_mnist": 784, "ucihar": 561, "isolet": 617}
AREAS = (1, 2, 3)  # area limits in mm^2
TIGHT_AREAS = (0.25, 0.5)  # extra limits where the area constraint binds
ALL_AREAS = TIGHT_AREAS + AREAS
LOSSES = (0.005, 0.01, 0.05)  # allowed accuracy loss with respect to the reference design


def area_value(x):
    """'1' -> 1 and '0.5' -> 0.5, so result folders are named area1 and area0.5"""
    v = float(x)
    return int(v) if v.is_integer() else v


# Design grid (D, o_b, C_B, d_b, Q_B): 10 x 8 x 3 x 4 x 6 = 5,760 designs
D_GRID = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]  # hypervector dimension
OB_GRID = [1, 2, 3, 4, 5, 6, 7, 8]  # ADC bits
CB_GRID = [1, 2, 3]  # bits per stored class element
DB_GRID = [1, 2, 4, 8]  # DAC bits per pass
QB_GRID = [1, 2, 4, 8, 16, 32]  # query bits

# RRAM macro
TECHNOLOGY_NM = 32
R = 128  # rows
K = 128  # columns
B_CELL = 3  # bits per cell
S_ADC = 8  # columns sharing one ADC
S_DAC = 1  # rows sharing one DAC
RHO_C = 1  # columns per class element
VOLTAGE = 1.0  # supply voltage given to CiMLoop
READ_PULSE_WIDTH_S = 2e-9

# Area outside the macros (Stage 1) and the area guard band
A_QBUF_PER_BIT_MM2 = 1.0e-7  # query buffer
A_FF_PER_BIT_MM2 = 1.0e-6  # class accumulators
A_WTA_CTRL_MM2 = 0.001  # winner-take-all and control
HW_BUFFER = 1.10  # guarded area = 1.10 x estimated area

# HDC training and hardware-aware inference
PROJECTION_MAX_D = 10000  # one projection matrix; a model of dimension D uses its first D columns
EPOCHS = 25
BS = 256
LR_DECAY = 0.5  # the learning rate halves after every epoch
ADC_CAL_SAMPLES = 2000  # training samples used to set the ADC full scale
ADC_CAL_PERCENTILE = 99.9

# RRAM variation: w' = w + RHO * max|w| * N(0, 1) for every stored element and Monte Carlo trial.
# RHO = 0.10 is the largest relaxation spread measured on HfOx 1T1R arrays (Wan et al., Nature 608, 2022).
NOISE_RHO = float(os.environ.get("HYPEROPT_NOISE_RHO", "0.10"))
NOISE_TRIALS = 20

# CiMLoop (Stage 3). basic_analog_128 is the 128 x 128 macro in cimloop/basic_analog_128.
CIMLOOP_MACRO = "basic_analog_128"
CIMLOOP_SYSTEM = "ws_dummy_buffer_one_macro"
