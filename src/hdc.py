"""HDC model: random-projection encoding, training, RRAM noise and hardware-aware inference.

Inference is simulated as the macro computes it: the query is applied in ceil(Q_B / d_b) DAC passes, every 128-row
macro sends its column sums through an o_b-bit ADC with a fixed full scale, and the digital side shift-adds the
passes and sums the macros.
"""

import numpy as np

import datasets
import params


# ---------------------------------------------------------------- encoding
def quantize_codes(h, bits, chunk=2048):
    """Integer codes 0 .. 2^bits - 1 of a per-sample uniform quantizer, computed in float64 so that 32-bit codes are
    exact. The centered value is code - (2^bits - 1) / 2."""
    h = np.asarray(h)
    n_levels = 2**bits
    out = np.empty(h.shape, dtype=np.uint32)
    for lo in range(0, len(h), chunk):
        x = h[lo : lo + chunk].astype(np.float64)
        max_abs = np.max(np.abs(x), axis=1, keepdims=True)
        max_abs[max_abs == 0] = 1.0
        out[lo : lo + chunk] = np.round(((x / max_abs + 1.0) / 2.0) * (n_levels - 1)).astype(np.uint32)
    return out


def quantize_hv(h, bits):
    """1 bit: bipolar {-1, +1}. More bits: 2^bits centered levels per sample."""
    h = np.asarray(h, dtype=np.float32)
    if bits < 1:
        raise ValueError("bits must be >= 1")
    if bits == 1:
        return np.where(h >= 0, 1.0, -1.0).astype(np.float32)
    out = np.empty(h.shape, dtype=np.float32)
    for lo in range(0, len(h), 2048):  # in chunks: a float64 copy of a 48,000 x 10,000 array needs about 4 GB
        out[lo : lo + 2048] = quantize_codes(h[lo : lo + 2048], bits).astype(np.float64) - (2**bits - 1) / 2.0
    return out


_W_CACHE = {}


def projection_matrix(f, d, seed):
    """One N(0, 1) matrix with PROJECTION_MAX_D columns per (features, seed); dimension D uses the first D columns."""
    key = (f, seed)
    if key not in _W_CACHE:
        _W_CACHE.clear()
        _W_CACHE[key] = (
            np.random.default_rng(seed).standard_normal((f, int(params.PROJECTION_MAX_D))).astype(np.float32)
        )
    return _W_CACHE[key][:, :d]


def encode(x, d, qb, seed=None):
    """H = Q_qb(X W)"""
    seed = params.SEED if seed is None else seed
    return quantize_hv(x @ projection_matrix(x.shape[1], d, seed), qb)


def encode_codes(x, d, qb, seed=None):
    """(hv, None) for qb = 1, else (None, integer codes) that the hardware applies slice by slice."""
    seed = params.SEED if seed is None else seed
    h = x @ projection_matrix(x.shape[1], d, seed)
    if qb == 1:
        return quantize_hv(h, 1), None
    return None, quantize_codes(h, qb)


# ---------------------------------------------------------------- data split
def split_indices(labels, seed=42):
    """Stratified 80/20 split of the original training set (train / validation)."""
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for cls in np.unique(labels):
        ids = rng.permutation(np.flatnonzero(labels == cls))
        nval = max(1, int(round(len(ids) * 0.2)))
        if nval >= len(ids):
            raise ValueError("class too small for a stratified split")
        valid.extend(ids[:nval].tolist())
        train.extend(ids[nval:].tolist())
    train = np.asarray(sorted(train), dtype=np.int64)
    valid = np.asarray(sorted(valid), dtype=np.int64)
    assert not np.intersect1d(train, valid).size and len(train) + len(valid) == len(labels)
    return train, valid


def load_split(dataset, seed=42):
    """x, y, x_test, y_test, train indices, validation indices. UCIHAR and ISOLET are standardized with the
    statistics of the training part only."""
    x, y, xt, yt = datasets.load_dataset(dataset)
    tr, va = split_indices(y, seed)
    if dataset in ("ucihar", "isolet"):
        mu = x[tr].mean(axis=0, keepdims=True)
        sd = x[tr].std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        x, xt = ((x - mu) / sd).astype(np.float32), ((xt - mu) / sd).astype(np.float32)
    return x, y, xt, yt, tr, va


# ---------------------------------------------------------------- training
def quantized(m, cb):
    return quantize_hv(m - m.mean(axis=0, keepdims=True), cb)


def train(x, y, D, CB, QB, classes, tag=None):
    """Perceptron-style HDC training of the class hypervectors (noise-free). Returns the unquantized model."""
    h = encode(x, D, QB)
    model = np.zeros((classes, D), dtype=np.float32)
    rng = np.random.default_rng(int(params.SEED))
    lr = 1.0
    for epoch in range(int(params.EPOCHS)):
        order = rng.permutation(len(x))
        q = quantized(model, CB)
        errors = 0
        for start in range(0, len(x), int(params.BS)):
            ix = order[start : start + int(params.BS)]
            hb, yb = h[ix], y[ix]
            pred = np.argmax(hb @ q.T, axis=1)
            wrong = pred != yb
            errors += int(wrong.sum())
            if wrong.any():
                hw, yw, pw = hb[wrong], yb[wrong], pred[wrong]
                for cls in range(classes):
                    if (yw == cls).any():
                        model[cls] += lr * hw[yw == cls].sum(axis=0)
                    if (pw == cls).any():
                        model[cls] -= lr * hw[pw == cls].sum(axis=0)
                q = quantized(model, CB)
        lr *= params.LR_DECAY
        if tag:
            print(f"{tag} epoch={epoch + 1}/{params.EPOCHS} train_errors={errors}", flush=True)
    return model


# ---------------------------------------------------------------- RRAM noise
def rram_noise(weights, rng):
    """Additive conductance variation with a level-independent spread: std = NOISE_RHO * max|w| on every element."""
    max_mag = float(np.max(np.abs(weights)))
    if max_mag == 0:
        return weights.copy()
    variation = rng.standard_normal(weights.shape).astype(np.float32)
    return (weights + params.NOISE_RHO * max_mag * variation).astype(np.float32)


def noise_rng(trial):
    """The noise of trial t depends only on (seed, t), so every design and method sees the same draws."""
    return np.random.default_rng([int(params.SEED), 7919, int(trial)])


# ---------------------------------------------------------------- hardware-aware inference
class SlicedInputs:
    """Queries as the hardware applies them. qb = 1: one bipolar pass. qb > 1: the integer code of every element is cut
    into ceil(qb / db) slices of db bits, one DAC pass each. With h = code - off and off = (2^qb - 1) / 2:
    h.q = sum_s 2^(db s) (slice_s . q) - off * sum_j q_j; the last term is digital and exact."""

    def __init__(self, hv=None, codes=None, qb=1, db=1):
        self.qb, self.db = int(qb), max(1, min(int(db), int(qb)))
        if codes is None:
            self.ns, self.data, self.off = 1, hv[None].astype(np.float32), 0.0
        else:
            self.ns = -(-self.qb // self.db)
            mask = (1 << self.db) - 1
            self.data = np.stack([((codes >> (self.db * k)) & mask).astype(np.uint8) for k in range(self.ns)])
            self.off = (2**self.qb - 1) / 2.0
        self.n, self.d = self.data.shape[1], self.data.shape[2]
        self.weights = 2.0 ** (self.db * np.arange(self.ns))


def make_inputs(x, D, qb, db, seed=None):
    hv, codes = encode_codes(x, D, qb, seed)
    return SlicedInputs(hv=hv, codes=codes, qb=qb, db=db)


def _segments(m, rows):
    """class matrix (C, D) -> (macros, rows, C), zero padded to whole 128-row macros"""
    C, D = m.shape
    nseg = -(-D // rows)
    pad = nseg * rows - D
    mp = np.pad(m.astype(np.float32), ((0, 0), (0, pad)))
    return np.ascontiguousarray(mp.reshape(C, nseg, rows).transpose(1, 2, 0)), nseg, pad


def _partials(inp, lo, hi, mseg, nseg, pad, rows):
    x = inp.data[:, lo:hi]
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (0, pad)))
    b = x.shape[1]
    xf = x.astype(np.float32).reshape(inp.ns * b, nseg, rows).transpose(1, 0, 2)  # (macros, passes x samples, rows)
    return np.matmul(xf, mseg), b  # (macros, passes x samples, C)


def adc_scale(m, inp_cal):
    """ADC full scale of every macro: a percentile of |partial score| of the clean model on training samples, set once
    and then kept for validation and test samples and for every noisy copy of the model."""
    rows = int(params.R)
    mseg, nseg, pad = _segments(m, rows)
    parts = []
    step = max(16, 1024 // inp_cal.ns)
    for lo in range(0, inp_cal.n, step):
        part, _ = _partials(inp_cal, lo, min(lo + step, inp_cal.n), mseg, nseg, pad, rows)
        parts.append(np.abs(part).reshape(nseg, -1))
    allp = np.concatenate(parts, axis=1)
    return np.maximum(np.percentile(allp, float(params.ADC_CAL_PERCENTILE), axis=1).astype(np.float32), 1e-6)


def calibration_indices(n_train, n_cal=None, seed=0):
    n_cal = int(params.ADC_CAL_SAMPLES if n_cal is None else n_cal)
    return np.sort(np.random.default_rng(seed).choice(n_train, size=min(n_cal, n_train), replace=False))


LAST_SATURATION = [0.0]  # fraction of partial scores clipped by the ADC in the last accuracy_hw() call


def accuracy_hw(m, inp, labels, ob, scale):
    """Classification accuracy with DAC passes, o_b-bit ADCs with a fixed full scale, and digital accumulation."""
    rows = int(params.R)
    mseg, nseg, pad = _segments(m, rows)
    qsum = m.astype(np.float64).sum(axis=1)
    B = max(16, min(256, 2048 // inp.ns))
    sc = scale[:, None, None]
    levels = 2**ob
    right, sat, tot = 0, 0, 0
    for lo in range(0, inp.n, B):
        part, b = _partials(inp, lo, min(lo + B, inp.n), mseg, nseg, pad, rows)
        sat += int(np.count_nonzero(np.abs(part) > sc))
        tot += part.size
        if ob == 1:
            q = np.where(part >= 0, sc, -sc)
        else:
            code = np.round(np.clip((part / sc + 1.0) / 2.0, 0.0, 1.0) * (levels - 1))
            q = (2.0 * code / (levels - 1) - 1.0) * sc
        q = q.astype(np.float64).reshape(nseg, inp.ns, b, -1).sum(axis=0)  # sum over macros -> (passes, b, C)
        total = np.tensordot(inp.weights, q, axes=(0, 0)) - inp.off * qsum[None, :]
        right += int(np.count_nonzero(np.argmax(total, axis=1) == labels[lo : lo + b]))
    LAST_SATURATION[0] = sat / tot if tot else 0.0
    return right / inp.n
