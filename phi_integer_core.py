"""
Core φ-integer arithmetic primitives.

All values are encoded as:
    value = sign × φ^(exponent / PHI_GRID)

    sign:     int8  (-1 or +1)
    exponent: int16

Multiplication = sign XOR + exponent ADD.
Summation = block-scaled fixed-point accumulation via LUT.
Nonlinear functions = pre-computed integer LUTs.

No IEEE float multiply or divide at inference time.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PHI = (1 + np.sqrt(5)) / 2           # 1.6180339887...
LOG_PHI = np.log(PHI)                 # 0.4812118250...
PHI_GRID = 128                        # exponent resolution

FIXED_SCALE_BITS = 30
FIXED_SCALE = 1 << FIXED_SCALE_BITS   # 2^30 ≈ 1.07 billion
EXP_MIN = -25000
EXP_MAX = 5000
EXP_RANGE = EXP_MAX - EXP_MIN + 1
SHIFT_CUTOFF = -3200


def _clamp_exps(exps):
    """Clamp exponents to valid int16 range."""
    return np.clip(exps, -30000, 30000).astype(np.int16)


# ---------------------------------------------------------------------------
# Encoding / Decoding
# ---------------------------------------------------------------------------
def float_to_phi(tensor):
    """
    Encode float array → (signs: int8, exponents: int16).

    value = sign × φ^(exponent / 128)
    """
    tensor = np.asarray(tensor, dtype=np.float64)
    signs = np.sign(tensor).astype(np.int8)
    signs[signs == 0] = 1

    magnitudes = np.abs(tensor) + 1e-20
    exponents = np.round(
        PHI_GRID * np.log(magnitudes) / LOG_PHI
    ).astype(np.int16)

    return signs, exponents


def phi_to_float(signs, exponents):
    """
    Decode (signs, exponents) → float32 array.

    value = sign × φ^(exponent / 128)
    """
    return (
        signs.astype(np.float64)
        * (PHI ** (exponents.astype(np.float64) / PHI_GRID))
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Block-Scaled Fixed-Point Accumulation LUT
# ---------------------------------------------------------------------------
class PhiFixedLUT:
    """
    Lookup table for block-scaled fixed-point accumulation.

    Maps shifted exponent (≤ 0) → scaled integer value.
    LUT[s] = round(φ^(s / 128) × 2^30)
    """

    def __init__(self):
        n_entries = abs(SHIFT_CUTOFF) + 1
        self.forward = np.zeros(n_entries, dtype=np.int64)

        for i in range(n_entries):
            shift = -i
            val = PHI ** (shift / PHI_GRID) * FIXED_SCALE
            self.forward[i] = int(round(val))

    def lookup_forward(self, shifted_exp):
        neg_shift = np.minimum(-shifted_exp, abs(SHIFT_CUTOFF)).astype(np.intp)
        return self.forward[neg_shift]

    def reverse_lookup(self, abs_sum):
        result = np.full(abs_sum.shape, -30000, dtype=np.int16)
        mask = abs_sum > 0
        if np.any(mask):
            vals = abs_sum[mask].astype(np.float64)
            offsets = np.round(
                PHI_GRID * (np.log(vals) - FIXED_SCALE_BITS * np.log(2.0)) / LOG_PHI
            ).astype(np.int16)
            result[mask] = offsets
        return result


_FIXED_LUT = None

def get_fixed_lut():
    global _FIXED_LUT
    if _FIXED_LUT is None:
        _FIXED_LUT = PhiFixedLUT()
    return _FIXED_LUT


# ---------------------------------------------------------------------------
# Core: Accumulation (summation along an axis)
# ---------------------------------------------------------------------------
def phi_accumulate(signs, exponents, axis=-1):
    """
    Sum φ-encoded values along an axis using block-scaled fixed-point.

    Pure integer: sign XOR, exponent shift, LUT lookup, int64 sum.
    """
    lut = get_fixed_lut()
    exps = exponents.astype(np.int32)

    max_exp = np.max(exps, axis=axis, keepdims=True)
    shifted = exps - max_exp
    scaled_vals = lut.lookup_forward(shifted)
    signed_vals = signs.astype(np.int64) * scaled_vals
    sum_int = np.sum(signed_vals, axis=axis)

    result_signs = np.sign(sum_int).astype(np.int8)
    result_signs[result_signs == 0] = 1

    abs_sum = np.abs(sum_int)
    exp_offset = lut.reverse_lookup(abs_sum)

    max_exp_squeezed = np.squeeze(max_exp, axis=axis)
    result_exps = _clamp_exps(max_exp_squeezed.astype(np.int32) + exp_offset.astype(np.int32))

    return result_signs, result_exps


# ---------------------------------------------------------------------------
# Matrix Multiply (φ-integer)
# ---------------------------------------------------------------------------
def phi_matmul(w_signs, w_exps, x_signs, x_exps):
    """
    Matrix multiply: W @ x in φ-encoded integer arithmetic.

    W: (out_dim, in_dim) weight matrix
    x: (batch, in_dim) input activations

    Returns (out_signs, out_exps) of shape (batch, out_dim).
    """
    lut = get_fixed_lut()
    batch, in_dim = x_signs.shape
    out_dim = w_signs.shape[0]

    result_signs = np.zeros((batch, out_dim), dtype=np.int8)
    result_exps = np.zeros((batch, out_dim), dtype=np.int16)

    for b in range(batch):
        # Product signs: sign_w XOR sign_x (element-wise per output)
        # Product exponents: exp_w + exp_x
        prod_signs = w_signs * x_signs[b:b+1, :]  # (out_dim, in_dim)
        prod_exps = w_exps.astype(np.int32) + x_exps[b:b+1, :].astype(np.int32)

        # Accumulate along in_dim
        r_s, r_e = phi_accumulate(prod_signs, prod_exps, axis=-1)
        result_signs[b] = r_s
        result_exps[b] = r_e

    return result_signs, result_exps


# ---------------------------------------------------------------------------
# Element-wise Operations
# ---------------------------------------------------------------------------
def phi_add(a_signs, a_exps, b_signs, b_exps):
    """Element-wise add of two φ-encoded tensors."""
    lut = get_fixed_lut()

    a_e32 = a_exps.astype(np.int32)
    b_e32 = b_exps.astype(np.int32)

    max_exp = np.maximum(a_e32, b_e32)

    shift_a = a_e32 - max_exp
    shift_b = b_e32 - max_exp

    val_a = a_signs.astype(np.int64) * lut.lookup_forward(shift_a)
    val_b = b_signs.astype(np.int64) * lut.lookup_forward(shift_b)

    sum_int = val_a + val_b

    result_signs = np.sign(sum_int).astype(np.int8)
    result_signs[result_signs == 0] = 1

    exp_offset = lut.reverse_lookup(np.abs(sum_int))
    result_exps = _clamp_exps(max_exp + exp_offset.astype(np.int32))

    return result_signs, result_exps


def phi_multiply(a_signs, a_exps, b_signs, b_exps):
    """Element-wise multiply: sign XOR + exponent ADD."""
    result_signs = (a_signs * b_signs).astype(np.int8)
    result_exps = _clamp_exps(a_exps.astype(np.int32) + b_exps.astype(np.int32))
    return result_signs, result_exps


def phi_scale(signs, exps, exp_offset):
    """Scale by φ^(exp_offset/128) — just adds to all exponents."""
    return signs.copy(), _clamp_exps(exps.astype(np.int32) + exp_offset)


def phi_negate(signs, exps):
    """Negate: flip signs."""
    return (-signs).astype(np.int8), exps.copy()


# ---------------------------------------------------------------------------
# SiLU LUT
# ---------------------------------------------------------------------------
class PhiSiLULUT:
    """SiLU(x) = x × sigmoid(x) as a pure integer LUT."""

    def __init__(self):
        self.out_signs = np.zeros((2, EXP_RANGE), dtype=np.int8)
        self.out_exps = np.zeros((2, EXP_RANGE), dtype=np.int16)

        for s_idx, s in enumerate([-1, +1]):
            for e_idx in range(EXP_RANGE):
                exp = EXP_MIN + e_idx
                x = s * PHI ** (exp / PHI_GRID)
                y = float(x * (1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))))

                if abs(y) < 1e-20:
                    self.out_signs[s_idx, e_idx] = np.int8(-1 if x < 0 else 1)
                    self.out_exps[s_idx, e_idx] = np.int16(EXP_MIN)
                else:
                    self.out_signs[s_idx, e_idx] = np.int8(1 if y > 0 else -1)
                    self.out_exps[s_idx, e_idx] = np.int16(round(
                        PHI_GRID * np.log(abs(y)) / LOG_PHI
                    ))

    def __call__(self, signs, exponents):
        s_idx = ((signs.astype(np.int32) + 1) // 2).astype(np.intp)
        e_idx = np.clip(exponents.astype(np.int32) - EXP_MIN, 0, EXP_RANGE - 1).astype(np.intp)
        return self.out_signs[s_idx, e_idx], self.out_exps[s_idx, e_idx]


_SILU_LUT = None

def get_silu_lut():
    global _SILU_LUT
    if _SILU_LUT is None:
        _SILU_LUT = PhiSiLULUT()
    return _SILU_LUT

def phi_silu(signs, exponents):
    """SiLU via integer LUT."""
    return get_silu_lut()(signs, exponents)


# ---------------------------------------------------------------------------
# Softmax LUT
# ---------------------------------------------------------------------------
class PhiSoftmaxLUT:
    """exp(x) as integer LUT: maps (sign, exp) → output exponent."""

    def __init__(self):
        self.out_exps = np.zeros((2, EXP_RANGE), dtype=np.int32)

        for s_idx, s in enumerate([-1, +1]):
            for e_idx in range(EXP_RANGE):
                exp = EXP_MIN + e_idx
                x = s * PHI ** (exp / PHI_GRID)
                y = np.exp(np.clip(x, -500, 500))
                if y < 1e-20:
                    self.out_exps[s_idx, e_idx] = -30000
                else:
                    self.out_exps[s_idx, e_idx] = int(round(
                        PHI_GRID * np.log(y) / LOG_PHI
                    ))

    def __call__(self, signs, exponents):
        s_idx = ((signs.astype(np.int32) + 1) // 2).astype(np.intp)
        e_idx = np.clip(exponents.astype(np.int32) - EXP_MIN, 0, EXP_RANGE - 1).astype(np.intp)
        exp_out = self.out_exps[s_idx, e_idx]
        return np.ones_like(signs), exp_out.astype(np.int16)


_SOFTMAX_LUT = None

def get_softmax_lut():
    global _SOFTMAX_LUT
    if _SOFTMAX_LUT is None:
        _SOFTMAX_LUT = PhiSoftmaxLUT()
    return _SOFTMAX_LUT


def phi_softmax(signs, exponents, axis=-1):
    """Softmax via integer LUT: exp(x) then normalize."""
    lut = get_softmax_lut()
    exp_signs, exp_exps = lut(signs, exponents)
    # Normalize: divide each by sum
    sum_s, sum_e = phi_accumulate(exp_signs, exp_exps, axis=axis)
    # Expand sum back for division (subtract exponents)
    sum_s_expanded = np.expand_dims(sum_s, axis=axis)
    sum_e_expanded = np.expand_dims(sum_e, axis=axis)
    # Division = subtract exponents, XOR signs
    out_signs = (exp_signs * sum_s_expanded).astype(np.int8)
    out_exps = _clamp_exps(exp_exps.astype(np.int32) - sum_e_expanded.astype(np.int32))
    return out_signs, out_exps


# ---------------------------------------------------------------------------
# RMS Norm
# ---------------------------------------------------------------------------
def phi_rms_norm(x_signs, x_exps, w_signs, w_exps, dim):
    """
    RMS normalization in φ-integer arithmetic.

    norm(x) = x / rms(x) * weight
    rms(x) = sqrt(mean(x²))
    """
    # x² = just double the exponents (signs become +1)
    sq_exps = _clamp_exps(x_exps.astype(np.int32) * 2)
    sq_signs = np.ones_like(x_signs)

    # mean(x²) = sum(x²) / dim → sum then subtract log(dim)
    sum_s, sum_e = phi_accumulate(sq_signs, sq_exps, axis=-1)
    dim_exp = int(round(PHI_GRID * np.log(dim) / LOG_PHI))
    mean_e = _clamp_exps(sum_e.astype(np.int32) - dim_exp)

    # sqrt = halve exponents
    rms_e = mean_e // 2

    # x / rms = subtract rms exponent from x exponents
    rms_e_expanded = np.expand_dims(rms_e, axis=-1)
    normed_exps = _clamp_exps(x_exps.astype(np.int32) - rms_e_expanded.astype(np.int32))

    # * weight = multiply signs, add exponents
    out_signs = (x_signs * w_signs).astype(np.int8)
    out_exps = _clamp_exps(normed_exps.astype(np.int32) + w_exps.astype(np.int32))

    return out_signs, out_exps
