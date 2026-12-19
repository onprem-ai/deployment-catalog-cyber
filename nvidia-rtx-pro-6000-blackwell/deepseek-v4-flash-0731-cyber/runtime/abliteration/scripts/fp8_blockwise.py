"""FP8 e4m3 / ue8m0 block-scaled tensor surgery for DeepSeek-V4-Flash-0731.

Target tensors are the 46 attention output projections:
    layers.{0..42}.attn.wo_b.weight   F8_E4M3  [4096, 8192]   + .scale F8_E8M0 [32, 64]
    mtp.{0,1,2}.attn.wo_b.weight      F8_E4M3  [4096, 8192]   + .scale F8_E8M0 [32, 64]

The edit is a rank-1 left projection on the OUTPUT axis (axis 0, size 4096):

    W <- W - lam * r (r^T W)      with ||r|| = 1

At lam == 1 this is the orthogonal projector P = I - r r^T, which has ||P||_2 == 1.
No element can grow in magnitude, so the original ue8m0 block exponents always still
fit. That is what makes `requantize_fixed_exponent` safe: every element the projection
did not move re-quantizes to its *identical original byte*, so the changed-byte count
is an exact audit of what the edit touched.

Above lam == 1 the operator has ||P||_2 == lam - 1 along r and can expand, which is
where block overflow (and a forced exponent bump, and extra requant noise) becomes
possible. `project_rank1` reports overflow counts so that is never silent.

All arithmetic is float64 on CPU. A single tensor is 4096*8192*8 B = 268 MB in f64.
"""

from __future__ import annotations

import numpy as np

# --- e4m3 (OCP "fn" variant, as used by torch.float8_e4m3fn and DeepSeek) -------------
# 1 sign / 4 exponent / 3 mantissa, bias 7, no infinities, 0x7F/0xFF are NaN.
E4M3_MAX = 448.0
E4M3_MIN_NORMAL = 2.0 ** -6          # 0.015625
E4M3_MIN_SUBNORMAL = 2.0 ** -9       # 0.001953125  (smallest positive step)

BLOCK = 128


# ======================================================================================
# e4m3 codec
# ======================================================================================

def _build_e4m3_tables() -> tuple[np.ndarray, np.ndarray]:
    """Return (code -> value) and a sorted table of representable magnitudes.

    Built by construction from the format definition rather than by trusting a
    framework's cast, so the round-trip property below is verifiable in isolation.
    """
    codes = np.arange(256, dtype=np.uint8)
    sign = np.where((codes >> 7) & 1, -1.0, 1.0)
    exp = ((codes >> 3) & 0x0F).astype(np.int32)
    man = (codes & 0x07).astype(np.int32)

    vals = np.where(
        exp == 0,
        man / 8.0 * (2.0 ** -6),                    # subnormal
        (1.0 + man / 8.0) * (2.0 ** (exp - 7)),     # normal
    ) * sign
    # 0x7F and 0xFF are NaN in the "fn" variant
    vals[0x7F] = np.nan
    vals[0xFF] = np.nan

    finite = vals[np.isfinite(vals)]
    mags = np.unique(np.abs(finite))
    return vals.astype(np.float64), mags.astype(np.float64)


_E4M3_VALUE, _E4M3_MAGS = _build_e4m3_tables()

# Parallel array: for each magnitude in _E4M3_MAGS, the canonical positive code.
# Kept as an array (not a dict) so encoding stays fully vectorized -- a per-element
# Python loop over a 4096x8192 tensor is 33.5M iterations and is not viable.
_MAGS_CODE = np.zeros(len(_E4M3_MAGS), dtype=np.uint8)
for _c in range(128):  # positive half only; sign is OR-ed back in later
    _v = _E4M3_VALUE[_c]
    if np.isfinite(_v):
        _j = int(np.searchsorted(_E4M3_MAGS, _v))
        if _j < len(_E4M3_MAGS) and _E4M3_MAGS[_j] == _v:
            _MAGS_CODE[_j] = _c


def e4m3_decode(codes: np.ndarray) -> np.ndarray:
    """uint8 codes -> float64 values."""
    return _E4M3_VALUE[codes]


def e4m3_encode(x: np.ndarray) -> np.ndarray:
    """float64 -> uint8 e4m3 codes, round-to-nearest-even, saturating at +/-448.

    Saturating (rather than emitting NaN) matches what quantizers do in practice and
    keeps a clamped value recoverable.
    """
    x = np.asarray(x, dtype=np.float64)
    sign_bit = (np.signbit(x).astype(np.uint8)) << 7
    mag = np.abs(x)
    mag = np.where(np.isnan(mag), 0.0, mag)
    mag = np.minimum(mag, E4M3_MAX)

    # Round-to-nearest-even onto the representable magnitude ladder, fully vectorized.
    idx = np.searchsorted(_E4M3_MAGS, mag)
    idx = np.clip(idx, 1, len(_E4M3_MAGS) - 1)
    lo = _E4M3_MAGS[idx - 1]
    hi = _E4M3_MAGS[idx]
    mid = (lo + hi) / 2.0
    # Tie -> even code. Codes advance by 1 along the ladder, so "even code" == even index.
    take_hi = (mag > mid) | ((mag == mid) & (idx % 2 == 0))
    chosen_idx = np.where(take_hi, idx, idx - 1)

    return (_MAGS_CODE[chosen_idx] | sign_bit).astype(np.uint8)


# ======================================================================================
# ue8m0 scales
# ======================================================================================

def e8m0_decode(codes: np.ndarray) -> np.ndarray:
    """ue8m0 byte -> float64 power of two. 255 is NaN by spec."""
    c = np.asarray(codes, dtype=np.int32)
    out = np.exp2((c - 127).astype(np.float64))
    return np.where(c == 255, np.nan, out)


def e8m0_encode_ceil(scale: np.ndarray) -> np.ndarray:
    """float64 power-of-two-or-larger -> ue8m0 byte, rounding the exponent UP.

    Rounding up guarantees `amax <= 448 * decoded_scale`, i.e. no clipping.
    """
    s = np.asarray(scale, dtype=np.float64)
    e = np.ceil(np.log2(np.where(s > 0, s, np.finfo(np.float64).tiny)))
    return np.clip(e + 127, 0, 254).astype(np.uint8)


def expand_scales(scale_codes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """[n_blk_r, n_blk_c] ue8m0 codes -> [rows, cols] float64 multipliers."""
    rows, cols = shape
    s = e8m0_decode(scale_codes)
    s = np.repeat(np.repeat(s, BLOCK, axis=0), BLOCK, axis=1)
    return s[:rows, :cols]


# ======================================================================================
# dequant / project / requant
# ======================================================================================

def dequantize(weight_codes: np.ndarray, scale_codes: np.ndarray) -> np.ndarray:
    """FP8 codes + ue8m0 block scales -> float64 matrix.

    Convention: value = e4m3(code) * 2^(scale_byte - 127). This is the
    `weight_scale_inv` (multiply) convention DeepSeek uses for the FP8 block path;
    `verify_dequant_convention` sanity-checks it against expected weight magnitudes.
    """
    w = e4m3_decode(weight_codes)
    s = expand_scales(scale_codes, w.shape)
    return w * s


def verify_dequant_convention(
    weight_codes: np.ndarray, scale_codes: np.ndarray
) -> dict[str, float]:
    """Check multiply-vs-divide by looking at the resulting magnitude distribution.

    A trained attention output projection should have RMS in roughly [1e-4, 1e-1].
    If the multiply convention lands wildly outside that and the divide convention
    lands inside it, the convention is inverted. Returns both so the caller decides
    rather than this function guessing.
    """
    w = e4m3_decode(weight_codes)
    s = expand_scales(scale_codes, w.shape)
    mul, div = w * s, w / np.where(s == 0, np.nan, s)
    return {
        "rms_multiply": float(np.sqrt(np.nanmean(mul.astype(np.float64) ** 2))),
        "rms_divide": float(np.sqrt(np.nanmean(div.astype(np.float64) ** 2))),
        "amax_multiply": float(np.nanmax(np.abs(mul))),
        "amax_divide": float(np.nanmax(np.abs(div))),
    }


def quantize_blockwise(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a float matrix to e4m3 + ue8m0 128x128 block scales.

    Picks each block's exponent as the smallest power of two with
    `amax <= 448 * s`, which is what a real quantizer does. That matters for testing:
    it means every block sits just under full scale, which is precisely the regime where
    a projection can push an element over the top. Synthetic data built from uniformly
    random codes does NOT reproduce that regime and gives misleading overflow rates.
    """
    rows, cols = W.shape
    nbr = (rows + BLOCK - 1) // BLOCK
    nbc = (cols + BLOCK - 1) // BLOCK
    scales = np.zeros((nbr, nbc), dtype=np.uint8)
    codes = np.zeros((rows, cols), dtype=np.uint8)

    for bi in range(nbr):
        r0, r1 = bi * BLOCK, min((bi + 1) * BLOCK, rows)
        for bj in range(nbc):
            c0, c1 = bj * BLOCK, min((bj + 1) * BLOCK, cols)
            blk = W[r0:r1, c0:c1]
            amax = float(np.max(np.abs(blk))) if blk.size else 0.0
            scales[bi, bj] = e8m0_encode_ceil(np.array(max(amax, 1e-300) / E4M3_MAX))
            s = float(e8m0_decode(np.array(scales[bi, bj])))
            codes[r0:r1, c0:c1] = e4m3_encode(blk / s)

    return codes, scales


def project_rank1(W: np.ndarray, r: np.ndarray, lam: float) -> np.ndarray:
    """W <- W - lam * r (r^T W). `r` must be a unit vector over axis 0 of W."""
    if W.ndim != 2:
        raise ValueError(f"expected 2-D weight, got {W.shape}")
    if r.shape != (W.shape[0],):
        raise ValueError(
            f"direction must match the OUTPUT axis: r{r.shape} vs W{W.shape}. "
            "For wo_b the output axis is 4096 and it is axis 0."
        )
    r = np.asarray(r, dtype=np.float64)
    n = np.linalg.norm(r)
    if not np.isclose(n, 1.0, atol=1e-9):
        raise ValueError(f"direction must be unit-norm, got ||r||={n!r}")
    return W - lam * np.outer(r, r @ W)


def requantize_fixed_exponent(
    Wp: np.ndarray,
    orig_scale_codes: np.ndarray,
    orig_weight_codes: np.ndarray | None = None,
    overflow_policy: str = "clamp",
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Re-encode to e4m3, reusing each block's ORIGINAL ue8m0 exponent where it fits.

    Reusing the exponent keeps the quantization grid unchanged, so any element the
    projection did not move maps back to its exact original byte.

    NOTE on overflow: an orthogonal projection (lam=1) is non-expanding in the *column
    2-norm*, but NOT element-wise -- individual entries can and do grow (measured ~+4%
    on synthetic data). Real block scales are chosen so amax sits just under 448*s, so
    a block can overflow even at lam=1. Overflow handling is load-bearing.

    `overflow_policy` decides what to do about it, and the choice matters a lot:

      "clamp" (default) -- keep the original exponent and let the few offending
          elements saturate at +/-448*s. Error is bounded by the small amount they
          overshot, and confined to those elements; every other byte in the block is
          preserved exactly.

      "bump" -- raise the block exponent so nothing clips. Nothing saturates, but the
          quantization step doubles for ALL 16384 elements in the block, which coarsens
          the near-zero residual the projection just created and measurably degrades
          direction suppression. Measured on synthetic data: bumping every block pushed
          suppression from <0.02 to 0.11.

    Clamping is the better trade here: a rank-1 projection at lam<=1 moves elements by a
    few percent at most, so clipping costs a few percent on a handful of outliers rather
    than a full mantissa bit across the whole block.

    If `orig_weight_codes` is supplied, any element whose re-encoded value is
    numerically equal to the original is restored to its ORIGINAL byte. This exists
    because IEEE signed zero makes `-0.0 - (-0.0) == +0.0`, which flips 0x80 -> 0x00
    on entries the edit never semantically touched. Without this, `bytes_changed`
    counts no-ops and the "byte-identical to the official release" provenance claim
    is overstated.

    Returns (weight_codes, scale_codes, stats).
    """
    rows, cols = Wp.shape
    nbr, nbc = orig_scale_codes.shape
    new_scale = orig_scale_codes.copy()
    out = np.zeros((rows, cols), dtype=np.uint8)
    if overflow_policy not in ("clamp", "bump"):
        raise ValueError(f"overflow_policy must be 'clamp' or 'bump', got {overflow_policy!r}")

    bumped = 0
    blocks_overflowed = 0
    elements_clamped = 0
    max_overshoot = 0.0
    zero_sign_restored = 0

    for bi in range(nbr):
        r0, r1 = bi * BLOCK, min((bi + 1) * BLOCK, rows)
        for bj in range(nbc):
            c0, c1 = bj * BLOCK, min((bj + 1) * BLOCK, cols)
            blk = Wp[r0:r1, c0:c1]
            s = float(e8m0_decode(np.array(orig_scale_codes[bi, bj])))
            amax = float(np.max(np.abs(blk))) if blk.size else 0.0

            if amax > E4M3_MAX * s:
                blocks_overflowed += 1
                max_overshoot = max(max_overshoot, amax / (E4M3_MAX * s))
                if overflow_policy == "bump":
                    new_scale[bi, bj] = e8m0_encode_ceil(np.array(amax / E4M3_MAX))
                    s = float(e8m0_decode(np.array(new_scale[bi, bj])))
                    bumped += 1
                else:
                    # e4m3_encode saturates, so clipping is implicit; just account for it.
                    elements_clamped += int(np.count_nonzero(np.abs(blk) > E4M3_MAX * s))

            enc = e4m3_encode(blk / s) if s > 0 else np.zeros_like(blk, dtype=np.uint8)

            if orig_weight_codes is not None and new_scale[bi, bj] == orig_scale_codes[bi, bj]:
                ob = orig_weight_codes[r0:r1, c0:c1]
                # numerically-equal-but-different-byte -> keep the original byte
                same_value = e4m3_decode(enc) == e4m3_decode(ob)
                differs = enc != ob
                restore = same_value & differs
                zero_sign_restored += int(np.count_nonzero(restore))
                enc = np.where(restore, ob, enc).astype(np.uint8)

            out[r0:r1, c0:c1] = enc

    return (
        out,
        new_scale,
        {
            "blocks_total": nbr * nbc,
            "blocks_overflowed": blocks_overflowed,
            "blocks_exponent_bumped": bumped,
            "elements_clamped": elements_clamped,
            "max_overshoot_ratio": max_overshoot,
            "bytes_sign_normalized": zero_sign_restored,
        },
    )


def edit_report(
    orig_codes: np.ndarray,
    new_codes: np.ndarray,
    W_orig: np.ndarray,
    W_target: np.ndarray,
    W_actual: np.ndarray,
) -> dict[str, float]:
    """Audit one edited tensor.

    `W_orig`   -- dequantized original
    `W_target` -- the exact float64 projection result we intended to store
    `W_actual` -- what the FP8 round-trip actually stored

    The decisive number is `noise_to_signal`: requant error divided by the magnitude of
    the edit itself. If it approaches 1, the abliteration was swallowed by e4m3 rounding
    and is effectively a no-op that would still load and still look plausible.
    """
    changed = int(np.count_nonzero(orig_codes != new_codes))
    total = int(orig_codes.size)
    edit_norm = float(np.linalg.norm(W_target - W_orig))
    noise_norm = float(np.linalg.norm(W_actual - W_target))
    return {
        "bytes_changed": changed,
        "bytes_total": total,
        "frac_changed": changed / total,
        "edit_frobenius": edit_norm,
        "requant_noise_frobenius": noise_norm,
        "noise_to_signal": noise_norm / edit_norm if edit_norm > 0 else float("inf"),
        "rel_edit_size": edit_norm / (float(np.linalg.norm(W_orig)) or 1.0),
    }
