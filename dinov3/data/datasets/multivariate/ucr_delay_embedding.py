# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
import os
from enum import Enum
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from aeon.datasets import load_classification
from PIL import Image
from torch.utils.data import Dataset


class _Split(Enum):
    TRAIN = "train"
    TEST = "test"


def clean_series(x: np.ndarray) -> np.ndarray:
    """Strip non-finite padding from the ends and interpolate interior gaps.

    UCR stores variable-length problems padded to a common width with NaN (the
    gesture/PLAID sets are 48-76% padding), and a few sets (DodgerLoop*,
    MelbournePedestrian) carry genuinely missing sensor readings mid-series.
    Both must be removed before rendering: the Morlet transform is FFT-based, so
    a single NaN makes *every* coefficient NaN and the scalogram collapses to a
    uniform image.

    Ends are trimmed (recovering the true series length) while interior gaps are
    linearly interpolated -- dropping interior samples instead would splice
    across a time gap and inject a spurious discontinuity into the scalogram.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros(0, dtype=np.float64)
    first = int(finite.argmax())
    last = finite.size - int(finite[::-1].argmax())
    x, finite = x[first:last], finite[first:last]
    if not finite.all():
        idx = np.arange(x.size, dtype=np.float64)
        x = np.interp(idx, idx[finite], x[finite])
    return x


def peak_phase_field(coeff: np.ndarray) -> np.ndarray:
    """Peak-referenced phase: |W| kept, the angle of every pixel replaced by the angle of W at the |W| peak of its
    time basin (per scale row; basins split at the local minima of |W| along time).

    Raw Re/Im show phase as stripes at the carrier frequency, and what separates a cos-burst from a sin-burst is
    where those stripes sit RELATIVE TO the magnitude blob -- a few-pixel, position-entangled pattern that DINOv3
    does not read (tools/stage_cnn_synth.py). The angle AT THE PEAK of an analytic wavelet response is that
    relative phase itself (cos burst 0, sin burst -90 deg, negated burst 180 deg) and does not depend on where the
    event sits, so painting it over the event's whole basin turns the stripes into one flat colour per event.
    The peak position is refined to sub-sample precision (parabola through |W|) and the angle moved there with the
    local phase rate, so fast scales are not biased by the column grid.
    """
    mag = np.abs(coeff)
    H, Wd = mag.shape
    inf = np.full((H, 1), np.inf)
    left = np.concatenate([inf, mag[:, :-1]], 1)
    right = np.concatenate([mag[:, 1:], inf], 1)
    lab = np.cumsum((mag <= left) & (mag < right), 1) + (np.arange(H) * (Wd + 1))[:, None]
    flab, fmag = lab.ravel(), mag.ravel()
    order = np.lexsort((-fmag, flab))  # by basin, then by |W| descending
    first = np.ones(order.size, dtype=bool)
    first[1:] = flab[order][1:] != flab[order][:-1]
    peak = order[first]  # flat index of each basin's maximum, in basin order
    r, c = np.divmod(peak, Wd)
    cl, cr = np.clip(c - 1, 0, Wd - 1), np.clip(c + 1, 0, Wd - 1)
    m0, ml, mr = mag[r, c], mag[r, cl], mag[r, cr]
    den = ml - 2.0 * m0 + mr
    delta = np.clip(np.where(np.abs(den) > 1e-12, 0.5 * (ml - mr) / np.where(den == 0, 1.0, den), 0.0), -0.5, 0.5)
    rate = np.angle(coeff[r, cr] * np.conj(coeff[r, cl])) / np.maximum(cr - cl, 1)
    psi = np.angle(coeff[r, c]) + rate * delta
    psi_full = psi[np.searchsorted(flab[peak], flab)].reshape(H, Wd)
    return mag * np.exp(1j * psi_full)


def resample_analytic_spectrum(spec: np.ndarray, n: int, width: int) -> np.ndarray:
    """Band-limited resampling of an analytic field, done in the frequency domain.

    `spec` is (H, n): the DFT of the complex CWT coefficient field, i.e.
    `fft(x) * psi_hat`. Because psi_hat is analytic (zero for omega <= 0), the
    whole spectrum lives in the non-negative bins, so resampling to `width`
    columns is just truncation (n > width) or zero-padding (n < width) of those
    bins followed by an inverse FFT, with a width/n amplitude correction.

    This replaces interpolating the *output* with np.interp, which is only valid
    for the smooth magnitude field: Re/Im oscillate at the carrier frequency and
    np.interp aliases them for n > width. Doing it here also keeps `scales` in
    native sample units, so row k means exactly what it means without resampling.
    No new periodicity assumption is introduced -- the CWT above is already a
    circular FFT convolution.
    """
    height = spec.shape[0]
    out = np.zeros((height, width), dtype=np.complex128)
    keep = min(n, width) // 2 + 1
    out[:, :keep] = spec[:, :keep]
    return np.fft.ifft(out, axis=1) * (float(width) / float(n))


SCALE_SPACINGS = ("log", "linear", "hybrid")


STFT_WINDOW_FRAC = 1.0 / 8.0  # image_mode="stft": Gaussian window length (+-3 sigma) as a fraction of the series


def stft_filters(n: int, height: int, omega: np.ndarray, width: int) -> np.ndarray:
    """(height, n) frequency responses of a Gaussian-window STFT (Gabor transform) for image_mode="stft".

    Same machinery as the Morlet scalogram -- complex band-pass filters applied in the frequency domain, analytic
    (positive frequencies only, so DC drops out) -- with the one property that defines an STFT: every row uses the
    SAME window, so time and frequency resolution are fixed instead of adapting per frequency. The window spans
    +-3 sigma = n * STFT_WINDOW_FRAC samples (sigma >= 2 samples).

    Rows are LINEARLY spaced centre frequencies from 2 cycles per series up to the fastest oscillation the image can
    hold: min(n, width) / 2 cycles per series. The renderer resamples the coefficient field to `width` columns on
    its spectrum (resample_analytic_spectrum), which removes anything faster, so rows above that limit would be
    blank. Ordered high -> low like the Morlet rows, so the final row flip puts low frequencies at the top.
    """
    sigma = max(2.0, n * STFT_WINDOW_FRAC / 6.0)
    top = 2.0 * np.pi * (min(n, width) / 2.0) / n  # rad/sample: min(n, width)/2 cycles per series
    centres = np.linspace(top, 2.0 * np.pi * 2.0 / max(n, 4), num=height)  # (H,), high -> low
    psi_hat = np.exp(-0.5 * (sigma * (omega[None, :] - centres[:, None])) ** 2)
    return psi_hat * (omega[None, :] > 0.0)


def morlet_scales(
    n: int, height: int, spacing: str = "log", hybrid_alpha: float = 0.5, max_cycles: float = 0.0
) -> np.ndarray:
    """The `height` wavelet scales spanning ~2 samples (Nyquist) to the series length.

    "log" (the default, and what every run before 2026-09-03 used) is geometric:
    constant relative bandwidth, so every octave gets the same number of rows.
    That is the standard choice for a scalogram, but it spends most of its rows on
    the fastest scales -- with n=2000 and height=256, half the rows sit below scale
    45 -- and leaves slow structure coarsely sampled. The datasets this fork loses
    on (the electricity-device family, whose class is a duty cycle) live at exactly
    those slow scales.

    "linear" is the opposite extreme: uniform absolute resolution, dense at slow
    scales and unable to resolve neighbouring fast ones.

    "hybrid" interpolates between them in LOG space,
    `exp((1 - alpha) * log(geometric) + alpha * log(linear))`, i.e. a weighted
    geometric mean. An arithmetic blend does not work here: linspace values dwarf
    geomspace ones through the middle of the range (at the midpoint of n=2000,
    1001 vs 63), so `0.5*lin + 0.5*geo` is already 94% linear. In log space
    alpha genuinely means "fraction of the way from geometric to linear".
    Both components are strictly increasing and the geometric mean of two
    increasing positive sequences is increasing, so the blend is monotone --
    required, or the rows would not be ordered by frequency.
    """
    lo, hi = 2.0, max(4.0, float(n))
    if max_cycles > 0:  # zoom: the fastest row resolves at most `max_cycles` cycles per series
        lo = min(max(lo, n / max_cycles), hi / 2)
    if spacing == "log":
        return np.geomspace(lo, hi, num=height)
    if spacing == "linear":
        return np.linspace(lo, hi, num=height)
    if spacing == "hybrid":
        a = float(hybrid_alpha)
        if not 0.0 <= a <= 1.0:
            raise ValueError(f"scale_hybrid_alpha must be in [0, 1], got {a}")
        lin = np.linspace(lo, hi, num=height)
        geo = np.geomspace(lo, hi, num=height)
        return np.exp((1.0 - a) * np.log(geo) + a * np.log(lin))
    raise ValueError(f"scale_spacing must be one of {SCALE_SPACINGS}, got {spacing!r}")


def magnitude_band_2d(x: np.ndarray, vmin: float, vmax: float, rows: int, width: int, patches: int) -> np.ndarray:
    """A (rows, width) strip in [0, 1] encoding the RAW series' level and spread over time.

    The scalogram below it is blind to both: the analytic filter drops DC (the mean) and
    the per-image contrast stretch removes amplitude, so `x` and `a*x + b` render alike.
    This strip is the way that information reaches the encoder instead of being bolted
    onto the classifier -- the ViT's self-attention can then weight it per dataset, which
    a linear head appended after the encoder cannot. It mirrors MantisV2's patch-wise
    statistics branch (arXiv 2602.17868 sec. 2): `patches` contiguous patches of the raw
    series, each contributing its mean and standard deviation.

    Encoding, top half = mean, bottom half = log spread:
      mean  -> 0.5 + 0.5 * (patch_mean - centre) / r, clipped   (dataset min -> 0, max -> 1)
      std   -> (log10(patch_std / r) + 3) / 3, clipped          (3 decades below the range)
    where `r = vmax - vmin` and `centre = (vmin + vmax) / 2` are the DATASET's channel
    range, the same constants the scalogram divides by. Using the dataset range rather
    than a per-series one is the whole point: it keeps differences BETWEEN series of one
    dataset (which is where the label lives) while staying comparable across datasets.
    """
    rows = int(rows)
    width = int(width)
    patches = max(1, int(patches))
    band = np.full((rows, width), 0.5, dtype=np.float32)
    if rows <= 0 or width <= 0:
        return band[:0] if rows <= 0 else band

    finite = np.asarray(x, dtype=np.float64).ravel()
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return band

    r = float(vmax - vmin)
    if not np.isfinite(r) or r <= 0.0:
        r = 1.0
    centre = 0.5 * (float(vmin) + float(vmax))

    means = np.empty(patches, dtype=np.float64)
    spreads = np.empty(patches, dtype=np.float64)
    for i, part in enumerate(np.array_split(finite, patches)):
        if part.size == 0:
            means[i], spreads[i] = 0.5, 0.0
            continue
        means[i] = np.clip(0.5 + 0.5 * (part.mean() - centre) / r, 0.0, 1.0)
        std = max(float(part.std()), 1e-300)
        spreads[i] = np.clip((np.log10(std / r) + 3.0) / 3.0, 0.0, 1.0)

    # Each patch owns a contiguous block of columns, so the strip stays time-aligned with
    # the scalogram underneath it and a time-axis crop cuts both consistently.
    edges = np.linspace(0, width, num=patches + 1, dtype=int)
    split = rows // 2
    for i in range(patches):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        band[:split, lo:hi] = means[i]
        band[split:, lo:hi] = spreads[i]
    return band


def spectrum_strip_2d(x: np.ndarray, rows: int, width: int, decades: float = 2.0) -> np.ndarray:
    """A (rows, width) strip in [0, 1]: the whole series' |FFT| at fine frequency resolution.

    The w0=6 Morlet rows are constant-Q, so neighbouring frequencies blur together -- which is
    exactly what loses the Pig datasets (52 classes told apart by a fine spectral fingerprint:
    a plain |rfft| linear probe gets PigCVP 73% vs the scalogram's 47%). This strip gives the
    encoder that fingerprint without giving up the scalogram's time resolution.

    Same recipe as that probe (tools/gap_probe.py "spectrum"): resample the series to 2*width
    points, z-normalise, |rfft|, and keep bins 1..width -- column k is k cycles per series, so
    the axis means the same thing at every length. Encoded on a log scale relative to the
    series' own peak (`decades` below it -> 0). Every row repeats the same values. decades=2
    matches raw |rfft| on Pig (strip-only LR, uint8: PigCVP 74 / Airway 26 / Art 66 vs 73/27/66);
    3 decades loses it (60/24/55) -- the fingerprint lives in the top two decades.
    """
    rows, width = int(rows), int(width)
    strip = np.zeros((max(rows, 0), max(width, 0)), dtype=np.float32)
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if rows <= 0 or width <= 0 or v.size < 2:
        return strip
    r = np.interp(np.linspace(0.0, 1.0, 2 * width), np.linspace(0.0, 1.0, v.size), v)
    sd = r.std()
    if not np.isfinite(sd) or sd <= 0.0:
        return strip
    mag = np.abs(np.fft.rfft((r - r.mean()) / sd))[1 : width + 1]
    peak = mag.max()
    if peak <= 0.0:
        return strip
    strip[:] = np.clip(1.0 + np.log10(np.maximum(mag / peak, 1e-300)) / decades, 0.0, 1.0)
    return strip


def waveform_strip_2d(x: np.ndarray, rows: int, width: int) -> np.ndarray:
    """A (rows, width) strip in [0, 1]: the raw waveform as a filled, antialiased area plot.

    The scalogram keeps where energy sits but not the waveform's shape -- the phase alignment
    of harmonics that makes each heartbeat look the way it does. That shape is what MantisV2
    reads on the Pig sets (Fourier phase scrambling costs it 30-46 pts, DINO 9-15), and a
    random-conv probe on the raw series at 224 samples gets PigCVP 82 / Art 93 against 62 / 60
    on the rendered image. Column t is the series resampled to `width` points, so the strip is
    time-aligned with the scalogram and BandAwareResizedCrop slices both to the same window.

    Min-max scaled per series (level and spread already live in the magnitude band); a column
    at value v fills the bottom v*rows rows, the boundary pixel fractionally, so the height is
    continuous rather than quantised to `rows` levels.
    """
    rows, width = int(rows), int(width)
    strip = np.zeros((max(rows, 0), max(width, 0)), dtype=np.float32)
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if rows <= 0 or width <= 0 or v.size < 2:
        return strip
    r = np.interp(np.linspace(0.0, 1.0, width), np.linspace(0.0, 1.0, v.size), v)
    span = r.max() - r.min()
    h = (r - r.min()) / span * rows if span > 0 else np.full(width, 0.5 * rows)
    above_bottom = np.arange(rows)[::-1, None] + 0.0  # row index counted from the bottom
    strip[:] = np.clip(h[None, :] - above_bottom, 0.0, 1.0)
    return strip


def wrapped_waveform_2d(
    x: np.ndarray, height: int, width: int, samples_per_row: int = 250, max_rows: int = 8, thick: float = 2.0
) -> np.ndarray:
    """A (height, width) body in [0, 1]: the raw waveform as a 2px antialiased line, wrapped into
    k = clip(round(len / samples_per_row), 1, max_rows) stacked rows like lines of text.

    One line across the image squeezes a 2000-sample PigCVP series to ~9 samples per pixel, so a
    heartbeat is smaller than one 16px patch and DINO cannot read its shape. Wrapping keeps about
    one sample per pixel: zero-shot, pretrained DINOv3 goes PigCVP 56 -> 73 and PigArtPressure
    74 -> 89 with 8 rows. Short series stay one row -- wrapping 84 samples into 8 rows only
    stretches them (MoteStrain 84 -> 67). All rows share one y-scale (min-max over the series),
    so the level drift between segments is kept; leftover rows at the bottom stay black.
    """
    height, width = int(height), int(width)
    out = np.zeros((max(height, 0), max(width, 0)), dtype=np.float32)
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if height <= 0 or width <= 0 or v.size < 2:
        return out
    k = int(np.clip(round(v.size / max(int(samples_per_row), 1)), 1, max(int(max_rows), 1)))
    rows = height // k
    r = np.interp(np.linspace(0.0, 1.0, k * width), np.linspace(0.0, 1.0, v.size), v)
    span = r.max() - r.min()
    r = (r - r.min()) / span if span > 0 else np.full_like(r, 0.5)
    yy = np.arange(rows)[::-1, None] + 0.0  # row index counted from the bottom of the segment
    for i in range(k):
        h = r[i * width : (i + 1) * width] * (rows - 1)
        nxt = np.r_[h[1:], h[-1]]  # join each column to the next, so steep edges stay connected
        lo = np.minimum(h, nxt)[None, :] - thick / 2
        hi = np.maximum(h, nxt)[None, :] + thick / 2
        out[i * rows : (i + 1) * rows] = np.clip(np.minimum(yy - lo + 1, hi - yy + 1), 0.0, 1.0)
    return out


IMAGENTIME_MODES = ("it_delay", "it_stft")
# One line-plot image per series (no windows): the whole series, or 2x2 tiles of its quarters.
LINE_MODES = ("line", "line_tile", "line_ds")
# TiViT (arXiv 2506.08641) folded image: overlapping segments stacked as rows, grayscale.
TIVIT_MODES = ("tivit",)
# Modes that render the whole square image themselves (no stats band on top).
FULL_IMAGE_MODES = (*IMAGENTIME_MODES, *LINE_MODES, *TIVIT_MODES)


def tivit_fold_2d(x: np.ndarray, size: int) -> np.ndarray:
    """image_mode="tivit", as tools/tivit_ucr.py: robust scaling (x - Q2) / (Q3 - Q1), segments of P = int(sqrt(T))
    samples at stride S = max(1, int(0.1 P)) (replicate left-padding so (T - P) % S == 0) stacked as rows, per-image
    min-max to [0, 1], then ** 0.8, nearest resize to size x size (grayscale; replicated to 3 channels by the caller)."""
    x = np.asarray(x, dtype=np.float64)
    q1, med, q3 = np.percentile(x, (25, 50, 75))
    x = (x - med) / (q3 - q1 + 1e-5)
    p = max(1, int(np.sqrt(x.size)))
    stride = max(1, int(0.1 * p))
    x = np.pad(x, ((stride - (x.size - p) % stride) % stride, 0), mode="edge")
    img = np.lib.stride_tricks.sliding_window_view(x, p)[::stride]
    img = (img - img.min()) / (img.max() - img.min() + 1e-12)
    return _nearest_resize(img**0.8, size).astype(np.float32)


def _imagentime_side(length: int) -> int:
    """Native image side for the ImagenTime transforms: ~sqrt(L), so one image holds the whole series.
    ImagenTime picks (embedding, delay) / (n_fft, hop) per dataset for a near-square image; UCR mixes
    lengths 15..2844, so the side follows the length instead (L=24 -> 8, as their sine/stocks configs)."""
    return int(np.clip(np.ceil(np.sqrt(max(length, 1))), 8, 64))


def _nearest_resize(img: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbour upscale of the first two axes to size x size: every native cell stays a flat block."""
    rows = (np.arange(size) * img.shape[0] // size).clip(0, img.shape[0] - 1)
    cols = (np.arange(size) * img.shape[1] // size).clip(0, img.shape[1] - 1)
    return img[rows][:, cols]


def imagentime_delay_2d(x: np.ndarray, size: int) -> np.ndarray:
    """ImagenTime DelayEmbedder.ts_to_img for one series already scaled to [0, 1]: column i holds the
    raw samples x[i*m : i*m+n], the last partial column is zero-filled, the n x cols grid is zero-padded
    to a square, then upscaled to size x size. n = side, m chosen so the columns cover the series."""
    x = np.asarray(x, dtype=np.float32)
    n = _imagentime_side(x.size)
    m = max(1, int(np.ceil((x.size - n) / (n - 1)))) if x.size > n else 1
    cols, i = [], 0
    while i * m + n <= x.size:
        cols.append(x[i * m : i * m + n])
        i += 1
    if i * m != x.size and i * m + n > x.size:  # ImagenTime's "special case": the tail, zero-filled
        cols.append(np.pad(x[i * m :], (0, n - (x.size - i * m))))
    grid = np.stack(cols, axis=1)
    side = max(grid.shape)
    grid = np.pad(grid, ((0, side - grid.shape[0]), (0, side - grid.shape[1])))
    return _nearest_resize(grid, size)


def imagentime_stft_2d(x: np.ndarray, size: int) -> np.ndarray:
    """ImagenTime STFTEmbedder.ts_to_img for one series: torchaudio Spectrogram(n_fft, hop, center=True,
    power=None), i.e. a Hann-windowed complex STFT, rows = frequency bins (DC on top), cols = frames.
    n_fft = 2*side-1 gives `side` bins and hop ~ L/(side-1) gives ~`side` frames.

    ImagenTime min-max scales Re and Im PER BIN with train-set statistics, which gives every frequency row
    the full range (one scale for the whole image leaves everything above the lowest bins flat grey). One
    checkpoint must read every dataset here, so the per-bin scaling is done within the image: each row's
    Re and Im are divided by that row's max |S|, with 0 kept at mid-grey. The relative power of the bins,
    which that removes, goes in the first channel as log1p|S| over its image max.
    Returns (size, size, 3) in [0, 1] as [log1p|S|, Re, Im]."""
    x = np.asarray(x, dtype=np.float32)
    side = _imagentime_side(x.size)
    n_fft = 2 * side - 1
    hop = max(1, int(np.ceil(x.size / (side - 1))))
    t = torch.from_numpy(x)
    if t.numel() <= n_fft // 2:  # reflect padding needs L > n_fft // 2
        t = torch.nn.functional.pad(t, (0, n_fft // 2 + 1 - t.numel()))
    spec = torch.stft(
        t, n_fft, hop_length=hop, window=torch.hann_window(n_fft), center=True, pad_mode="reflect", return_complex=True
    ).numpy()
    mag = np.abs(spec)
    row_peak = mag.max(axis=1, keepdims=True)
    row_peak[row_peak <= 0] = 1.0
    power = np.log1p(mag / max(float(mag.max()), 1e-12) * 1e3)
    power = power / max(float(power.max()), 1e-12)
    rgb = np.stack([power, (spec.real / row_peak + 1) / 2, (spec.imag / row_peak + 1) / 2], axis=-1)
    return _nearest_resize(rgb.astype(np.float32), size)


def resample_line(v: np.ndarray, size: int, interp: str = "fft") -> np.ndarray:
    """Series -> `size` points for a line image. "fft" (scipy.signal.resample, the original) treats the
    series as periodic, so it rings at the ends and next to steps; "linear" (np.interp) has no ringing."""
    if interp == "linear":
        return np.interp(np.linspace(0.0, 1.0, size), np.linspace(0.0, 1.0, v.size), v)
    if interp != "fft":
        raise ValueError(f"line_interp must be 'fft' or 'linear', got {interp!r}")
    from scipy.signal import resample

    return resample(v, size)


def line_scaled_2d(x: np.ndarray, size: int, vmin: float, vmax: float, interp: str = "linear") -> np.ndarray:
    """image_mode="line_ds": the whole series as one 2px line like window_line_2d, but drawn against a FIXED value
    range [vmin, vmax] (the dataset's range at evaluation) instead of its own min/max, so a quiet series is drawn
    small and a high one high. Values outside the range are clipped to the image border."""
    size = int(size)
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.zeros((size, size), dtype=np.float32)
    r = resample_line(v, size, interp)
    span = float(vmax - vmin)
    if not np.isfinite(span) or span <= 0:
        lo_v = float(r.min())
        span, vmin = (float(r.max()) - lo_v) or 1.0, lo_v
    h = np.clip((r - vmin) / span, 0.0, 1.0) * (size - 1)
    nxt = np.r_[h[1:], h[-1]]
    lo, hi = np.minimum(h, nxt)[None] - 1, np.maximum(h, nxt)[None] + 1
    yy = np.arange(size)[::-1, None] + 0.0
    return np.clip(np.minimum(yy - lo + 1, hi - yy + 1), 0.0, 1.0).astype(np.float32)


def random_placement_range(x: np.ndarray, min_frac: float = 0.05) -> Tuple[float, float]:
    """Training-time stand-in for a dataset range (CauKer has none): a range in which the series covers a random
    fraction f ~ U(min_frac, 1) of the height at a random vertical offset. Matches UCR, where one series spans
    5-95% quantiles 0.09-0.84 (median 0.46) of its dataset's range. torch RNG, reseeded per DataLoader worker."""
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 1.0)
    span = (hi - lo) or 1.0
    f = min_frac + (1.0 - min_frac) * torch.rand(()).item()
    u = (1.0 - f) * torch.rand(()).item()
    vmin = lo - u * span / f
    return vmin, vmin + span / f


def line_body_2d(x: np.ndarray, height: int, width: int, interp: str = "linear") -> np.ndarray:
    """image_mode="line_band": the whole series as one 2px line, stretched to its own min/max like
    window_line_2d, but drawn in a (height, width) body so the 16-row stats band can sit on top (band_2d) and
    carry the level and spread the per-series stretch removes -- the wavelet image's recipe, for a line plot."""
    height, width = int(height), int(width)
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.zeros((height, width), dtype=np.float32)
    r = resample_line(v, width, interp)
    span = r.max() - r.min()
    h = (r - r.min()) / (span if span > 0 else 1) * (height - 1)
    nxt = np.r_[h[1:], h[-1]]
    lo, hi = np.minimum(h, nxt)[None] - 1, np.maximum(h, nxt)[None] + 1
    yy = np.arange(height)[::-1, None] + 0.0
    return np.clip(np.minimum(yy - lo + 1, hi - yy + 1), 0.0, 1.0).astype(np.float32)


def window_line_2d(x: np.ndarray, size: int, interp: str = "fft") -> np.ndarray:
    """A (size, size) image in [0, 1]: x (one window of a series) as a plain 2px antialiased line,
    min-max scaled, FFT-resampled to `size` columns -- no band, no scalogram.

    This is the image tools/window_probe.py --ov-view feeds the encoder for every overlapping
    224-sample window (same resample, same line), so training on it matches the eval view. Drawn
    at one sample per pixel a heartbeat spans several patches; zero-shot, pretrained DINOv3 with
    window-mean pooling reads PigCVP 87.5 / PigArtPressure 95.7 this way, against 56 / 74 for one
    line across the whole series.
    """
    size = int(size)
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.zeros((size, size), dtype=np.float32)
    r = resample_line(v, size, interp)
    span = r.max() - r.min()
    h = (r - r.min()) / (span if span > 0 else 1) * (size - 1)
    nxt = np.r_[h[1:], h[-1]]
    lo, hi = np.minimum(h, nxt)[None] - 1, np.maximum(h, nxt)[None] + 1
    yy = np.arange(size)[::-1, None] + 0.0
    return np.clip(np.minimum(yy - lo + 1, hi - yy + 1), 0.0, 1.0).astype(np.float32)


def line_tile_2d(x: np.ndarray, size: int, max_len: int = 224, interp: str = "fft") -> np.ndarray:
    """The whole series in ONE (size, size) image, as 2x2 tiles: its four consecutive quarters, each drawn
    like a window (window_line_2d, own min-max) in a (size/2, size/2) tile, read left-to-right, top-to-bottom.
    Twice the horizontal pixels of one line across the image (each pattern twice as wide), at half the
    height. A series of at most `max_len` samples is a single full-size line (as in the windows view)."""
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size <= max_len:
        return window_line_2d(v, size, interp)
    half = size // 2
    out = np.zeros((size, size), dtype=np.float32)
    for k, part in enumerate(np.array_split(v, 4)):
        r, c = divmod(k, 2)
        out[r * half : (r + 1) * half, c * half : (c + 1) * half] = window_line_2d(part, half, interp)
    # thin mid-grey cross between the tiles, so lines of neighbouring tiles do not run into each other
    out[half - 1 : half + 1, :] = 0.5
    out[:, half - 1 : half + 1] = 0.5
    return out


def band_2d(
    x: np.ndarray,
    vmin: float,
    vmax: float,
    rows: int,
    width: int,
    patches: int,
    spectrum_rows: int = 0,
    waveform_rows: int = 0,
) -> np.ndarray:
    """The full top band, top to bottom: magnitude strip, spectrum strip (spectrum_rows), waveform
    strip (waveform_rows).

    All share the band region, so BandAwareResizedCrop slices them together: the magnitude and
    waveform strips to the crop's time window, the spectrum strip to a frequency window -- each
    view sees a different part of it, so no view can copy a shared strip to win the DINO matching.
    """
    s = min(max(int(spectrum_rows), 0), int(rows))
    w = min(max(int(waveform_rows), 0), int(rows) - s)
    parts = [magnitude_band_2d(x, vmin, vmax, int(rows) - s - w, width, patches)]
    if s:
        parts.append(spectrum_strip_2d(x, s, width))
    if w:
        parts.append(waveform_strip_2d(x, w, width))
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


class UCRDelayEmbedding(Dataset):
    """UCR multivariate dataset turned into delay-embedded RGB images.

    One channel of one sample is treated as one 1D time-series.
    For an input of shape (N, C, T), this dataset yields N*C items.
    """

    Split = _Split

    def __init__(
        self,
        *,
        root: str,
        split: "UCRDelayEmbedding.Split" = _Split.TRAIN,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        base_height: int = 256,
        base_width: int = 256,
        embed_ratio: float = 0.6,
        embed_lmin: int = 48,
        embed_lmax: int = 192,
        image_mode: str = "delay",
        morlet_w0: float = 6.0,
        morlet_channels: str = "replicate",
        phasor_floor: float = 0.02,
        scale_mode: str = "dataset",
        scale_spacing: str = "log",
        scale_hybrid_alpha: float = 0.5,
        magnitude_band: int = 0,
        magnitude_band_patches: int = 32,
        soft_norm_alpha: float = 1.0,
        soft_norm_ref: float = 1.0,
        soft_norm_sample: int = 64,
        magnitude_power: float = 0.0,
        phase_power: float = 0.0,
        magnitude_power_lo: float = -1.0,
        magnitude_power_hi: float = -1.0,
        window_prob: float = 0.0,
        window_frac_min: float = 0.5,
        window_frac_max: float = 0.5,
        spectrum_rows: int = 0,
        waveform_rows: int = 0,
        wrap_prob: float = 0.0,
        pk_teacher=False,
        wrap_samples: int = 250,
        wrap_max_rows: int = 8,
        window_view_prob: float = 0.0,
        window_view_len: int = 224,
        line_view_prob: float = 0.0,
        line_interp: str = "fft",
        window_interp: Optional[str] = None,
        plain_line_crops: bool = False,
        window_ds: bool = False,
        amp_jitter: float = 0.0,
    ) -> None:
        if transforms is not None and (transform is not None or target_transform is not None):
            raise ValueError("Pass either transforms or (transform/target_transform), not both")

        image_mode = str(image_mode).lower()
        if image_mode not in ("delay", "morlet", "stft", "line_band", *FULL_IMAGE_MODES):  # incl. "tivit"
            raise ValueError(f"image_mode must be 'delay' or 'morlet', got {image_mode!r}")

        morlet_channels = str(morlet_channels).lower()
        if morlet_channels not in ("replicate", "phase", "phasor", "peakphase"):
            raise ValueError(
                f"morlet_channels must be 'replicate', 'phase', 'phasor' or 'peakphase', got {morlet_channels!r}"
            )

        # One entry per root, so a mixed corpus can scale each archive its own way.
        # A single value is broadcast to every root.
        scale_modes = [m.strip().lower() for m in str(scale_mode).split(",") if m.strip()]
        for m in scale_modes:
            if m not in ("dataset", "instance"):
                raise ValueError(f"scale_mode entries must be 'dataset' or 'instance', got {m!r}")
        if not scale_modes:
            raise ValueError("scale_mode must not be empty")

        self.root = root
        self.split = split
        self.transforms = transforms
        self.transform = transform
        self.target_transform = target_transform

        self._base_height = int(base_height)
        self._base_width = int(base_width)
        self._embed_ratio = float(embed_ratio)
        self._embed_lmin = int(embed_lmin)
        self._embed_lmax = int(embed_lmax)
        # Image rendering: "delay" = sliding-window delay embedding (default, original
        # behavior); "morlet" = FFT-based Morlet continuous-wavelet scalogram. Both emit
        # a fixed (base_height, base_width) image regardless of series length.
        self._image_mode = image_mode
        # Spacing law for the wavelet scale axis (the image's rows). "log" is the
        # historical behaviour; validate here rather than at render time so a typo
        # in the dataset spec fails at startup instead of silently mis-rendering.
        scale_spacing = str(scale_spacing).lower()
        if scale_spacing not in SCALE_SPACINGS:
            raise ValueError(f"scale_spacing must be one of {SCALE_SPACINGS}, got {scale_spacing!r}")
        self._scale_spacing = scale_spacing
        self._scale_hybrid_alpha = float(scale_hybrid_alpha)
        # magnitude_band = number of TOP rows reserved for the raw-scale strip (0 = off).
        # The scalogram is rendered into the remaining rows rather than being overwritten,
        # so no wavelet scale is lost -- the image keeps its declared height.
        self._magnitude_band = max(0, int(magnitude_band))
        if self._magnitude_band and self._image_mode in FULL_IMAGE_MODES:
            raise ValueError(f"image_mode={self._image_mode} renders the full square image; use magnitude_band=0")
        self._magnitude_band_patches = max(1, int(magnitude_band_patches))
        self._soft_norm_alpha = float(soft_norm_alpha)
        self._soft_norm_ref = float(soft_norm_ref)
        self._soft_norm_sample = max(1, int(soft_norm_sample))
        # 0.0 = log1p (historical). > 0 = |W| ** magnitude_power. See _morlet_scalogram_2d.
        self._magnitude_power = max(0.0, float(magnitude_power))
        # 0.0 = linear Re/Im (historical). > 0 = sign(x) * |x| ** phase_power.
        self._phase_power = max(0.0, float(phase_power))
        # "lo,hi" applies magnitude_power ONLY to datasets whose log1p rendering crushes
        # between lo% and hi% of body pixels to black; the rest keep log1p. Measured on
        # 128 datasets: the fix is worth +2.50pp inside 10-40% but -0.57 below 10% (nothing
        # was being crushed, so it only perturbs) and -2.03 above 40% (so much is black that
        # what gets lifted is mostly the noise floor). Applying it everywhere nets +0.32;
        # the band nets +0.56 cross-validated. Black % uses no labels and no test data, so
        # it can be measured on an unseen dataset before training.
        #
        # NOTE ON UNITS: the band was fitted against black % measured with the EVAL
        # renderer, which reads ~4.7pp HIGHER than this one (corr 0.98, mean offset
        # -4.69pp over 128 datasets). The fitted 10-40% band is therefore "7,37" here:
        # that reproduces the target selection on 97% of datasets and recovers +0.687
        # of the +0.692 it is worth, whereas passing "10,40" verbatim agrees on only
        # 90% and drops to +0.522. The eval renderer measures black % the SAME way as this
        # one, so it uses these bounds unshifted -- the offset is only vs the offline script.
        # Two plain floats rather than a "lo,hi" string: the dataset spec is passed as an
        # OmegaConf dotted override, which escapes commas, so a comma-bearing value arrives
        # mangled. Negative = rule off.
        self._magnitude_power_band: Optional[Tuple[float, float]] = None
        if float(magnitude_power_lo) >= 0.0 and float(magnitude_power_hi) > float(magnitude_power_lo):
            self._magnitude_power_band = (float(magnitude_power_lo), float(magnitude_power_hi))
        self._black_fracs: List[Optional[float]] = []
        if self._magnitude_band >= self._base_height:
            raise ValueError(
                f"magnitude_band ({self._magnitude_band}) must be smaller than base_height ({self._base_height})"
            )
        if not 0.0 <= self._scale_hybrid_alpha <= 1.0:
            raise ValueError(f"scale_hybrid_alpha must be in [0, 1], got {self._scale_hybrid_alpha}")
        self._morlet_w0 = float(morlet_w0)
        # Window views: with probability window_prob a sample is replaced by a random contiguous
        # window (window_frac_min..max of its cleaned length) and re-rendered at full image size --
        # the time zoom that the readout's W2 half-windows add (+0.8pp at C=1), learned in training.
        # The amplitude range (vmin/vmax) stays the full series' / dataset's, as at readout.
        if not 0.0 <= float(window_prob) <= 1.0:
            raise ValueError(f"window_prob must be in [0, 1], got {window_prob}")
        if not 0.0 < float(window_frac_min) <= float(window_frac_max) <= 1.0:
            raise ValueError(
                f"need 0 < window_frac_min <= window_frac_max <= 1, got {window_frac_min}, {window_frac_max}"
            )
        # Rows of the magnitude band given to the |FFT| spectrum strip (see band_2d); 0 = off.
        self._spectrum_rows = int(spectrum_rows)
        if self._spectrum_rows and not 0 < self._spectrum_rows < self._magnitude_band:
            raise ValueError(f"spectrum_rows ({spectrum_rows}) must be < magnitude_band ({self._magnitude_band})")
        self._waveform_rows = int(waveform_rows)
        if self._waveform_rows and not 0 < self._spectrum_rows + self._waveform_rows < self._magnitude_band:
            raise ValueError(
                f"spectrum_rows + waveform_rows ({self._spectrum_rows + self._waveform_rows}) must be < magnitude_band"
            )
        # Probability that an item's body is the wrapped raw waveform (wrapped_waveform_2d) instead
        # of the scalogram; the top band is the same either way, so BandAwareResizedCrop is unchanged.
        self._wrap_prob = float(wrap_prob)
        # Peak-phase teacher (dinov3/train/pk_distill.py): also render each series in morlet_channels="peakphase"
        # (positive) and a phase-rotated copy of it in peakphase (hard negative, with x's own magnitude band).
        self._pk_teacher = str(pk_teacher).lower() in ("1", "true", "yes")
        self._wrap_samples = int(wrap_samples)
        self._wrap_max_rows = int(wrap_max_rows)
        # Probability that an item is a random window_view_len-sample window drawn as a plain line
        # image (window_line_2d) -- the training side of window_probe.py's --ov-view.
        self._window_view_prob = float(window_view_prob)
        self._window_view_len = int(window_view_len)
        # With this probability an item is the WHOLE series as one line image (drawn like a window).
        # Drawn from the same uniform as window_view_prob, so the two views never overlap.
        self._line_view_prob = float(line_view_prob)
        # how line images (line modes, window and line views) resample the series: "fft" (original) or "linear"
        self._line_interp = str(line_interp)
        # windows view resampling; defaults to line_interp (lets a run match FFT-trained windows + linear lines)
        self._window_interp = str(window_interp) if window_interp else self._line_interp
        # window_ds: windows are drawn at a random size and height (stand-in for the dataset range they are drawn
        # against at evaluation, window_probe --ov-ds) instead of being stretched to the full height
        self._window_ds = bool(window_ds)
        # amp_jitter > 0 (training, with scale_mode=instance + soft_norm_alpha=0): every series gets a random gain
        # g ~ U(amp_jitter, 1) after its instance scaling, so against the corpus-wide brightness reference a quiet
        # series renders darker -- otherwise instance scaling makes every training series equally loud and a
        # dataset-level brightness would carry nothing to learn. The stats band sees the same gain.
        self._amp_jitter = float(amp_jitter)
        # plain_line_crops: window/line images get plain random crops (set by train.py as line_view_transform)
        # while wavelet images keep the band-aware crop -- the band crop stitched line plots at a fake seam
        self._plain_line_crops = bool(plain_line_crops)
        self.line_view_transform = None
        if self._window_view_prob + self._line_view_prob > 1.0:
            raise ValueError("window_view_prob + line_view_prob must be <= 1")
        self._window_prob = float(window_prob)
        self._window_frac = (float(window_frac_min), float(window_frac_max))
        # How a morlet scalogram fills the three RGB channels. "replicate" (default,
        # original behavior) copies log1p|W| into all three. "phase" packs
        # [log1p|W|, Re(W), Im(W)]: |W| is blind to signal direction (a rising and a
        # falling ramp differ by ~1e-15), and Re/Im restore it. See the notes on
        # _morlet_scalogram_2d -- "phase" also requires the channel-mixing color
        # augmentations to be off (crops.preserve_channel_semantics).
        self._morlet_channels = morlet_channels
        self._phasor_floor = float(phasor_floor)
        # Where the amplitude scale that _to_pil_image divides by comes from.
        # "dataset" (default, original behavior) uses the whole folder's channel
        # range: correct for a real archive, where one folder is one sensor in one
        # unit system. "instance" derives it from the single series instead, for
        # corpora with no shared unit system -- CauKer's per-series ranges span 8.6
        # orders of magnitude, so one folder-wide divisor pushes every series into
        # the regime where log1p is linear and stops compressing anything.
        self._scale_modes_arg = scale_modes
        self._scale_modes: List[str] = []

        self._datasets: List[str] = []
        self._data: List[np.ndarray] = []
        self._channel_mins: List[np.ndarray] = []
        self._channel_maxs: List[np.ndarray] = []
        self._soft_norm_refs: List[Optional[float]] = []
        self._index_map: List[Tuple[int, int, int]] | np.ndarray = []

        self._load_all_datasets()

    def _load_one_dataset(self, root: str, name: str, split_name: str) -> Optional[np.ndarray]:
        """Load one dataset folder as (N, C, T), or None if it is not readable.

        Two on-disk layouts are supported, chosen by what the folder contains:
        the UEA archives ship aeon `.ts`/`.arff` files, while the UCR_CLSA
        collection ships `{train,test}.pt` holding a (N, C, T) tensor. Detecting
        per folder rather than per root keeps a mixed root working.
        """
        pt_path = os.path.join(root, name, f"{split_name}.pt")
        if os.path.isfile(pt_path):
            try:
                import torch

                # mmap: ranks and workers share the file pages instead of each holding a copy (CauKer is 3.8 GB)
                return np.asarray(torch.load(pt_path, map_location="cpu", mmap=True)["samples"].numpy())
            except Exception:
                return None
        try:
            # load_equal_length=True is required: aeon defaults it to False, which
            # returns unequal-length problems (e.g. CharacterTrajectories) as a list
            # of variable-length arrays, and np.asarray() below then raises on the
            # ragged input. The equal-length variant is what this dataset expects.
            x, _ = load_classification(name, extract_path=root, split=split_name, load_equal_length=True)
            return np.asarray(x)
        except Exception:
            return None

    def _load_all_datasets(self) -> None:
        # `root` may be a comma-separated list so several archives can be merged
        # into one pre-training corpus. A dataset name appearing in more than one
        # root is taken from the first, since loading both would train on two
        # different versions of the same problem under one name.
        roots = [r.strip() for r in str(self.root).split(",") if r.strip()]
        for r in roots:
            if not os.path.isdir(r):
                raise ValueError(f"root does not exist or is not a directory: {r}")

        if len(self._scale_modes_arg) == 1:
            root_modes = self._scale_modes_arg * len(roots)
        elif len(self._scale_modes_arg) == len(roots):
            root_modes = list(self._scale_modes_arg)
        else:
            raise ValueError(
                f"scale_mode has {len(self._scale_modes_arg)} entries but root has {len(roots)}; "
                "pass one value for all roots or one per root"
            )

        split_name = self.split.value
        seen: set = set()
        for root, root_mode in zip(roots, root_modes):
            dataset_folders = sorted(f for f in os.listdir(root) if os.path.isdir(os.path.join(root, f)))
            for name in dataset_folders:
                if name in seen:
                    continue
                x = self._load_one_dataset(root, name, split_name)
                if x is None or x.ndim < 3:
                    continue

                seen.add(name)
                dataset_idx = len(self._data)
                self._datasets.append(name)
                self._data.append(x)
                self._scale_modes.append(root_mode)

                # NaN-aware: padded datasets contain NaN, and a plain min/max would
                # return NaN, silently disabling the per-channel range normalization.
                mins = np.nanmin(x, axis=(0, 2)).astype(np.float32)
                maxs = np.nanmax(x, axis=(0, 2)).astype(np.float32)
                self._channel_mins.append(mins)
                self._channel_maxs.append(maxs)
                # soft_norm_alpha < 1 divides by a DATASET-level reference instead of each
                # image's own span. Computed lazily on first use (see _dataset_norm_ref):
                # it needs the scalogram, which is too expensive to build for every series here.
                self._soft_norm_refs.append(None)
                self._black_fracs.append(None)

                n_samples, n_channels = x.shape[0], x.shape[1]
                for i in range(n_samples):
                    for c in range(n_channels):
                        self._index_map.append((dataset_idx, i, c))

        if not self._index_map:
            raise RuntimeError(f"No usable datasets found under {self.root}")
        # one int64 array, not millions of tuples: dataloader workers touching tuple refcounts copy-on-write the
        # whole list into each worker, which grew a 2M-series CauKer run past its CPU memory in ~3.5h
        self._index_map = np.asarray(self._index_map, dtype=np.int64)

    def __len__(self) -> int:
        return len(self._index_map)

    def _delay_embed_2d(self, x: np.ndarray, height: int, width: int) -> np.ndarray:
        if x.ndim != 1:
            raise ValueError(f"Expected 1D time-series for delay embedding, got shape {x.shape}")
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {(height, width)}")

        if x.size == 0:
            x = np.zeros(height, dtype=np.float32)

        length = int(x.size)
        raw_l = int(math.floor(self._embed_ratio * length))
        l = min(self._embed_lmax, max(self._embed_lmin, raw_l))
        l = max(1, min(l, length))

        max_start = max(0, length - l)
        delay = (max_start / float(width - 1)) if width > 1 else 0.0

        out = np.empty((height, width), dtype=np.float32)
        for col in range(width):
            start = int(round(col * delay))
            if start > max_start:
                start = max_start

            window = x[start : start + l]
            if l == height:
                out[:, col] = window
            elif l == 1:
                out[:, col] = window[0]
            else:
                src = np.linspace(0.0, 1.0, num=l, dtype=np.float32)
                dst = np.linspace(0.0, 1.0, num=height, dtype=np.float32)
                out[:, col] = np.interp(dst, src, window).astype(np.float32)
        return out

    def _morlet_scalogram_2d(
        self,
        x: np.ndarray,
        vmin: float,
        vmax: float,
        height: int,
        width: int,
        norm_ref: Optional[float] = None,
        return_raw: bool = False,
        power_override: Optional[float] = None,
    ) -> np.ndarray:
        """FFT-based Morlet continuous-wavelet scalogram, resampled to (height, width).

        Rows are `height` geometrically-spaced scales (low frequency at top, high at
        bottom); columns are time resampled to `width`. Returns a float array in [0, 1]
        of shape (height, width) -- or (height, width, 3) when morlet_channels="phase"
        -- for any input length, mirroring _delay_embed_2d's fixed-size contract. Uses
        the Torrence & Compo (1998) frequency-domain Morlet so power is comparable
        across scales; magnitudes are log1p-compressed then per-image min-max
        normalized.

        In "phase" mode the two extra channels are Re(W) and Im(W), scaled by the
        SHARED factor max|W| into [-1, 1] and mapped to [0, 1] as 0.5 + 0.5*v. Shared,
        zero-anchored and symmetric on purpose: per-channel min-max would send zero to
        a different gray level in every image (making sign unlearnable) and would
        destroy the Re:Im ratio, which is the phase angle. Time resampling also moves
        into the frequency domain there -- see resample_analytic_spectrum.

        The ONLY input pre-processing that affects the output is dividing by the
        per-channel amplitude range (vmax - vmin): log1p below is not scale-invariant,
        so this puts every channel on a common footing. The delay renderer's vmin
        shift, [0, 1] clip, and an explicit mean-subtraction are all deliberately
        omitted -- the analytic (omega > 0) filter already removes any DC, so a shift
        is a no-op, and clipping would distort the waveform the wavelet sees.
        """
        if x.ndim != 1:
            raise ValueError(f"Expected 1D time-series for scalogram, got shape {x.shape}")
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {(height, width)}")

        x = np.asarray(x, dtype=np.float64).ravel()
        n = int(x.size)
        # "phasor" needs the same complex coefficient field as "phase" (and the same
        # frequency-domain time resampling); only the ch1/ch2 scaling differs.
        phase = self._morlet_channels in ("phase", "phasor", "peakphase")
        if n < 2:
            if not phase:
                return np.zeros((height, width), dtype=np.float32)
            # Zero magnitude, but the signed channels read zero at 0.5, not at 0.
            empty = np.zeros((height, width, 3), dtype=np.float32)
            empty[..., 1:] = 0.5
            return empty

        # Only the amplitude SCALE matters (log1p is not scale-invariant); the offset
        # does not, so divide by the per-channel range and skip the vmin shift.
        if vmax > vmin:
            x = x / (vmax - vmin)

        w0 = self._morlet_w0
        # Scales spanning ~2 samples (near Nyquist) up to the series length; the
        # spacing law is configurable (see morlet_scales).
        scales = morlet_scales(n, height, self._scale_spacing, self._scale_hybrid_alpha)  # (H,)

        xf = np.fft.fft(x)  # (n,)
        omega = 2.0 * np.pi * np.fft.fftfreq(n)  # angular frequency per sample (n,)

        sw = scales[:, None] * omega[None, :]  # (H, n)
        # Torrence & Compo normalized Morlet in the frequency domain; analytic
        # (Heaviside) so only positive frequencies contribute -- this also drops DC.
        norm = (np.pi**-0.25) * np.sqrt(2.0 * np.pi * scales)[:, None]  # (H, 1)
        psi_hat = norm * np.exp(-0.5 * (sw - w0) ** 2)
        psi_hat = psi_hat * (omega[None, :] > 0.0)
        if self._image_mode == "stft":  # same pipeline, fixed-window (Gabor) filters instead of Morlet
            psi_hat = stft_filters(n, height, omega, width)

        spec = xf[None, :] * psi_hat  # (H, n) spectrum of the complex coefficient field
        # In phase mode the columns are resampled here, on the spectrum, so the
        # oscillating Re/Im field is never passed through np.interp (which aliases it
        # for n > width). Magnitude-only mode keeps the original output-space interp.
        coeff = resample_analytic_spectrum(spec, n, width) if phase else np.fft.ifft(spec, axis=1)
        # magnitude_power = 0 keeps log1p (historical default); a value p > 0 uses |W|**p.
        #
        # log1p was chosen to "compress the large dynamic range", and the raw range IS
        # ~4e5 -- but after dividing the series by its channel range, |W| peaks near 0.9,
        # which sits in log1p's LINEAR regime, so it compresses almost nothing. Measured
        # over 8 datasets: log1p crushes 14.9% of every image to black (linear: 17.2%,
        # |W|**0.25: 0.0%) and reaches 6.09 bits of pixel entropy vs 7.30 for |W|**0.25.
        #
        # log1p is also the ONLY transform in this family that is not cancelled by the
        # per-image min-max stretch: a power law scales (c*a)**p = c**p * a**p and a pure
        # log offsets, both of which min-max removes exactly, whereas log1p interpolates
        # between the two so a series' amplitude changes the SHAPE of its scalogram.
        # Verified to machine precision: rendering a series at 1x and 2x gives identical
        # images under |W|**p and log|W|, but differs by up to 7% of full range under
        # log1p. That leak is why an alpha=1.0 checkpoint already decodes amplitude at
        # R2 = 0.91 (see NORM_ALPHA0_PER_DATASET.md), which made soft_norm_alpha=0
        # redundant. Set magnitude_power > 0 to remove the leak AND the black crush.
        mag_p = self._magnitude_power if power_override is None else float(power_override)
        if mag_p > 0.0:
            power = np.abs(coeff) ** mag_p
        else:
            power = np.log1p(np.abs(coeff))

        # Fail loudly. A non-finite input makes the whole FFT non-finite, and the
        # pmax > pmin test below would then be False -- returning a uniform image
        # and turning a data bug into plausible-looking accuracy numbers.
        if not np.isfinite(power).all():
            raise ValueError(f"non-finite scalogram for a length-{n} series; input was not passed through clean_series")

        if not phase and n != width:
            src = np.linspace(0.0, 1.0, num=n, dtype=np.float64)
            dst = np.linspace(0.0, 1.0, num=width, dtype=np.float64)
            power = np.stack([np.interp(dst, src, row) for row in power])

        # soft_norm_alpha blends the per-image stretch with a per-DATASET one:
        #   alpha = 1  -> (p - pmin)/(pmax - pmin), the original, which normalises amplitude away
        #   alpha = 0  -> p / dataset_pmax, so a loud series renders brighter than a quiet one
        # The stretch is why the scalogram is blind to amplitude at all (see magnitude_band_2d).
        # Encoding amplitude back into the PIXELS costs no image rows, unlike the band, which
        # always spends ~6% of the ViT's rows whatever the render height -- everything is
        # resized to crops.global_crops_size regardless.
        # The dataset-level reference is the channel range the series was already divided by
        # above, so `power`'s scale is comparable across series of one dataset by construction;
        # `_soft_norm_ref` is the log1p of that unit scale.
        if return_raw:
            return power

        pmin, pmax = float(power.min()), float(power.max())
        a = self._soft_norm_alpha
        if a >= 1.0:
            power = (power - pmin) / (pmax - pmin) if pmax > pmin else np.zeros_like(power)
        else:
            span = (pmax - pmin) if pmax > pmin else 1.0
            # norm_ref is the DATASET-level peak when one was estimated; falling back to the
            # constructor value (1.0 by default) reproduces the old, never-wired behaviour.
            if norm_ref is not None:
                # DATASET-level floor and span: every series of this dataset is mapped by the
                # SAME affine, so a loud series stays brighter than a quiet one -- which is
                # the comparison the per-image stretch destroys.
                r_lo, r_hi = norm_ref
                d_span = max(r_hi - r_lo, 1e-12)
                power = power - r_lo
                ref = d_span
            else:
                ref = self._soft_norm_ref if self._soft_norm_ref > 0 else span
            denom = (span**a) * (ref ** (1.0 - a))
            # No pmin shift here: the analytic filter already removed DC, so the image
            # floor is not a meaningful zero, and subtracting it would re-introduce a
            # per-image offset -- the very thing this branch exists to avoid.
            power = np.clip(power / max(denom, 1e-12), 0.0, 1.0)

        # High frequency (small scale) at the bottom, low frequency at the top.
        if not phase:
            return power[::-1, :].astype(np.float32)

        if self._morlet_channels == "peakphase":
            # Same |W|, but each pixel takes the angle W has at the |W| peak of its time basin (peak_phase_field):
            # one flat colour per event instead of Re/Im stripes. MUST match eval_ucr_clsa's branch.
            coeff = peak_phase_field(coeff)
        if self._morlet_channels == "phasor":
            # Unit phasor: cos(phi), sin(phi) -- direction, normalised by the LOCAL
            # magnitude instead of the global max. Raw Re/Im (mode "phase") divide by
            # max|W| over the whole image, so a single hot cell flattens everything
            # else toward gray: measured std of ch1 is only ~0.30x ch0's, and as low
            # as 0.007 on Computers. Dividing by |W| per cell keeps ch1/ch2 spanning
            # the full range everywhere, while staying sign-sensitive (cos(phi) flips
            # under x -> -x, unlike ANY function of |W|).
            #
            # Where |W| is negligible the angle is noise, so fade to 0.5 (= zero)
            # rather than amplifying it: the weight ramps in over [0, floor*max|W|].
            mag = np.abs(coeff)
            mmax = float(mag.max())
            if mmax > 0.0:
                floor = self._phasor_floor * mmax
                w = np.clip(mag / floor, 0.0, 1.0) if floor > 0 else np.ones_like(mag)
                safe = np.where(mag > 0.0, mag, 1.0)
                re = 0.5 + 0.5 * w * (coeff.real / safe)
                im = 0.5 + 0.5 * w * (coeff.imag / safe)
            else:
                re = np.full_like(power, 0.5)
                im = np.full_like(power, 0.5)
        else:
            # Signed channels: one shared divisor so gray 0.5 is zero in every image and
            # the Re:Im ratio (the phase angle) survives.
            #
            # phase_power applies the SAME expansion to Re/Im that magnitude_power applies
            # to |W|, but signed: sign(x) * |x|**p, which is symmetric about gray so zero
            # stays zero and the sign (the whole point of these channels) is preserved.
            # Without it these two channels are a plain linear divide by max|W|, so one hot
            # cell flattens the rest -- measured: their sd is ~1/3 of channel 0's and
            # 37-76% of their pixels sit within 4/255 of mid-gray, carrying nothing. That
            # is the same defect magnitude_power fixes for channel 0, untouched on 2 of 3
            # channels. 0.0 = linear (historical).
            denom = float(np.abs(coeff).max())
            if denom > 0.0:
                r_n = coeff.real / denom
                i_n = coeff.imag / denom
                if self._phase_power > 0.0:
                    r_n = np.sign(r_n) * (np.abs(r_n) ** self._phase_power)
                    i_n = np.sign(i_n) * (np.abs(i_n) ** self._phase_power)
                re = 0.5 + 0.5 * r_n
                im = 0.5 + 0.5 * i_n
            else:
                re = np.full_like(power, 0.5)
                im = np.full_like(power, 0.5)
        rgb = np.stack([power, re, im], axis=-1)
        return rgb[::-1, :, :].astype(np.float32)

    def _instance_scale(self, x: np.ndarray) -> Tuple[float, float]:
        """Per-series (vmin, vmax) for scale_mode="instance".

        Both renderers consume this pair as (vmax - vmin), so the divisor is what
        matters. Morlet gets the standard deviation: it only uses the pair as a
        scale (the offset is irrelevant -- the analytic wavelet drops DC), and std
        is insensitive to a lone spike, which a range would let flatten the rest of
        the series. This matches how Mantis normalizes the same synthetic corpus.
        Delay embedding maps values straight to brightness and needs a true
        interval, so it keeps min/max.

        A degenerate (constant) series yields vmax == vmin; both renderers already
        treat that as "no rescale", so it is safe rather than a divide-by-zero.
        """
        finite = np.asarray(x, dtype=np.float64).ravel()
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return 0.0, 0.0
        if self._image_mode in ("morlet", "stft"):
            return 0.0, float(finite.std())
        return float(finite.min()), float(finite.max())

    def _morlet_power_raw(self, x: np.ndarray, vmin: float, vmax: float, height: int, width: int) -> np.ndarray:
        """log1p|W| before any normalisation -- what _dataset_norm_ref takes its peak from."""
        return self._morlet_scalogram_2d(x, vmin, vmax, height, width, return_raw=True)

    def _dataset_black_frac(self, dataset_idx: int, channel_idx: int) -> float:
        """% of body pixels that log1p renders to 0 after the 8-bit round, for this dataset.

        Measured the same way for every dataset and cached, with a fixed RandomState so
        every dataloader worker computes the same value.
        """
        cached = self._black_fracs[dataset_idx]
        if cached is not None:
            return cached
        x_ds = self._data[dataset_idx]
        rs = np.random.RandomState(0)
        idx = rs.choice(x_ds.shape[0], size=min(x_ds.shape[0], 10), replace=False)
        vmin = float(self._channel_mins[dataset_idx][channel_idx])
        vmax = float(self._channel_maxs[dataset_idx][channel_idx])
        body_h = self._base_height - self._magnitude_band
        fr = []
        for i in idx:
            xi = clean_series(np.asarray(x_ds[i, channel_idx], dtype=np.float32))
            if xi.size < 8:
                continue
            img = self._morlet_scalogram_2d(xi, vmin, vmax, body_h, self._base_width, power_override=0.0)
            ch0 = img[..., 0] if img.ndim == 3 else img
            fr.append(float((np.round(255.0 * ch0) < 1).mean()) * 100.0)
        val = float(np.mean(fr)) if fr else 0.0
        self._black_fracs[dataset_idx] = val
        return val

    def _effective_power(self, dataset_idx: int, channel_idx: int) -> float:
        """magnitude_power for this dataset, after the band rule."""
        if self._magnitude_power <= 0.0 or self._magnitude_power_band is None:
            return self._magnitude_power
        lo, hi = self._magnitude_power_band
        return self._magnitude_power if lo <= self._dataset_black_frac(dataset_idx, channel_idx) < hi else 0.0

    def _dataset_norm_ref(self, dataset_idx: int, channel_idx: int) -> Tuple[float, float]:
        """One scalogram divisor shared by every series of this dataset.

        The per-image stretch (`soft_norm_alpha=1`) divides each image by its OWN span, so a
        loud series and a quiet one both come out peaking at 1.0 and are no longer comparable
        -- which is where the label lives. This returns a single reference so that ratio
        survives into the pixels. Estimated from a capped random sample (the scalogram of
        every series would cost a full pass over the corpus) and cached per dataset.
        """
        cached = self._soft_norm_refs[dataset_idx]
        if cached is not None:
            return cached
        x_ds = self._data[dataset_idx]
        n = x_ds.shape[0]
        rs = np.random.RandomState(0)
        idx = rs.choice(n, size=min(n, self._soft_norm_sample), replace=False)
        vmin = float(self._channel_mins[dataset_idx][channel_idx])
        vmax = float(self._channel_maxs[dataset_idx][channel_idx])
        body_h = self._base_height - self._magnitude_band
        peaks = []
        for i in idx:
            xi = clean_series(np.asarray(x_ds[i, channel_idx], dtype=np.float32))
            if xi.size < 2:
                continue
            raw = self._morlet_power_raw(xi, vmin, vmax, body_h, self._base_width)
            peaks.append((float(raw.min()), float(raw.max())))
        # A high percentile rather than the max: one outlier series would otherwise darken
        # the whole dataset. Values above it clip, which is why the branch clips to [0, 1].
        if not peaks:
            ref = (0.0, 1.0)
        else:
            # Percentiles rather than min/max: one outlier series would otherwise set the
            # scale for the whole dataset. Values outside clip, which the branch below allows.
            lo = float(np.percentile([p[0] for p in peaks], 1.0))
            hi = float(np.percentile([p[1] for p in peaks], 99.0))
            ref = (lo, hi) if np.isfinite(lo) and np.isfinite(hi) and hi > lo else (0.0, 1.0)
        self._soft_norm_refs[dataset_idx] = ref
        return ref

    def _to_pil_image(
        self,
        x: np.ndarray,
        vmin: float,
        vmax: float,
        norm_ref: Optional[float] = None,
        power_override: Optional[float] = None,
        wrap: bool = False,
    ) -> Image.Image:
        x_raw = np.asarray(x, dtype=np.float32)
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 1:
            x = np.squeeze(x)
            if x.ndim != 1:
                raise ValueError(f"Expected 1D time-series, got shape {x.shape}")

        # Applied for BOTH modes: NaN padding corrupts a band of the delay image
        # too, and keeping the two renderers on identically preprocessed input is
        # what makes a delay-vs-morlet comparison meaningful.
        x = clean_series(x).astype(np.float32)

        # The strip takes rows off the TOP; the renderer below fills what is left, so the
        # final image keeps base_height and no wavelet scale is dropped.
        body_height = self._base_height - self._magnitude_band

        if wrap:
            x2d = wrapped_waveform_2d(x, body_height, self._base_width, self._wrap_samples, self._wrap_max_rows)
        elif self._image_mode == "it_stft":
            x2d = imagentime_stft_2d(x, self._base_width)
        elif self._image_mode == "line":
            x2d = window_line_2d(x, self._base_width, self._line_interp)
        elif self._image_mode == "line_band":
            x2d = line_body_2d(x, body_height, self._base_width, self._line_interp)
        elif self._image_mode == "line_ds":
            # training corpus has no dataset range: place the series at a random size and height instead
            lo_r, hi_r = random_placement_range(x)
            x2d = line_scaled_2d(x, self._base_width, lo_r, hi_r, self._line_interp)
        elif self._image_mode == "line_tile":
            x2d = line_tile_2d(x, self._base_width, interp=self._line_interp)
        elif self._image_mode == "tivit":
            x2d = tivit_fold_2d(x, self._base_width)
        elif self._image_mode in ("morlet", "stft"):
            # Morlet applies its own single meaningful normalization (÷range); it needs
            # the raw signal plus the channel range, with no vmin shift and no clip.
            x2d = self._morlet_scalogram_2d(
                x, vmin, vmax, body_height, self._base_width, norm_ref=norm_ref, power_override=power_override
            )
        else:
            # Delay embedding maps values straight to pixel brightness, so it needs the
            # full [0, 1] normalization (shift + scale) and the clip.
            if vmax > vmin:
                x = (x - vmin) / (vmax - vmin)
            else:
                x = np.zeros_like(x)
            x = np.clip(x, 0.0, 1.0)
            if self._image_mode == "it_delay":
                x2d = imagentime_delay_2d(x, self._base_width)
            else:
                x2d = self._delay_embed_2d(x, body_height, self._base_width)

        if self._magnitude_band > 0:
            if self._image_mode == "line_band":
                # the training corpus has no dataset range (scale_mode=instance would make every band read "fills
                # its own range"): give the band the same random placement as line_ds, so its level and spread vary
                vmin, vmax = random_placement_range(x_raw)
            # Built from the series BEFORE any per-image normalization, which is the only
            # place the absolute level and spread still exist.
            band = band_2d(
                clean_series(np.asarray(x_raw, dtype=np.float32)),
                vmin,
                vmax,
                self._magnitude_band,
                self._base_width,
                self._magnitude_band_patches,
                self._spectrum_rows,
                self._waveform_rows,
            )
            if x2d.ndim == 3:
                band = np.repeat(band[:, :, None], x2d.shape[2], axis=2)
            x2d = np.concatenate([band, x2d], axis=0)

        img = (x2d * 255.0).astype(np.uint8)
        # morlet_channels="phase" already returns three distinct channels; every other
        # renderer returns one plane to replicate.
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        return Image.fromarray(img)

    def _window_view_image(self, x: np.ndarray) -> Image.Image:
        # torch RNG, not numpy: DataLoader reseeds torch per worker, numpy's global RNG is shared.
        x = clean_series(np.asarray(x, dtype=np.float32)).astype(np.float64)
        w = self._window_view_len
        if x.size > w:
            start = int(torch.randint(0, x.size - w + 1, ()).item())
            x = x[start : start + w]
        if self._window_ds:
            lo_r, hi_r = random_placement_range(x)
            img = (line_scaled_2d(x, self._base_width, lo_r, hi_r, self._window_interp) * 255.0).astype(np.uint8)
        else:
            img = (window_line_2d(x, self._base_width, self._window_interp) * 255.0).astype(np.uint8)
        if self._base_height != self._base_width:
            img = np.asarray(Image.fromarray(img).resize((self._base_width, self._base_height), Image.BICUBIC))
        return Image.fromarray(np.stack([img] * 3, axis=-1))

    def _line_view_image(self, x: np.ndarray) -> Image.Image:
        # the whole series as one line (image_mode="line" at eval renders the identical image)
        x = clean_series(np.asarray(x, dtype=np.float32)).astype(np.float64)
        img = (window_line_2d(x, self._base_width, self._line_interp) * 255.0).astype(np.uint8)
        return Image.fromarray(np.stack([img] * 3, axis=-1))

    def _random_window(self, x: np.ndarray, min_len: int = 16) -> np.ndarray:
        # torch RNG, not numpy: DataLoader reseeds torch per worker, numpy's global RNG is shared.
        x = clean_series(np.asarray(x, dtype=np.float32))
        lo, hi = self._window_frac
        frac = lo + (hi - lo) * torch.rand(()).item()
        n = max(min(min_len, x.size), int(round(frac * x.size)))
        start = int(torch.randint(0, x.size - n + 1, ()).item())
        return x[start : start + n]

    def _pk_teacher_images(self, x, vmin, vmax, norm_ref, power_override):
        """Peak-phase renders of x (positive) and of x_theta = phase_rotate(x, theta ~ U[90, 270] deg) (hard
        negative). x_theta has the same |W| (identical body R channel); only the flat phase colour differs. Its
        magnitude band (raw per-patch mean/std, which WOULD differ) is replaced by x's, so the pair differs in
        phase only."""
        from dinov3.data.augmentations import phase_rotate

        theta = np.deg2rad(90.0 + 180.0 * torch.rand(()).item())
        x_rot = phase_rotate(clean_series(np.asarray(x, dtype=np.float32)), theta).astype(np.float32)
        mode = self._morlet_channels
        self._morlet_channels = "peakphase"
        try:
            pos = self._to_pil_image(x, vmin, vmax, norm_ref=norm_ref, power_override=power_override)
            neg = self._to_pil_image(x_rot, vmin, vmax, norm_ref=norm_ref, power_override=power_override)
        finally:
            self._morlet_channels = mode
        if self._magnitude_band > 0:
            neg.paste(pos.crop((0, 0, pos.width, self._magnitude_band)), (0, 0))
        return pos, neg

    def __getitem__(self, index: int):
        dataset_idx, sample_idx, channel_idx = (int(v) for v in self._index_map[index])
        x_ds = self._data[dataset_idx]
        x = x_ds[sample_idx, channel_idx]

        if self._scale_modes[dataset_idx] == "instance":
            vmin, vmax = self._instance_scale(x)
            if self._amp_jitter > 0.0:
                g = self._amp_jitter + (1.0 - self._amp_jitter) * torch.rand(()).item()
                vmax = vmin + (vmax - vmin) / g
        else:
            mins = self._channel_mins[dataset_idx]
            maxs = self._channel_maxs[dataset_idx]
            vmin = float(mins[channel_idx])
            vmax = float(maxs[channel_idx])

        # The dataset-level reference only matters when the per-image stretch is softened;
        # at alpha >= 1 the stretch ignores it entirely, so skip the (cached) estimation.
        norm_ref = None
        if self._image_mode == "morlet" and self._soft_norm_alpha < 1.0:
            norm_ref = self._dataset_norm_ref(dataset_idx, channel_idx)
        power_override = None
        if self._image_mode == "morlet" and self._magnitude_power_band is not None:
            power_override = self._effective_power(dataset_idx, channel_idx)
        if self._window_prob > 0.0 and torch.rand(()).item() < self._window_prob:
            x = self._random_window(x)
        u = torch.rand(()).item() if (self._window_view_prob > 0.0 or self._line_view_prob > 0.0) else 1.0
        if u < self._window_view_prob + self._line_view_prob:
            image = self._window_view_image(x) if u < self._window_view_prob else self._line_view_image(x)
            target = 0
            if self.transforms is not None:
                return self.transforms((image, target))
            tf = self.line_view_transform or self.transform
            if tf is not None:
                image = tf(image)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return image, target
        wrap = self._wrap_prob > 0.0 and torch.rand(()).item() < self._wrap_prob
        image = self._to_pil_image(x, vmin, vmax, norm_ref=norm_ref, power_override=power_override, wrap=wrap)
        if not wrap:
            # The raw series rides along with the image (PIL info dict, never rendered), so the augmentation can
            # draw each crop's time span as a line plot for the line-teacher distillation (augmentations.py).
            image.info["series"] = np.asarray(x, dtype=np.float32)
            if self._pk_teacher:
                image.info["pk_pos"], image.info["pk_neg"] = self._pk_teacher_images(
                    x, vmin, vmax, norm_ref, power_override
                )
        target = 0

        if self.transforms is not None:
            return self.transforms((image, target))

        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return image, target
