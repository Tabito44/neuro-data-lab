"""Estimate participant-level reaction time modes in seconds."""
import numpy as np


def grid_fit(x):
    """Standard shifted-Rayleigh profile likelihood on a 10-ms d grid."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 10:
        raise ValueError(f"Only {len(x)} observations")
    max_d = np.floor((x.min() - 0.010 + 1e-12) / 0.010) * 0.010
    if max_d < 0:
        raise ValueError(f"Minimum RT {x.min()} is too small for the 10-ms margin")
    candidates = np.arange(0, max_d + 0.005, 0.010)
    best = None
    for d in candidates:
        y = x - d
        if np.any(y <= 0):
            continue
        b = float(np.sqrt(np.mean(y * y) / 2))
        nll = float(-np.sum(np.log(y) - 2 * np.log(b) - y * y / (2 * b * b)))
        if best is None or nll < best["NLL"]:
            best = {"d_s": float(d), "b_s": b, "peak_s": float(d + b), "NLL": nll}
    if best is None:
        raise RuntimeError("No valid grid candidate")
    best.update({"N": int(len(x)), "minimum_RT_s": float(x.min()),
                 "grid_candidates": int(len(candidates)), "grid_step_s": 0.010})
    return best
