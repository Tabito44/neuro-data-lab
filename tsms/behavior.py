"""Synthetic behavioral analysis for a tSMS task. All times are in seconds."""
import numpy as np
from scipy.stats import rayleigh

from latency import grid_fit


def score(rt, correct):
    """Return accuracy and the independent sample for latency fitting."""
    rt = np.asarray(rt, float)
    correct = np.asarray(correct, bool)
    if rt.ndim != 1 or rt.shape != correct.shape or not rt.size:
        raise ValueError("Expected two nonempty, aligned trial vectors")
    valid = (rt >= 0.150) & (rt <= 5.0)
    return np.mean(correct & valid), rt[correct & np.isfinite(rt) & (rt > 0)]


def fit_cell(times):
    """Use the shared grid search unless the support margin is impossible."""
    if len(times) < 10:
        raise ValueError("Demo requires at least ten usable responses per cell")
    if times.min() < 0.010:
        scale = np.sqrt(np.mean(times**2) / 2)
        return 0.0, scale, len(times)
    fit = grid_fit(times)
    return fit["d_s"], fit["b_s"], fit["N"]


def summarize(samples):
    """Contrast equal-person modes with a trial-weighted mixture mode."""
    shift, scale, count = np.array([fit_cell(x) for x in samples]).T
    weights = count / count.sum()
    # Beyond the last component mode every density is decreasing.
    grid = np.arange(0, max(shift + scale) + 0.001, 0.001)
    density = rayleigh.pdf(grid[:, None], loc=shift, scale=scale) @ weights
    x = np.sort(np.concatenate(samples))
    cdf = rayleigh.cdf(x[:, None], loc=shift, scale=scale) @ weights
    right = np.arange(1, len(x) + 1) / len(x)
    distance = max(np.max(right - cdf), np.max(cdf - right + 1 / len(x)))
    return np.mean(shift + scale), grid[density.argmax()], distance


def main():
    rng = np.random.default_rng(17)
    print("arm direction accuracy mean_mode_ms mixture_mode_ms KS_distance")
    for arm in ("A", "B"):
        shifts = rng.uniform(.18, .38, 20)
        for direction in ("forward", "reverse"):
            scores, samples = [], []
            for shift in shifts:
                rt = shift + rng.rayleigh(.25, 80)
                rt[0] = np.nan
                accuracy, sample = score(rt, rng.random(80) < .88)
                scores.append(accuracy)
                samples.append(sample)
            mean, mode, distance = summarize(samples)
            print(arm, direction, f"{np.mean(scores):.3f} {mean*1000:.1f} "
                  f"{mode*1000:.0f} {distance:.3f}")


if __name__ == "__main__":
    main()
