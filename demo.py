"""Reproducible synthetic examples. Run with python demo.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy import sparse, stats

from latency import grid_fit


def beta_power(rng):
    """Average Morlet power over synthetic 200 Hz epochs."""
    t = np.arange(-200, 300) / 200
    signal = rng.normal(size=(48, 1, len(t)))
    envelope = np.exp(-0.5 * ((t - 0.35) / 0.11)**2)
    signal += envelope * np.sin(2 * np.pi * 17 * t + rng.uniform(0, 6.28, (48, 1, 1)))
    freq = np.arange(8, 31)
    power = mne.time_frequency.tfr_array_morlet(
        signal, 200, freq, n_cycles=5, output="power", verbose=False
    ).mean(axis=(0, 1))
    baseline = power[:, (t >= -0.6) & (t < -0.2)].mean(axis=1, keepdims=True)
    return t, freq, 10 * np.log10(power / baseline)


def cluster_test(difference):
    """Two-sided sign flips on paired differences, with linear spatial adjacency."""
    n, _, sites = difference.shape
    adjacency = sparse.diags([1, 1], [-1, 1], shape=(sites, sites), format="csr")
    observed, clusters, pvals, _ = mne.stats.spatio_temporal_cluster_1samp_test(
        difference, threshold=stats.t.ppf(0.995, n - 1), n_permutations=512,
        tail=0, adjacency=adjacency, seed=42, max_step=1, out_type="indices",
        n_jobs=1, verbose=False
    )
    mask = np.zeros_like(observed, dtype=bool)
    for indices, p in zip(clusters, pvals):
        if p < 0.05:
            mask[indices] = True
    return observed, mask


def main():
    rng = np.random.default_rng(42)
    rt = 0.25 + rng.rayleigh(0.19, 1200)
    fit = grid_fit(rt)
    t, freq, db = beta_power(rng)
    diff = rng.normal(size=(24, 60, 12))
    diff[:, 22:36, 4:8] += 1.2
    observed, mask = cluster_test(diff)

    assert abs(fit["peak_s"] - 0.44) < 0.03
    assert abs(freq[db[:, np.argmin(abs(t - 0.35))].argmax()] - 17) <= 2
    assert mask[22:36, 4:8].mean() > 0.5

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    a, b, c = axes
    a.hist(rt, bins=32, density=True, color="#99cfc9")
    x = np.linspace(0.1, 1.1, 400)
    a.plot(x, stats.rayleigh.pdf(x, loc=fit["d_s"], scale=fit["b_s"]), color="#163753")
    a.axvline(fit["peak_s"], ls="--", color="#b34f28", label=f"Mode {fit['peak_s']:.3f} s")
    a.legend(frameon=False)
    a.set(title="01   Reaction times", xlabel="Seconds", ylabel="Density")
    im = b.pcolormesh(t, freq, db, shading="auto", cmap="magma", vmin=-3, vmax=10)
    b.set(title="02   Morlet power", xlabel="Seconds", ylabel="Hz", xlim=(-0.6, 1))
    fig.colorbar(im, ax=b, label="dB")
    im = c.imshow(observed.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-7, vmax=7)
    c.contour(mask.T, levels=[0.5], colors="black", linewidths=1)
    c.set(title="03   Cluster test", xlabel="Time bin", ylabel="Site")
    fig.colorbar(im, ax=c, label="t")
    fig.suptitle("Synthetic data  /  signal recovery", fontweight="bold")
    fig.savefig(Path(__file__).with_name("overview.png"), dpi=150)
    print("All three recovery checks passed.")


if __name__ == "__main__":
    main()
