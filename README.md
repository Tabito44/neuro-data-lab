# Neuro Data Lab

Can a statistical pipeline recover a signal when we know the answer?
Three small Python examples test that question with synthetic data.

![Simulated latency distribution, time-frequency power and cluster map](overview.png)

## tSMS behavioral analysis

[Explore the tSMS project](tsms/README.md) to see how scoring windows and trial weighting affect accuracy and response-time summaries. Includes a runnable simulation and three tests.

## Run

Use Python 3.12 or 3.13 in a fresh virtual environment.

    python -m pip install -r requirements.txt
    python demo.py

The script regenerates the figure and checks all three examples. No data downloads, notebooks or GPU required.

## Reading the panels

1. **Reaction times.** A shifted Rayleigh distribution has mode equal to shift plus scale. The fitter in [latency.py](latency.py) profiles the likelihood over a 10 ms grid, estimating scale analytically at each shift. The dashed line should fall within 30 ms of the known 440 ms mode. This example fits one simulated participant.
2. **Time-frequency analysis.** A 17 Hz burst is embedded in 48 noisy epochs with random phase. Averaging Morlet power across trials preserves the burst despite phase variation. Power is relative to a pre-event baseline from -600 to -200 ms. The peak near 350 ms should be within 2 Hz of the injected frequency.
3. **Paired cluster inference.** An independent simulation uses 24 paired difference maps. A two-sided sign-flip test uses 512 permutations and a pointwise cluster-forming threshold of p = .01. The outline marks clusters with corrected p < .05. The check requires recovery of over half the injected block. Cluster significance does not establish precise onset or individual site significance.

## Scope

The latency fitter is extracted from a research analysis script. The other examples are simplified demonstrations of neuroscience methods. The sites form a line rather than a cortical mesh. All examples use a fixed random seed. These checks illustrate recovery under specific assumptions, not validation on human data.
