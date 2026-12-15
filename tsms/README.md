# tSMS behavioral analysis

How should a response count if the answer was correct but arrived too late?
This example adapts scoring and distribution fitting from a transcranial static magnetic stimulation (tSMS) project on judgments of video playback direction.

Run from the repository root after installing the shared requirements.

    python -m tsms.behavior
    python -m unittest tsms.test_behavior

## Two endpoints from the same trials

| Response | Accuracy contribution | Fit latency? |
| --- | --- | --- |
| Correct, 150 to 5000 ms inclusive | 1 | Yes |
| Correct, positive and finite but outside the window | 0 | Yes |
| Incorrect, missing or nonpositive latency | 0 | No |

Every trial remains in the accuracy denominator. Each participant and direction gets a shifted Rayleigh fit using the shared 10 ms grid. If the shortest latency is below 10 ms, the shift is fixed at zero. The demo requires ten usable responses per fit.

## Why report two modes?

The mean of individual modes gives each person equal weight. The peak of the mixture gives more weight to people with more usable trials and depends on the shape of their distributions. The weighting test changes only trial counts and shows that the two summaries can move independently.

The mixture mode is approximated on a 1 ms grid. KS distance describes the gap between the pooled empirical CDF and fitted mixture CDF. It is not a calibrated significance test.

All 6,400 trials are simulated with a fixed seed. Both arms use the same generating process. Any differences are sampling variation. This demonstration covers scoring and descriptive modeling only and reports no experimental findings.
