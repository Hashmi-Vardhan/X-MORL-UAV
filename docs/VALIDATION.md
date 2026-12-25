# Validation record

The recorded run used CPython 3.12.16, CPU PyTorch 2.6.0, one PyTorch intra-op thread per training process, Linux x86-64 and the versions in [requirements.txt](../requirements.txt). The main training run used six parallel jobs. An independent clean-directory run used five jobs. The actor seeds were 11, 29 and 47. The preprocessing seed was 130.

## Checks completed

| Check | Observed result |
|---|---|
| Train 6 variants × 3 seeds with 36 updates of 96 episodes | 62,208 training episodes and 2,402,716 active transitions |
| Refit from scratch in a new directory | 18 actor files and the instrument file matched byte for byte |
| Replay all point-model and MuJoCo suites, then recompute the analyses | 30 matching files including the three city trace archives, training histories, per-trial CSVs and intervals. The latency report varied with system load. |
| Sensor intervention | Only three of 40 channels changed. Masked policies were invariant to the paired feature swap. |
| Group Shapley calculation | Vector additivity checked for the proposed and realized commands with absolute tolerance 4e-6 and NumPy's default relative tolerance |
| Segment validation | An independent separating-axis test checked the primary simulator's executed segments. An additional test generated 5,000 random segment and box configurations. |
| Real-arithmetic guard obligations | Six negated obligations were unsatisfiable. See [proof output](../results/proof.txt). |
| Automated tests | 16 passed on the archived run and the clean-directory run |
| Interactive replay | Playback, timeline, mission selection, single stepping and camera toggle checked in Chromium |
| Video | 39 seconds, H.264, 1280 × 800, 24 fps, 936 frames, silent |

Check the archived numerical files from the repository root with `sha256sum -c SHA256SUMS` on a checkout that preserves LF line endings. The manifest covers the archived models, results, paper and media. Regenerating figures, PDF metadata or videos may change file bytes. Recheck numerical arrays when using another platform.

## Interpretation limits

No guarantee of floating-point equivalence across operating systems is implied. The symbolic argument concerns the abstract guard over exact real numbers. The test suite exercises the implementation, including parallel segments, tangency, tunnelling and cases where the fallback fails. A safe hold can still cause a mission timeout. World coordinates are synthetic. The second engine uses independent dynamics with the same map and sensing abstractions. The manuscript and figures describe the fixed experiment reported here.
