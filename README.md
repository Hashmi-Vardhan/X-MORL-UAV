# X-MORL for urban UAV navigation

**Explainable multi-objective reinforcement learning with group-gated attention**

What made a simulated drone change course? At 5 seconds in the flight below, **Route** had the largest input gate, **Wind** contributed most to the proposed correction, and **Clearance** had the largest reward weight. The safety controller overrode the proposal. This project records each of those decisions separately.

[Watch the 39 s flight comparison](https://github.com/Hashmi-Vardhan/X-MORL-UAV/raw/refs/heads/main/media/X-MORL-Flight.mp4) · [Download the offline flight viewer](https://github.com/Hashmi-Vardhan/X-MORL-UAV/raw/refs/heads/main/media/Flight-Lab.html) · [Read the paper](paper/X-MORL.pdf) · [Inspect the data](results/summary.csv)

[![Animated replay of a simulated flight with group gates, Shapley contributions and reward weights](media/preview.gif)](media/X-MORL-Flight.mp4)

## Try the experiment

**No installation needed for playback.** Save [Flight-Lab.html](media/Flight-Lab.html) using GitHub's download button and open it locally in a browser. All five example flights are embedded. Use the timeline, arrow keys and view toggle. Compare scene **20166** with seeds **11** and **47** at 5.0 s. The first vehicle recovers in one step. The second holds position 68 times and times out.

To fly a new simulated mission, use Python 3.12. The repository includes all trained models.

```bash
git clone https://github.com/Hashmi-Vardhan/X-MORL-UAV.git
cd X-MORL-UAV
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m xmorl --map 20166 --seed 11
python -m xmorl --map 20166 --seed 47
python -m xmorl --domain storm --map 30500 --seed 29 --csv my-flight.csv
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The Python commands are the same. The optional batch scripts use Bash.

## What the experiments found

| Held-out setting | Routes × trained seeds | Arrivals | Success | Collisions |
|---|---:|---:|---:|---:|
| Regular grids | 100 × 3 | 300 / 300 | 100.00% | 0 |
| 3D urban, 5–8 m/s wind caps | 200 × 3 | 599 / 600 | 99.83% | 0 |
| Storm, 8.75–14 m/s wind caps | 100 × 3 | 286 / 300 | 95.33% | 0 |
| MuJoCo, separate 100 Hz dynamics without the guard | 100 × 3 | 300 / 300 | 100.00% | 0 |

The first three rows use a map-based A* reference, a learned velocity and yaw-rate correction and an idealized safety guard. The reference planner runs on each new map. The **frozen policy** transfers from grid training without urban fine-tuning. Results condition on feasible plans. The primary 200 city maps required 245 candidate draws. The study makes no real-world flight or certification claim.

- **Uncertainty matters.** The scene-bootstrap 95% interval was 99.50–100% in cities and 91.33–98.33% in storms. A dependable lower bound of 95% in storms remains unproven.
- **Gates can mislead.** Across 24,304 city decisions, the largest gate matched the top Shapley contribution on 12.8% of steps on average per flight. With a training-mean reference, agreement was 13.6%. The gradient baseline reached 54.6% against zero-reference Shapley rankings.
- **Filtering helped under a designed shift.** Inverting synthetic colour features reduced unfiltered city success to 95.50%. Masking those features gave a 4.33 percentage-point improvement, below the proposed 15-point gain. The imposed shift is an artificial shortcut.
- **Other controllers sometimes did better.** Progress-only training reached 600/600 urban goals and used 35.40 energy units on average. X-MORL used 34.62. Uniform gates achieved 595/600. The difference in arrival rates from uniform gates is inconclusive.
- **A second plant changes the question.** On fresh MuJoCo maps, both X-MORL and the tracker alone completed all missions. Mean completion times were 23.46 s and 30.08 s respectively. These simulations retain ideal observations.

![Success across nine control settings with a 95 percent target line](media/success.png)

## What runs at each step

1. A route follower supplies a nominal velocity on an A* path. Analytic depth rays, motion, wind and signal estimates form five observation groups.
2. A mask learned from paired appearance interventions removes three nuisance channels. A variational autoencoder compresses the depth sweep.
3. Temporal attention uses three frames. A learned gate reweights each group's embedding before a PPO actor proposes a residual action.
4. A separate network, fitted to operator preferences, weights progress, clearance, energy, stability and coverage rewards during training.
5. The guard checks the entire proposed segment against inflated buildings. It can choose a reference step or hold. In the audit, all 32 input coalitions are evaluated before and after this decision.

![Intervention example showing gate values, attribution magnitudes and position](media/intervention.png)

## Reproduce and inspect

| Goal | Command |
|---|---|
| Test the implementation and stored outputs | `python -m pytest -q` |
| Check six real-arithmetic guard obligations | `python -m xmorl.proof` |
| Export an archived city flight to CSV | `python -m xmorl.replay --scene 20113 --seed 47` |
| Run primary evaluation on the checkpoints | `python -m xmorl.evaluate city` |
| Run the independent rigid-body experiment | `python -m xmorl.physics` |
| Regenerate results, figures and paper from checkpoints | `bash reproduce.sh` |
| Refit the instruments and all policies before evaluation | `JOBS=3 bash reproduce.sh --retrain` |
| Regenerate HTML, MP4 and GIF with Node.js and FFmpeg | `npm install && npm run movie` |

Use a separate checkout for full reproduction because it overwrites generated files. The paper source embeds archived numerical prose. Review the prose if changing any experiment. Video rendering uses Node.js 24, FFmpeg with libx264 and the canvas dependency in [package.json](package.json). The interactive viewer runs independently of Node.js.

## Research artifacts

- [Manuscript](paper/X-MORL.pdf) and [editable Typst source](paper/X-MORL.typ)
- [Architecture, protocol and trace dictionary](docs/METHOD.md) and [publication assessment](docs/REVIEW.md)
- [Training code](xmorl/learn.py), [simulation](xmorl/world.py), [rigid-body test](xmorl/physics.py), [group attribution](xmorl/audit.py) and [model weights](models/)
- [Grid](results/grid.csv), [city](results/city.csv), [storm](results/storm.csv), [matched appearance](results/matched.csv) and [MuJoCo](results/physics.csv) trial records
- [Alignment](results/alignment.csv), [sensitivity](results/sensitivity.csv), [uncertainty intervals](results/intervals.json), [latency](results/latency.json) and [training curves](media/learning.png)
- [Successful flight](results/flight-20166-11.csv) and [timeout](results/flight-20166-47.csv) with plain-language step explanations. Full primary logs are in [results](results/).
- [Validation record](docs/VALIDATION.md), [tests](tests/test_system.py) and [artifact checksums](SHA256SUMS)

## Scope

This is an unpublished simulation study. The point-model safety proof assumes exact geometry, straight segments and immediate emergency authority. It does not verify the neural network, guarantee arrival or cover MuJoCo and real aircraft. No real camera, onboard processor, live traffic or field data were used. Energy and signal are simulation proxies. The work builds on [Sun et al.](https://doi.org/10.3389/fbuil.2026.1747709) and [Zhuang et al.](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p2392.pdf). Its research question is how much evidence a priority trace gives about the executed command.
