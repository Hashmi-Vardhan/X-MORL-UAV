# Publication assessment

**Current status** — A reproducible simulation study and manuscript draft. The strongest contribution is the audit of the gap between what a gate highlights, what affects the proposed maneuver and what the guard actually permits. A first-ever architecture or a general safety claim would overstate the evidence.

## Closest work

| Study | Prior contribution | What this experiment adds |
|---|---|---|
| [Sun et al., 2026](https://doi.org/10.3389/fbuil.2026.1747709) | Group-gated scalarized drone PPO with Unity traces and environmental alignment | A within-decision comparison of gate rank, group deletion, gradients and exact Shapley vectors on both sides of the guard |
| [Zhuang et al., AAMAS 2025](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p2392.pdf) | Causal feature selection for robust multi-UAV navigation | Controlled same-map interventions with frozen actors and an explicitly constructed nuisance. This is a narrower perception setting. |
| [Wu et al., 2024](https://doi.org/10.1016/j.autcon.2023.105253) | Multi-objective urban drone navigation under wind | Paired progress, energy, link and stability records with decision-level attributions |
| [Bahre and Babiceanu, 2026](https://ieeexplore.ieee.org/abstract/document/11540290) | Explainable multi-UAV collision avoidance | Single-vehicle intervention analysis under a fixed external tracker and an explicit backup mode |
| [Jain and Wallace, 2019](https://aclanthology.org/N19-1357/) | Tests of whether attention supports explanations in language models | A navigation-specific experiment with group histories, a planner and a separate guard |

## Likely reviewer questions

| Question | Current evidence | Evidence to add before a broad claim |
|---|---|---|
| Did the agent solve global planning? | A* solves routing. The agent learns a residual. The tracker alone reached 197 of 200 city goals. | Benchmark new maps without privileged routes, measure planning failures and include map error. |
| Did gates improve arrival? | The 0.67-point city advantage over uniform gates has an interval spanning zero. | Increase independent training seeds and compare against a capacity-matched ungated actor. Remove the auxiliary gate target in a separate ablation. |
| Does the feature mask solve visual transfer? | It removes a controlled three-channel nuisance. City gain was 4.33 points over no filtering. | Vary real textures, illumination and sensor noise independently of wind in a renderer. Evaluate depth estimation. |
| Are the values genuine causal explanations? | Exact group Shapley values use two reference choices and are checked against deletion. | Compare with conditional in-distribution references and an operator prediction study. Account for group scale and redundancy. |
| Is there a formal guarantee? | The Z3 obligations cover geometric lemmas under ideal emergency authority. One episode stalls. | Model delay, bounded acceleration and uncertainty. Prove recoverability and test replanning after holds. |
| How strong is the comparison with SAC? | One documented implementation uses a matched episode budget and different learning dynamics. | Tune on a separate validation split, report compute and environment-step matched curves, and use additional seeds. |
| Are the numbers deployment ready? | Independent MuJoCo dynamics change attitude and motor response while retaining synthetic observations. | Add hardware-in-the-loop, sensor timing, measured power and target-device latency. |

## Suggested venue path

A transparency or robot-learning workshop is a natural first audience. Consider [IROS](https://www.ieee-ras.org/conferences-workshops/financially-co-sponsored/iros/) or [ICRA](https://www.ieee-ras.org/conferences-workshops/) for an expanded robotics paper, and [AAMAS](https://ifaamas.org/) for an agent-focused study with stronger causal evaluation. Check the exact proceedings year and track in [Scopus Sources](https://www.scopus.com/sources) before relying on indexing. A workshop can have different coverage from the main proceedings.

For a journal extension, [Drones](https://www.mdpi.com/journal/drones) explicitly lists Scopus and SCIE coverage. [IEEE Access](https://ieeeaccess.ieee.org/about/) is a possible multidisciplinary alternative for a substantially expanded systems evaluation. Verify current journal coverage in the [Master Journal List](https://mjl.clarivate.com/) and check venue-specific disclosure, overlap and artifact rules. No submission has been made.

## Research integrity

The bibliography in the manuscript uses independently identifiable sources. The contribution is framed as a specific empirical comparison. No exhaustive priority search or human-subject experiment has been performed. Author names, affiliations, contributions, funding statements and venue-specific declarations need confirmation by the researchers before submission. The draft avoids attributing authorship or institutional endorsement.
