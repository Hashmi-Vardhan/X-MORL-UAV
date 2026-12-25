# Experiment guide

## What the system controls

A central planner knows the static map and searches for a route before takeoff. A classical follower supplies a nominal velocity at each step. The trained policy changes that velocity and yaw rate. The result is a **hybrid planner and residual policy**. The gate describes the learned branch only. The planner, wind and emergency rule have separate paths to the executed trajectory.

```mermaid
flowchart TD
    Map["Static map"] --> A["A* and route follower"]
    Sim["Flight state"] --> S["Depth, motion, wind and link"]
    A --> S
    S --> M["Paired appearance mask"]
    M --> H["Three-frame attention"]
    H --> G["Five group gates"]
    G --> P["Residual actor"]
    A --> C["Velocity and yaw proposal"]
    P --> C
    C --> Q{"Segment clear?"}
    Q -->|Yes| E["Execute"]
    Q -->|No| B["Check reference or hold"]
    B --> E
    E --> Sim
    S --> W["Frozen preference network"]
    W --> R["Weighted reward"]
    Sim --> R
    R -. PPO training .-> P
```

### Physical assumptions

Coordinates are east, cross-street and up, in metres. Yaw uses radians. The primary world is a sampled kinematic model with 0.5 s actions. A 0.22 velocity carry-over represents lag. Wind acts through a fixed coupling. Emergency mode can cancel disturbances instantly. The MuJoCo experiment replaces that model with a 100 Hz rigid body. Both simulations use known maps and simulated sensors. Neither sends commands to hardware.

The city generator places four boxes per street across six streets. Grid maps keep fixed-width blocks, randomly shorten some blocks and keep reference altitude constant. Urban evaluation introduces variable sizes, position offsets and heights, vertical route changes and gusts. Adjacent graph layers span exactly one street of boxes. The maximum lateral extent along x from each street centre, including the planning margin, is 1 + 4.8 + 2.15 = 7.95 m, below the 8 m half-spacing. Redraws occur only on route-planning failure. The same retained maps are used for all controllers. A route may pass above roofs.

| Partition | Scene IDs | Purpose |
|---|---|---|
| Calibration | 0–255, grid | VAE, appearance interventions and mean reference subset |
| Learning | 1000–1511, grid | Policy rollouts with replacement |
| Grid | 10000–10099 | In-distribution evaluation |
| City | 20000–20199 | Primary 3D and wind transfer with inverted appearance |
| Matched | Same city IDs | Restore the original appearance convention |
| Storm | 30000–30099 | Additional 1.75× wind multiplier on new maps |
| MuJoCo | 40000–40099 | Independent rigid-body test on new city maps |

### Representation and objective

The depth sweep is an analytic forward-facing 4 × 8 field, fixed along world +x. Only the nearest six boxes contribute rays. The VAE is trained on 12,800 grid observations with squared error plus 0.001 times the mean KL term. Its four posterior means are used at inference. There is no pretrained RGB depth model. The controller receives kinematic proxies for GPS and IMU measurements. The input history has dimensions 3 × 5 × 8. Each missing group in the explanation game is replaced across all frames.

The appearance test uses an intentionally extreme shortcut. Three channels in the link group are correlated with local wind during training. Recolouring inverts them. The maximum paired absolute change identifies the three affected channels. A threshold of 1e-6 defines invariant channels. This controls one known nuisance and assumes recolouring has no physical effect. It does not recover a causal graph or prove invariance to natural imagery.

The stress vector contains normalized goal distance, acceleration, exponential proximity, wind speed and link deficit. The reward MLP learns the operator schedule defined by `operator` in [learn.py](../xmorl/learn.py) from uniformly sampled stress vectors. That network freezes before training. Gated actors also receive a supervised cross-entropy loss toward softmax(2.6 × stress). Gates remain trainable through PPO. Interpretability scores partly reflect this supervision. The [advance function](../xmorl/world.py) gives each signed objective. All weights are evaluated at the pre-action state.

| Quantity | Meaning |
|---|---|
| Gate | Weight applied to a group embedding before the policy MLP |
| Reward weight | Coefficient multiplying an objective in the current scalar reward |
| Weighted component | Weight times actual signed objective. A high weight can multiply a zero penalty. |
| Shapley magnitude | Norm of a group's additive vector contribution to proposed translational correction |
| Post-guard magnitude | Same game on realized velocity after reevaluating the guard |
| Deletion effect | Change in proposed correction when just that group is removed |

A gate is neither a calibrated confidence nor a percentage of the command. To compare energy with smoothness, inspect the energy and stability weights and multiply them by their logged objective values. The energy surrogate includes the commanded velocity, acceleration and positive climb. Stability penalizes acceleration, wind exposure and yaw rate. The wind term is 0.5 times squared instantaneous wind magnitude. The historical field name `tke` refers to that proxy, which includes mean flow.

### Reading an individual decision

Open [the seed 11 log](../results/flight-20166-11.csv) at step 10, corresponding to 5.0 s. The largest gate is Route (43.3%). Wind has the largest Shapley magnitude (0.897 m/s). Clearance has the largest reward weight (48.9%). The emergency reference governs velocity. All masked action proposals fail the geometric check at this instant. The logged post-guard group contributions are zero.

The [seed 47 log](../results/flight-20166-47.csv) uses the same map and wind function but different positions. At the same decision index even the reference is unsafe. The vehicle holds through the end of the episode. The test suite checks these two cases directly.

### Trace schema

The three compressed NPZ archives store all 600 primary X-MORL city missions. The `steps` arrays index contiguous episodes in ascending scene order. The `data` arrays are float32. [FIELDS](../xmorl/evaluate.py) is the authoritative column order. No pickled objects are required.

```python
from xmorl.analysis import trace
flight = trace(11, 20166)
k = 10
for field in ("gate", "weight", "objective", "shap", "post", "shield"):
    print(field, flight[field][k])
print("weighted terms", flight["weight"][k] * flight["objective"][k])
```

- `p`, `end`, `wind`, `clear`, `link` and `tke` describe the starting and ending points and pre-action environment. Clearance is sampled point-to-box distance. Collision checks cover the full inflated segment.
- `proposal` and `executed` are pre- and post-guard nominal commands. `vel` is the realized velocity. `rate` is yaw rate and `yaw` is the updated angle. `energy` is cumulative consumption at step end.
- `gate`, `shap`, `post`, `drop` and `grad` follow Route, Motion, Obstacles, Wind, Link. `weight` and `objective` follow Progress, Clearance, Energy, Stability, Coverage. `flip` is the norm of the change in the proposed correction after appearance inversion.
- `shield` indicates a replaced action. Zero realized velocity during an override indicates a hold. `error` measures tracking error after motion.
- The dashboard interpolates the aircraft position, enlarges the marker and draws the trail through buildings. Bars and labels are step samples. The displayed CSV examples round floats for readability.

### Statistical and implementation details

The summary reports episode means including failures. Early failures shorten path, time and energy, so inspect success alongside these metrics. Learned variants use three paired seeds. The deterministic baselines use one run per map. The bootstrap resamples scene IDs after seed averaging, preserving pairing. Each JSON triple in [intervals.json](../results/intervals.json) gives the mean and the lower and upper 95% percentile endpoints. Under each suite the X-MORL entry gives absolute success. Other entries give X-MORL minus that method. Values are fractions. DTW differences use unshifted minus shifted cost. There is no correction for the exploratory family of comparisons.

PPO ratios are computed on the sampled Gaussian latents. The shared tanh transformation cancels in the ratio. SAC includes the tanh log-Jacobian correction. The seed models are final actor state dictionaries. Optimizer and critic state are omitted, so exact reproduction starts from training initialization. Standalone inference uses the mean action. Test maps never enter policy updates.
