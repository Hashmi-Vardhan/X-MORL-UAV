#let navy = rgb("#14334a")
#let teal = rgb("#007c73")
#let pale = rgb("#ebf4f3")
#let sub = rgb("#486273")
#let sans = ("Liberation Sans","Arial","DejaVu Sans")
#set page(paper:"a4", margin:(x:21mm,y:22mm),
 header: block(width:100%)[
 #set text(font:sans,size:8pt,weight:"bold",fill:teal)
 X-MORL    /    URBAN UAV NAVIGATION #h(1fr) SIMULATION STUDY    ·    DECEMBER 2026
 #v(3pt)
 #line(length:100%,stroke:0.65pt+teal)],
 footer:context [
 #set text(font:sans,size:8.2pt,fill:sub)
 #link("https://github.com/Hashmi-Vardhan/X-MORL-UAV")[github.com/Hashmi-Vardhan/X-MORL-UAV] #h(1fr) RESEARCH DRAFT    /    #counter(page).display("01")])
#set text(font:("Libertinus Serif","Liberation Serif"),size:11pt,fill:navy,lang:"en")
#set par(justify:true,leading:.56em,spacing:.8em)
#show heading.where(level:1):set text(font:sans,fill:navy,size:18pt,weight:"bold")
#show heading.where(level:2):set text(font:sans,fill:teal,size:12pt,weight:"bold")
#show heading:set block(above:14pt,below:7pt)
#let caption(body)=block(width:100%,above:6pt,below:10pt)[#set text(font:sans,size:9pt,fill:sub)
#set par(justify:false,leading:.42em)
#body]
#let data(columns,..cells)=block(width:100%,above:10pt,below:9pt)[
#set text(font:sans,size:9.2pt)
#set par(justify:false,leading:.45em)
#table(columns:columns,inset:(x:5pt,y:5pt),stroke:none,
fill:(_,y)=>if y==0 {navy} else if calc.odd(y) {pale} else {white},
..cells.pos())]
#let hdr(str)=text(weight:"bold",fill:white,str)
#let note(body)=block(fill:pale,inset:11pt,width:100%,stroke:(left:2pt+teal))[#body]

#block[
#set par(justify:false,leading:.65em)
#text(font:sans,size:22pt,weight:"bold",fill:navy,hyphenate:false)[Explainable multi-objective reinforcement \ learning with group-gated attention for \ urban UAV navigation]]
#v(4pt)
#text(font:sans,size:13pt,fill:teal)[Do sensor priorities explain the command that flies?]
#v(6pt)
#text(font:sans,size:9pt,fill:sub)[Research manuscript for review    /    Code, checkpoints and decision records available]
#v(5pt)
#note[
*Abstract.* We test whether a learned sensor gate identifies the group with the largest contribution to a simulated drone's velocity correction. A grid-trained policy augments a map-based route follower, with a separate guard for unsafe segments. Across three training seeds, the guarded system completed 599 of 600 held-out urban trials and 286 of 300 stronger-wind trials. An intervention-derived mask improved urban success by 4.33 percentage points over the unfiltered model. Across 24,304 urban decisions, the largest gate and the largest group Shapley contribution agreed on only 12.8% of steps, averaged per flight. A second reference raised this to 13.6%. We release paired flight records that distinguish observation weights, objective weights, policy contributions and guard interventions. All results concern simulated, map-assisted flight.
]
= 1. The operator's question
A vehicle climbs beside a building. Its route gate is 43.3%, its clearance objective weighs 48.9%, and wind has the largest estimated influence on the proposed velocity correction. The executed velocity comes from a backup. Each number describes the same decision, yet each answers a different question. Showing the gate alone would conceal the intervention.

The experiment asks three questions. Do gates track physical stressors? Does a group with a large gate materially affect the output? Does removing a known appearance shortcut improve transfer to unseen maps? We test these questions on paired scenes and report failures alongside successful runs.
== Relationship to previous work
Wu, Ye and Du studied wind-aware multi-objective aerial navigation [1]. Sun et al. introduced group-gated PPO with priority traces in Unity and evaluated temporal alignment [2]. Zhuang et al. examined causal feature selection for multi-UAV avoidance [3]. Bahre and Babiceanu studied explainable collision avoidance in dynamic multi-UAV airspace [4]. The present study focuses on a different comparison within each decision. We enumerate sensor coalitions before and after a safety intervention and compare their rankings to the gate trace. The distinction builds on earlier critiques of attention as explanation [5].
== Four readings of one command
#data((1.3fr,1.2fr,2.65fr),hdr("Signal"),hdr("Leader"),hdr("Question it answers"),
 [Sensor gate],[Route],[Which representation receives most weight?],
 [Reward weight],[Clearance],[Which criterion carries the largest coefficient?],
 [Group attribution],[Wind],[Which input contributes most to the correction?],
 [Guard state],[Backup],[Who determines the executed velocity?])
#caption[*Decision record.* Scene 20166, seed 11, simulated time 5.0 s. The guard is outside the learned policy. The interactive replay exposes all four readings on a common clock.]

#pagebreak()
= 2. Navigation and learning
== Map, controller and observation model
Each mission spans 96 m eastward. A\* searches an acyclic visibility graph with seven eastward stations, candidate cross-street positions spaced by 7 m and up to six altitude levels. Edges intersecting a building expanded by 2.15 m on each side are discarded. The heuristic is Euclidean distance. If a sampled scene has no path, the generator redraws it and logs the attempt count. Reported rates therefore condition on planner feasibility.

The nominal velocity $v_r$ points to the route 3.5 m ahead in the eastward coordinate, capped at 4.3 m/s. A network produces three bounded velocity corrections and one yaw-rate correction. For a neural mean $mu$ and observed wind $w$, the point model uses
$ u = v_r + 2.4 tanh(mu_(1,2,3)), quad
v' = 0.22 v + 0.78 (u + 0.43 w), quad
p' = p + 0.5 v'. $
Yaw is tracked separately with a bounded rate. The primary model treats motion within a step as linear. A procedural wind field varies with position, time and five scene phases, one of which controls the link field. It supplies an exact local wind reading. The forward depth sweep uses 32 rays, a 20 m horizon and the six nearest boxes. A variational autoencoder [6] maps these readings to four posterior means.
#data((1.1fr,3.4fr),
 hdr("Input group"),hdr("Channels in the last three frames"),
 [Route],[Look-ahead velocity, goal distance, tracking error and heading error],
 [Motion],[Velocity, acceleration, remaining energy fraction and altitude],
 [Obstacles],[Nearest-box direction, exponential proximity and four depth features],
 [Wind],[Wind vector, normalized magnitude and kinetic-energy proxy],
 [Link],[Signal surrogate, goal displacement and three appearance channels])
== Group attention and preferences
An 8-to-12 linear embedding with tanh is shared across groups. Each latest query attends over its group's three keys. We average the resulting representation with the current embedding. A network maps the five concatenated embeddings to a softmax gate $g$. The actor receives their concatenation after scaling group $i$ by $5g_i$. The critic uses the latest masked observations. Thus a uniform gate preserves input scale.

A separate MLP learns a specified operator preference schedule by supervised distillation, then freezes. Its softmax weights $lambda_t$ combine progress, clearance, energy, stability and link rewards as $r_t = lambda_t^T r.bold_t$.
The schedule increases the clearance weight near obstacles. A weak cross-entropy term (coefficient 0.12) also guides the gates towards a softmax over five stress scores. Consequently, correlations with those scores partly measure supplied supervision. No Pareto-front guarantee follows from this scalarization.
== Reward and energy accounting
The first component rewards distance reduction, subtracts 0.16 per step and 0.35 times tracking error, adds 8 for arrival and subtracts 10 for collision or battery failure. The clearance component penalizes sampled proximity within 2.8 m, interventions and collisions. Energy is charged on the commanded velocity and realized acceleration. With $a=(v'-v)/0.5$, its step cost is
$ E = 0.5(0.59 + 0.029 norm(u)^2 + 0.012 norm(a)^2 + 0.1 max(u_z,0)). $
The stability term penalizes squared acceleration, the wind proxy and absolute yaw rate. The final component is normalized link quality minus one. Energy coefficients are simulation design choices. They have no calibration in joules.
#pagebreak()
= 3. Protocol and verification
== Controlled shift and training
Three synthetic appearance channels equal one third of the local wind vector during training. We reverse their sign in the main city and storm tests. Paired recolouring leaves geometry, dynamics, link and wind fixed. A feature is masked if its maximum absolute change exceeds the numerical tolerance of $10^(-6)$ on the calibration pairs. Only the three appearance channels change. This is a targeted invariance test under a known intervention. It cannot identify arbitrary causal features in RGB imagery.

A grid-only calibration pass uses 256 maps. The policy bank contains 512 additional maps with regular blocks and fixed-height reference paths. Training increases wind scale from 0.2 to 1 by update 13. Caps lie between 1 and 4 m/s. We train each variant for 36 updates of 96 episodes using seeds 11, 29 and 47. PPO [7] uses four epochs, batches of 512, clipping at 0.2, discount 0.985 and generalized advantage parameter 0.95. The SAC comparator [8] uses twin critics, a replay capacity of 50,000 and fixed temperature 0.08. Training budgets match in episodes, while step and gradient counts vary. The archived runs contain 2,402,716 active training transitions. During testing the final networks use their mean actions with no further optimization.
#align(center,image("../media/learning.svg",width:91%))
#caption[*Figure 1.* Stochastic training returns and energy use. Bands show one sample standard deviation over three seeds. The vertical line marks the end of wind scaling. The three variants share the reward specification.]
== What safety means in this model
The guard tests the closed segment from the current point to the proposed endpoint against every building expanded by 0.75 m per coordinate. If it rejects that segment, it tests an ideal wind-cancelling reference step. If both fail, it holds position. Flight bounds are convex, so safe endpoints suffice for those bounds.

For each box coordinate, the affine segment induces an interval of parameter values inside that slab. Contact requires a common point in all three intervals and $[0,1]$. A disjoint intersection excludes contact. Starting from a safe point, either an accepted segment is clear or the hold preserves the safe point. Induction gives separation for the entire piecewise-linear trajectory under exact arithmetic.

Six Z3 obligations check the signed slab cases, parallel exclusion, interval intersection, convex bounds and fallback selection. An independent separating-axis implementation cross-checks executed segments. This proof assumes known static geometry and exact emergency authority. It leaves floating-point error, dynamics outside the model, moving objects and progress unverified.
== Comparator design
Uniform gates remove the learned weighting. The unfiltered variant admits the appearance channels. Progress-only training retains the progress component including its failure costs. Conventional PPO and SAC variants use this same component with uniform gates and unfiltered observations. The tracker contributes no neural correction. A potential field combines direct attraction and local repulsion without route tracking during normal operation. Its guard still has access to the common emergency reference.
#pagebreak()
= 4. Navigation results
We evaluate the final frozen policies with deterministic actions. No test scene is used for fitting. Each learned variant flies 100 new grids, 200 irregular urban maps and 100 additional storm maps per seed. Wind caps increase to 5–8 m/s in cities and 8.75–14 m/s in storms. A flight succeeds within 1.65 m of the goal before exhausting 52 proxy energy units and by step 78 (39 s). All three X-MORL seeds achieved 100% on held-out grids.
#align(center,image("../media/success.svg",width:97%))
#caption[*Figure 2.* Success as a percentage of all attempts after scene generation. The dotted line marks the 95% target. Learned bars pool three seeds. The deterministic tracker and potential field fly once per map. “No guard” replays the same learned controller with protection disabled.]
#data((1.65fr,1fr,1fr,1fr,1fr,1fr),
 hdr("City controller"),hdr("Arrivals"),hdr("Time, s"),hdr("Energy"),hdr("Error, m"),hdr("Accel.¹"),
 [X-MORL],[599/600],[20.25],[34.62],[0.91],[2.11],
 [Uniform gates],[595/600],[20.59],[34.62],[0.94],[2.07],
 [No filter],[573/600],[22.91],[38.01],[1.90],[3.13],
 [Progress only],[600/600],[18.63],[35.40],[0.65],[2.28],
 [PPO],[592/600],[20.50],[37.69],[1.57],[3.15],
 [SAC],[522/600],[22.46],[40.66],[2.08],[3.34],
 [Tracker],[197/200],[28.09],[35.52],[1.43],[2.25])
#caption[*Table 1.* Means include failures. Error is distance from the reference at the same eastward coordinate. ¹Mean acceleration magnitude in m/s². Energy is a dimensionless surrogate. Early termination may reduce both time and energy.]
The city completion estimate was 99.83% (scene bootstrap 95% interval 99.50–100%). In storms the estimate was 95.33% (91.33–98.33%). The lower bound in storms crosses below the target. Thirteen storm flights exhausted their energy allowance and one timed out. Disabling the guard exposed five city collisions and 78 storm collisions.

Progress-only control finished faster and achieved higher success, including 299/300 storm arrivals. X-MORL used 2.2% less mean energy in cities with lower acceleration. Mean link quality was nearly equal (0.7935 versus 0.7939). The results do not establish overall superiority.
== How the denominator changes the claim
Obtaining 200 feasible urban scenes required 245 candidate draws. Of the retained scenes, 163 were feasible on the first draw, 29 on the second and eight on the third. The generator permits overflight of roofs and rejects layouts outside the planner's capabilities. The completion rate describes tracking on the accepted routes. It cannot estimate feasibility on arbitrary urban requests.
#pagebreak()
= 5. Interpreting the action
For each of 24,304 city decisions we fix the physical state, planner and tracker. In the residual policy we replace omitted sensor groups across all three frames by zero. Let $F(S)$ be the resulting three-dimensional correction under the retained groups $S$. We evaluate all 32 subsets and compute the vector Shapley value [9]
$ phi_i = sum_(S subset.eq G without {i}) (|S|! (4-|S|)!)/5! (F(S union {i})-F(S)). $
We rank groups by $norm(phi_i)_2$ and verify vector additivity before taking norms. A second game feeds every proposal through the guard and attributes the resulting ground velocity. Group deletion measures the effect of removing only one group from the full input. Gradient saliency uses the Frobenius norm of the correction Jacobian for that group. Yaw is excluded from attribution. These are local model interventions with a specified reference. They do not identify a causal effect of changing real wind or buildings.
#align(center,image("../media/intervention.svg",width:90%))
#caption[*Figure 3.* Scene 20166. The top two panels show three of five groups for seed 11. The lower panel compares progress for seeds 11 and 47. The orange band marks the first override. Seed 47 remains at that position until its 39 s timeout.]
== When the route gate dominates
The route gate ranked first on 99.7% of decisions averaged across flights. Wind ranked first by Shapley magnitude on 76.1%. Gate and Shapley leaders agreed on 12.8% (95% interval 12.0–13.5%). Gradient and Shapley leaders agreed on 54.6%. For the separate deletion test, gate and Shapley leaders matched the deletion leader on 19.0% and 91.7%, respectively. Deletion shares terms with the Shapley calculation, so this agreement is a consistency check.

All 72 overrides yielded zero post-guard attribution in the sampled game. At 5.0 s in Figure 3 for seed 11, every coalition proposed an unsafe segment. Seed 11 executed the reference backup. For seed 47 the reference step also failed, producing 68 consecutive holds. A safe hold can prevent a collision while making arrival impossible within the time budget.
The 72 overrides occurred in only five flights. Most came from one sustained hold. Reporting an intervention count without the number of affected flights would obscure this concentration. A useful next test would trigger replanning after repeated holds and score recovery time on a fresh set of constrained routes.
#pagebreak()
= 6. Transfer, uncertainty and limits
== How much does filtering help?
In the urban test the improvement over no filtering was 4.33 percentage points (95% interval 2.33 to 6.50), below the hypothesized 15-point gain. In storms the gain was 57.67 points (50.33 to 64.67). Because the shortcut is constructed from wind, amplifying wind also amplifies the shortcut. The storm contrast cannot separate disturbance strength from the magnitude of the appearance shift.

Restoring the training colour convention on exactly the same 200 urban maps raised unfiltered success from 95.50% to 99.67%. Filtered success stayed at 99.83%. Flipping just the three channels at visited states changed the unfiltered velocity correction by a mean 1.60 m/s and the filtered correction by 0.00 m/s. The latter follows by construction from masking. The paired rollout tests whether that property matters for arrival.

The city success difference from uniform gates was 0.67 points (−0.33 to 2.00). There is insufficient evidence of a navigation advantage from the gates alone. The progress-only baseline retains the same mask and gates. Our plain PPO and SAC controls change several factors simultaneously, so mechanistic comparisons should use the individual ablations.
== Alignment, references and inference time
#data((1.7fr,1.1fr,1.1fr,1.1fr,1.8fr),
 hdr("Stress signal"),hdr("Mean ρ"),hdr("DTW"),hdr("Shifted"),hdr("Δ DTW, 95% CI"),
 [Proximity],[0.334],[0.556],[0.716],[−0.188 to −0.133],
 [Wind speed],[0.101],[0.697],[0.669],[+0.020 to +0.037])
#caption[*Table 2.* Mean within-flight Spearman correlation and absolute-cost dynamic time warping (DTW) after z-scoring, normalized by sequence length. The control circularly shifts each gate by half a flight. Lower DTW means closer alignment.]
Obstacle gates align with proximity better than the shifted control. Wind gates fare worse, despite weak positive correlation. A grid-derived mean history as reference preserves 83.3% of Shapley leaders. Its gate agreement of 13.6% remains low. Neither reference guarantees physically plausible masked histories.

Single-sample actor inference on one x86-64 CPU thread took 0.096 ms median and 0.439 ms at the 95th percentile across 2,000 warmed calls. The median difference from uniform gating was 0.023 ms. This excludes sensing, planning, the guard, explanations and rendering. No GPU or embedded-device latency was measured.
== Independent dynamics
MuJoCo [10] integrated a 1 kg rigid body at 100 Hz with attitude feedback, thrust allocation, motor lag and linear drag. The frozen policy ran at 2 Hz without the point-model guard. On 100 fresh maps, all 300 learned trials and 100 tracker trials succeeded. Mean times were 23.46 and 30.08 s. Both methods had exact state estimates. This exercise changes the plant and retains the synthetic sensors and route planner.

The point-model energy proxy in this experiment averaged 38.18 units for the learned policy versus 36.53 for the tracker. By contrast, the time integral of summed rotor thrust raised individually to the power 1.5 averaged 457.5 versus 546.5 proxy units. The disagreement illustrates how an energy claim depends on the assumed model. Neither quantity measures actual battery discharge.
#pagebreak()
= 7. Discussion and reproducibility
The first engineering implication is to display the source of an executed action. A backup label is more informative than a ranked list of inputs when every policy coalition leads to the same backup. The second is to separate gate monitoring from decision explanation. A dominant route gate can coexist with a larger wind contribution when downstream layers amplify other channels. No operator study was performed, so any claim of improved human comprehension remains open.

The primary evaluation covers feasible, mapped layouts with static obstacles. It excludes localization drift, perception failures, network delays, moving traffic and rotor-scale aerodynamics. Energy, coverage and one-half squared wind magnitude are proxies. The last quantity includes mean flow, unlike a turbulence statistic derived from fluctuations about an estimated mean. A next experiment should independently randomize wind and image nuisance strength and test a recovery planner under a fixed unseen map suite.
== Reproduction record
The repository contains a CPU training pipeline, 18 actor checkpoints and a separate instrument checkpoint. Each urban log stores the five gates, reward weights, action proposals, executed velocities, guard flags and attribution magnitudes. Scene IDs are 10000–10099 for grids, 20000–20199 for urban tests, 30000–30099 for storms and 40000–40099 for the rigid-body test.

The reported intervals are percentile intervals from 10,000 resamples of scene IDs after averaging the three training seeds for each scene. Contrasts use paired differences. They condition on these seeds and do not capture all training uncertainty. For example, gate agreement by seed was 17.2%, 6.8% and 14.4%. Summary statistics in the manuscript are fixed to the archived run. Regeneration on a different machine requires checking the tables and timing values again.
== Availability and scope
All training and evaluation inputs are procedurally generated. The accompanying source provides the scene generator, an exact list of test IDs and regeneration commands. The release contains no flight-controller interface. The proof applies only under the assumptions on page 3. The manuscript is an unpublished simulation report.
== References
#let ref(n,url,body)=block(above:6pt,below:6pt)[
#set text(size:10pt)
#set par(hanging-indent:20pt,leading:.38em,justify:false)
#text(fill:teal,weight:"bold")[#n.] #link(url,body)]
#ref(1,"https://doi.org/10.1016/j.autcon.2023.105253")[J. Wu, Y. Ye and J. Du. Multi-objective reinforcement learning for autonomous drone navigation in urban areas with wind zones. _Automation in Construction_, 105253, 2024.]
#ref(2,"https://doi.org/10.3389/fbuil.2026.1747709")[B. Sun, H. You, J. Wu and J. Du. Interpretable group gated priority traces for scalarized multi-objective reinforcement learning in autonomous drone operations. _Frontiers in Built Environment_, 12, 2026.]
#ref(3,"https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p2392.pdf")[J. Zhuang et al. Robust Policy Learning for Multi-UAV Collision Avoidance with Causal Feature Selection. _AAMAS_, 2025, p. 2392.]
#ref(4,"https://ieeexplore.ieee.org/abstract/document/11540290")[R. R. Bahre and R. F. Babiceanu. Explainable Deep Reinforcement Learning for Multi-UAV Collision Avoidance in a Dynamic Airspace. IEEE Xplore 11540290, 2026.]
#ref(5,"https://aclanthology.org/N19-1357/")[S. Jain and B. C. Wallace. Attention is not Explanation. _NAACL-HLT_, 2019.]
#ref(6,"https://arxiv.org/abs/1312.6114")[D. P. Kingma and M. Welling. Auto-Encoding Variational Bayes. _ICLR_, 2014.]
#ref(7,"https://arxiv.org/abs/1707.06347")[J. Schulman et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.]
#ref(8,"https://proceedings.mlr.press/v80/haarnoja18b.html")[T. Haarnoja et al. Soft Actor-Critic. _ICML_, 2018.]
#ref(9,"https://papers.nips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html")[S. M. Lundberg and S.-I. Lee. A Unified Approach to Interpreting Model Predictions. _NeurIPS_, 2017.]
#ref(10,"https://homes.cs.washington.edu/~todorov/papers/TodorovIROS12.pdf")[E. Todorov, T. Erez and Y. Tassa. MuJoCo, a physics engine for model-based control. _IROS_, 2012.]
