# Route lab v1 · an A-to-B experiment

**Archived model.** See [Route lab v2 and the 48-city test](THRESHOLD.md) for the current source GUI, TUI and CLI. The instructions and screenshots below describe v1. Use the CLI with `--legacy` to reproduce its receipts, including for the physical-link hypothesis procedure.

Enter a destination. Three possible approaches share a simulated landscape, weather, arrival time and random disturbances. A local Llama 2 7B classifier chooses event pairs to investigate. Two small trained networks estimate event intensity and route load. Every live request performs two new passes through the verified 32-layer model, including the H200-trained attention projection.

**Research hypothesis.** The proposed physical link is that a quantum information surface carries a signal about an actual journey beyond what ordinary destination and clock inputs predict. That physical claim remains untested. The software has no device location reading, road feed or physical quantum receiver. It generates a possible origin and hypothetical roads. All numeric examples concern simulation. Never use this for driving, dispatch or navigation.

![London experiment, terrain and event scores](route-lab.png)

## Run the source build

This feature is on the main branch. The already published 3.0.0 executables predate it. Use Python 3.12, the dependencies in [requirements.txt](../requirements.txt), and the [local model setup](../LOCAL_SETUP.md). With the repository as your working directory and your virtual environment active, run

```sh
python -m pip install -r requirements.txt
python app.py setup --device cpu
python app.py route --legacy "London UK"
python app.py route --legacy "Sydney Australia" --at 2027-01-01T06:30Z --seed 42 --audit --json > trip.json
python route_review.py trip.json
python app.py gui
python app.py tui
```

If the weights are already installed, skip setup and supply `--models PATH` if needed. The directory contains `llama.bin` and `h200/`. The two new heads ship in [routes/heads.npz](../routes/heads.npz) and are SHA-256 checked before inference. For a configured NVIDIA engine choose `--device cuda`. The new full runs here used CPU. No cloud host, gamma detector, radio or live location permission is needed.

* In **Route lab**, enter B and press Return. Choose Direct, Relief or Bypass, then click any horizontal position to inspect its section. Use **Quantum walk** to see how the first model pass affects the second. **Relay channel** shows the hypothetical shell. No part of the map is an observed street.
* In the local terminal use `/route London UK`. The normal city command retains the older 81-cell experiment. The new scanner follows NAZA’s one-destination interaction in the local app. Remote API clients and older NAZA installations retain their existing behavior.
* To hold A fixed across destinations, set `ROAD_ORIGIN` once, for example `export ROAD_ORIGIN="Greenwich, GB"` on Linux or `$env:ROAD_ORIGIN="51.482,-0.008"` in PowerShell. A single CLI run can use `--origin "51.482,-0.008"`. Keep endpoints 0.25–500 km apart. An unset origin is a seeded position 9–30 km from B, marked ASSUMED-IMPOSSIBLE. Changing B also moves that synthetic A. The ordinary physical baseline with unknown A cannot identify a route.
* Use `--receipts PATH` with GUI or TUI to save reports. They include coordinates and prompts. Keep your personal reports private. The two public examples use fictional starts. The SHA-256 receipt detects changes against a trusted digest, without authenticating the author or time.

## What the 0–100 numbers mean

Each section has six normalized simulated intensities. The event model estimates the mean of each intensity. A score of 60 means 0.60 on that synthetic scale. For each simulated future take the mean of the strongest two intensities at each section. Average that value over each three-section window, then take the maximum. The final model estimates 100 times the fraction of futures in which this maximum reaches 0.75. Low, Medium and High split that scale into thirds. These thresholds are experimental. No equivalence to crash frequency is assumed.

The diagram and the destination clock belong to one scenario. A nominal 45 km/h estimates arrival along the synthetic path. Advancing twelve traffic steps has no calibrated physical duration. A seed fixes the conditional world, and the canonical destination, local minute, coordinates and path help determine its fields. Hardware arithmetic can change a near-tie in a token choice.

## 24 design experiments

These are implementations and combinations to investigate. Several use standard physics or statistics. Scientific priority and real-world accuracy have not been established.

### Spatial model

1. **Conditional origin.** A seeded bearing and great-circle offset implement the assumed-origin axiom. The app keeps actual location unknown and supports a supplied A for matched comparisons.
2. **Shared terrain.** Four wavelengths generate elevation, slope, wetness and settlement density on a 257 × 193 field aligned with A and B. A synthetic river cuts across it.
3. **Heading-aware path search.** The optimizer tracks five possible incoming directions at each node, penalizes sharp turns and disallows river crossings outside bridge windows.
4. **Diverse paths.** After each solution, a distance penalty discourages repeating it. Relief emphasizes slope and Bypass emphasizes avoiding density. These names describe objective functions, not real routes.
5. **Approach patches.** Each of 96 sections evolves a 21 × 21 queue field. The central 25 cells feed the section model. There are 42,336 patch cells plus 49,601 terrain nodes. These are separate scales. Llama reads compressed evidence, not 91,937 text tokens.
6. **Paired disturbances.** A shared seed perturbs demand, junctions, wetness, sight and movement. Keeping perturbations fixed isolates changes from graph or channel interventions.

### Simulated communications and information

7. **Dyson shell.** Place 192 collectors on a Fibonacci sphere at one astronomical unit. Thirty-two scenario addresses sample the shell. The minimum conventional one-way transit takes about 499 seconds. The numerical experiment runs locally.
8. **Gamma spectrum.** Draw Poisson counts in arbitrary windows at 0.1, 0.5 and 1.5 MeV with a shared angular flare pattern. No instrument data enters these values.
9. **Noisy relay model.** Convert synthetic energy E to visibility `0.96 exp(−0.002 E)`. The multiplier is a design choice. Missing stations, gain drift and excessive counts can be injected separately.
10. **Five-qubit address register.** Encode inflow in amplitudes and wetness in phases. Each of 32 basis states corresponds to one route section.
11. **Hub Hamiltonian.** Evolve under a real symmetric graph Laplacian plus a diagonal potential for queues, rain, turns and optional focus. The graph joins nearby sites and distant simulated transfer hubs.
12. **Open-system propagation.** Five unitary steps alternate with dephasing. Each off-diagonal element is multiplied by the geometric mean of its two visibilities. Diagonals remain intact. Check unit trace, Hermiticity and eigenvalues.
13. **Transport from interference.** Mask transitions shorter than four sections, weight the remaining squared amplitudes by site probabilities and visibility, then mix with classical long links. The influence on traffic is explicitly programmed.
14. **Spatial information split.** Trace out the two zone bits and three within-zone bits separately. Report quantum mutual information, purity, coherence, partial-transpose negativity and site entropy.
15. **Bell control.** Sample 4,096 synthetic pairs per setting. Compare CHSH with the idealized noisy-pair value `2√2 v` at mean visibility v. Phase Fisher information and pair mutual information are diagnostics. A simulated Bell violation provides no road evidence.
16. **Teleportation control.** The postprocessor encodes the score in a qubit, evaluates all four Bell measurement outcomes, and applies the two classical correction bits. The uncorrected receiver stays maximally mixed. Corrected fidelity is `(1+v)/2`. The score travels through this test after inference.

![Quantum walk before and after Llama feedback](route-walk.png)

### Llama and post-training

17. **Event model.** A 22 → 64 → 6 network consumes eight section properties, two transported properties, and means and deviations from six pilot futures.
18. **Vocabulary-constrained nomination.** A deterministic shortlist uses peak intensity, site-weighted response and sensitivity to distant edges. Four zone-specific prompts share an exact prefix. Llama projects hidden states onto the actual vocabulary rows for A–F. The highest allowed logit becomes a typed action, for example `[action]D[/action]`. The model cannot emit executable code.
19. **Feedback copy.** The selected intensity alters the potential and initial phase of a separate quantum walk. The original world remains fixed. Compare readout distributions using Jensen–Shannon divergence in bits.
20. **Adversarial second reading.** New prompts include the first choice, changed phase response and joint intensities from 48 independent disturbances. The model must choose a distinct partner. The 48 draws are computed up front and only the second pass sees this additional evidence.
21. **Compositional classifier.** Four zone programs combine a selected primary and secondary event. Their minimum measures joint intensity, and the strongest of eight sections identifies where the pair co-occurs. The selected cells use 25% event-network estimate and 75% new simulation mean. Other cells retain the network estimate. All candidates use the same samples.
22. **Stacking and calibration.** A separate 17 → 24 → 1 network combines 16 event and window summaries with the 48-draw exceedance fraction. It trains on a new set of worlds with zero, one or two randomly refined classes per zone. Calibration uses the worst residual among the three routes in each calibration world.
23. **Matched controls.** Record the learned score with no selection, a peak-only selection at the same refinement budget, a direct 48-draw estimate, classical links, local links only, and lossless transport. Graph controls disable the selector. Compare graph controls to the no-selector score, not the final score. The optional audit uses 2,048 independent futures after scoring.
24. **Post-inference interventions.** Recompute the controller under missing channels, gain drift and outliers. Separately reduce demand, wetness, sight loss or merging by 30% while holding transport and disturbances fixed across 512 paired futures. Report signed differences and paired standard errors. These perturbations do not prescribe driver behavior.

![Simulated channels on the shell](route-channel.png)

## Validation and limits

Run `python scripts/fit_route.py` in a separate checkout to retrain. The training script writes the heads and report. Review a changed model digest before changing the pinned value in `route_lab.py`. The Llama base and H200 projection remain frozen. Run `python -m unittest test_routes` for the small regression suite.

The [training ledger](../routes/report.json) separates 816 procedural worlds by seed. All three paths of a world stay in one split. The event network trained on 1,152 routes, the stacking network on 768, calibration on 240 and testing on 288. Labels use 192 independent futures per route. Every eighth world disables long links, the next uses classical links and all others use the simulated channel.

| Held-out comparison | Mean absolute error in points |
|---|---:|
| Constant median route estimate | 22.55 |
| Six-draw route frequency | 11.93 |
| 48-draw route frequency | 4.65 |
| Learned route model without Llama selection | 3.72 |
| Six-draw event estimates | 4.92 |
| Event network | 1.57 |

The learned model also gets pilot and surface inputs. The 48-draw comparison is not a matched compute benchmark. The 90% split-conformal radius of 11.47 points covered all three no-selector outcomes together in 89 of 96 test worlds. It applies to this simulated mixture and this control only. The Llama selector has no validated coverage guarantee. The 288-route experiment did not use Llama, and the training and test sets share the same simulator.

### Two full CPU runs

Both runs used seed 42 and 1 January 2027 at 06:30 UTC. The local times differ. Each ran four prompts per pass, two passes, and 32 transformer layers per pass. The same model selected one pair per zone across all three alternatives. Each alternative has its own event intensities. The two cities used different generated origins. An assumed coordinate can even fall over water because this experiment has no real coastline or street layer.

| Location and path | Llama loop | Peak selector | No selector | 48 draws | 2,048-draw reference |
|---|---:|---:|---:|---:|---:|
| London Direct | 19.42 | 19.88 | 17.38 | 16.67 | 15.58 |
| London Relief | 39.43 | 38.55 | 35.74 | 43.75 | 41.55 |
| London Bypass | 75.87 | 75.33 | 73.63 | 66.67 | 67.68 |
| Sydney Direct | 95.54 | 95.50 | 95.05 | 100.00 | 99.90 |
| Sydney Relief | 97.91 | 97.89 | 97.54 | 100.00 | 99.90 |
| Sydney Bypass | 98.37 | 98.37 | 98.01 | 100.00 | 99.90 |
| Mean absolute error | 3.67 | 3.82 | 3.78 | 0.77 | — |

[London scan](../routes/london.json) · [London interventions](../routes/london-review.json) · [Sydney scan](../routes/sydney.json) · [Sydney interventions](../routes/sydney-review.json)

Total elapsed time including model startup was 218 seconds for London and 213 for Sydney on a four-thread CPU worker. The 48-draw control won on average in these two examples. The Llama selector improved on no selection for London Relief and worsened the other two London paths. All Sydney targets were near saturation. The three paths within one world are correlated. This sample cannot establish which selector generalizes. Control intervals overlap in both cities, so the results do not identify a dependable winner. The differences between the classical and simulated quantum arms measure sensitivity to the transfer rule that we coded.

## Testing the physical-link claim

The optional test makes a narrower prediction. The coupled score minus the ordinary graph score should be larger before independently confirmed collision trips than before matched uneventful trips. Compare the same no-selector network in both arms. This avoids attributing changes in the language model to the channel. Neither a simulation nor a positive association proves the proposed physical mechanism.

Before outcomes are available run `python scripts/check_road_link.py lock trip.json > trial.lock.json`. Retain the original privately and give an independent custodian a timestamped copy of the lock. The file alone cannot prove when it was created. Predefine the trial window, endpoint, inclusion rules, reporting process and matching procedure. Keep the output hidden from drivers. Log uneventful trips and misses. Do not select examples after looking at scores.

After independent outcome collection, build a CSV with columns `event,matched_non_event` containing paired receipt digests. Each pair must come from distinct independent journeys, matched on geography, time, route length and relevant ordinary predictors. Supply one lock per included trip. Run `python scripts/check_road_link.py compare pairs.csv trial1.lock.json trial2.lock.json` with all lock files. The script checks pair completeness and estimates a two-sided randomization p-value with 10,000 within-pair swaps. Exchangeability is a study assumption. This tool does not verify a custodian, timing, data quality or physical causation. No field result has been recorded here.
