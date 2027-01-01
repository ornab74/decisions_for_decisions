# Route lab v2 · Testing the two-pass Llama pipeline

[City results](../routes/v2/comparison.csv) · [Interactive report](route-benchmark.html) · [Model and splits](../routes/v2/training.json) · [Locked test plan](../routes/v2/protocol.json) · [Original experiment](ROUTE-LAB.md)

## What changed

The original London and Sydney demonstration had only two independent worlds. In Sydney, the reference for every path was about 99.9. All 48 sampled futures crossed the threshold on each path, so simply returning 100 was already within a tenth of a point. The original learned estimates fell between 95.54 and 98.37. London Bypass also hurt the learned method. The raw sample missed the original reference by about one point and the loop missed by over eight.

The [old stacking model](../scripts/fit_route.py) learned from 768 paths with randomized choices of which events to refine. It saw summary statistics of event averages and a crossing fraction. Averages can hide an important difference. A path whose simulated futures narrowly miss the threshold can share a crossing fraction with one whose misses fall far below it. Also, averaging event intensities before taking the strongest pair can hide brief peaks in different events. The language model was never calibrated on that stacking set. These are plausible explanations for the errors. The older six results alone cannot tell us which cause dominated.

The new estimator keeps the distribution of distances to the threshold, records sustained load in every window, and learns a correction to a smoothed crossing fraction. Llama now gets separate evidence for every path, and its influence is fitted on separate worlds. The event bars in the app show means from the 48 simulated futures. The three path scores each include all six experts.

## Results across 48 new cities

The full pipeline reduced mean absolute error by **49.4%** relative to the raw 48-draw fraction on the same inputs. It was closer on 103 of 144 paths, with lower average error in 41 of 48 cities. The target was a long run of the same simulator. No observed road outcomes were used.

| Model | Mean absolute error ↓ | Root mean square error ↓ | Correct simulated band ↑ |
|---|---:|---:|---:|
| Full Llama pipeline | 1.7900 | 2.4300 | 98.61% |
| Raw 48 draws | 3.5353 | 4.7327 | 96.53% |
| Smoothed fraction | 2.9915 | 4.0760 | 97.22% |
| Expanded network with equal weights | 1.7988 | 2.4383 | 98.61% |
| Plain network with equal weights | 1.7413 | 2.3623 | 95.83% |

Each row below subtracts the first method's absolute error from its control's error. Positive values favor the first method. Intervals that include zero leave the direction uncertain.

| Method and control | Reduction in points | Paired 95% interval | Cities won |
|---|---:|---:|---:|
| Full vs raw | +1.7454 | +1.1694 to +2.3688 | 41 / 48 |
| Full vs equal weights | +0.0089 | -0.0079 to +0.0281 | 23 / 48 |
| Expanded vs plain, both equal weights | -0.0576 | -0.2877 to +0.1739 | 22 / 48 |

Most of the gain came from the learned correction and richer route evidence. The plain model had the lowest numerical error. The full pipeline and the equal-weight expanded model tied on band matches at 142 of 144. The full pipeline returned 39 Low, 32 Medium and 73 High. The references contained 40 Low, 32 Medium and 72 High. The intervals for Llama weighting and for the added wave features both include zero. This experiment cannot establish an independent improvement from either.

Dublin had the largest gain at 9.59 points averaged across its paths. Madrid had the largest loss at 1.29 points. On Tokyo Direct the full score was 51.93 against a reference of 52.01, while the 48-draw fraction was 41.67. On Paris Direct both overshot the 86.36 reference, scoring 93.51 and 93.75 respectively. The city report includes every path, including losses.

The fitted selector gave 30% to the equal average, 50% to the nomination and 20% to the challenge. Compared with the equal average, the median absolute shift in score was 0.0395 points and the maximum was 0.4755. The two-pass batch of 150 paths took 167.5 seconds inside the four-thread CPU worker, excluding startup, model verification, terrain generation and independent evaluation. This is a matched draw count comparison. The full pipeline uses more compute.

[Evaluation JSON](../routes/v2/evaluation.json) · [Weights frozen before scoring](https://github.com/ornab74/decisions_for_decisions/commit/3bbaba6) · [Per-path CSV](../routes/v2/comparison.csv)

### London and Sydney revisited

The original six paths use the same scenario IDs and raw sampling streams as v1. Using the original 2,048-draw references gives mean errors of 3.67 for v1, 0.74 for v2 and 0.77 for raw sampling. Using the new 8,192-draw references, v2 scored 0.29 and raw sampling scored 0.84. Neither city enters the 48-city result.

| Path | Original loop | New loop | Raw 48 | Original reference | New reference |
|---|---:|---:|---:|---:|---:|
| London Direct | 19.42 | 18.91 | 16.67 | 15.58 | 17.65 |
| London Relief | 39.43 | 41.92 | 43.75 | 41.55 | 41.54 |
| London Bypass | 75.87 | 68.31 | 66.67 | 67.68 | 68.36 |
| Sydney Direct | 95.54 | 99.94 | 100.00 | 99.90 | 99.95 |
| Sydney Relief | 97.91 | 99.94 | 100.00 | 99.90 | 99.96 |
| Sydney Bypass | 98.37 | 99.87 | 100.00 | 99.90 | 99.91 |

### What if we spend more on sampling?

In a secondary check, the [sampling script](../scripts/route_diagnostics.py) drew three new groups of 3,072 futures per test path. Each budget takes the first N in each group. The means below compare those new fractions to the same frozen references. The first row therefore differs from the locked primary run. This check measures the effect of more samples and does not tune the model.

| Raw draws per path | Average error in three repeats |
|---:|---:|
| 48 | 4.013 |
| 192 | 1.931 |
| 768 | 1.044 |
| 3072 | 0.613 |

In these repeats raw sampling was slightly worse than the pipeline at 192 draws and better at 768. A larger sampling budget is a practical alternative for estimating this simulator. As a further check, removing the 30 paths with references within five points of either endpoint left 114 paths. Their mean error was 2.09 for the pipeline and 4.10 for the raw 48. Performance away from saturation also improved.

[Secondary results](../routes/v2/diagnostics.json) · Run `python scripts/route_diagnostics.py` after evaluation.


## Run a fresh scan

Use [local model setup](../LOCAL_SETUP.md) with Python 3.12 from the repository root. The published 3.0.0 binaries predate Route lab. The source GUI's **Route lab** tab, the local TUI command `/route`, and the CLI default to v2. The older destination command still uses its own grid.

```sh
python -m pip install -r requirements.txt
python app.py setup --device cpu
python app.py route "Tokyo, Japan" --device cpu --at 2027-01-01T06:30Z --seed 42
python app.py route "London UK" --audit --json > trip.json
python route_review.py trip.json
python app.py gui
python app.py tui
```

Skip setup if the verified weights are installed. Supply `--models PATH` for a separate model folder containing `llama.bin` and `h200/`. For a configured NVIDIA worker use `--device cuda`. For an explicit starting point pass `--origin` or set `ROAD_ORIGIN` within 0.25–500 km of B. Otherwise a seed places a hypothetical start 9–30 km from the destination. All paths are generated. The program receives no information about the user's real position, street layout, current traffic or accidents. **Do not use these scores to make driving decisions.**

The optional audit runs after scoring and costs 8,192 additional draws per path. Review checks the receipt, recomputes the input arrays and both prompt vectors, checks the recorded choices, recalculates the scores from saved logits, and repeats an attached audit. This is a consistency check. It cannot authenticate who produced a report. Keep personal receipts private. They contain coordinates. Use the same numerical environment for exact array hashes.

![Linux GUI displaying the archived London result and simulated 13-qubit walk](route-v2.png)

## The target and the evidence

1. Generate three paths on the same [terrain](../route_map.py). The [original simulator](../route_world.py) evolves six event intensities at 32 ordered sections. Preserve the original five-qubit transport and its effect on all simulations, including the reference. Comparisons therefore target the same stochastic process.
2. For each future, average the largest two event values at each section. Average these results over each of 30 consecutive triples and keep the maximum. A crossing occurs when this maximum is at least 0.75. The target is 100 times its probability under the simulator. Scores split into thirds for Low, Medium and High.
3. Give every estimator the same 48 futures. Store all 48 sorted maxima, summarize distances around 0.75 and compute window means, spreads, crossing rates and maxima. The raw fraction uses one bit per future. The smoother averages logistic functions of the signed distance with width 0.012.
4. The [expanded wave](../route_features.py) uses a complex state indexed by 32 source sections, 8 physical variables and 32 receivers. This is an 8,192-amplitude pure-state simulation, 256 times the site count of the original 32-state walk. Initialize it from the transport, site probabilities and route features. Apply six split steps of phase modulation, a Fourier transform on all three axes, a unit-modulus spectral multiplier and an inverse transform. Verify mass conservation. Extract receiver mass, mass at least four indices away, off-diagonal coherence and eight channel values. The GUI normalizes the displayed site mass to one. This software runs on ordinary hardware. No physical quantum communication is involved.
5. [Train](../scripts/fit_threshold.py) a shared network with 64 and 20 hidden units. It gets 83 pooled features plus 22 wave statistics. Each of six predictions also uses a six-value event descriptor. They share a target and parameters. Each adds a logit correction to the smoothed estimate. Optimize binary cross-entropy against fractional labels with AdamW for 26 epochs. Select the epoch by validation mean absolute error. Train the 83-feature control separately. Both keep the original simulated transport.
6. For each path, the [first Llama pass](../route_probe.py) weighs sustained pressure by the receiver distribution. A continuous final token combines the numerical evidence with embedding vectors for the six event names and A–F. Each suffix can attend to the shared task instruction and itself. The first choice changes the phase field for a second propagation. The challenge pass emphasizes co-occurring events and excludes the first choice from its vote. Both forward passes use all 32 layers including the H200-trained projection. The base and projection remain frozen. The local 7B worker runs on every request. No stored city prediction is in the inference path.
7. Compute three estimates from the same experts using equal weights, first-pass softmax and masked second-pass softmax. Fit a convex combination on 384 separate paths by mean squared error on a 0.05 grid, with a small penalty toward balanced weights. Check once on 96 more. The displayed event pair marks its strongest joint section in each quarter. The score uses the soft distributions, so a visible change in the chosen labels can have little effect when the six estimates agree.

## Scale and separation

| Partition | Worlds | Paths | Purpose |
|---|---:|---:|---|
| Fit | 2,912 | 8,736 | Eight 48-draw groups per path, 69,888 examples |
| Validation | 256 | 768 | Select the epoch for each network |
| Selector calibration | 128 | 384 | Fit the combination using local 7B logits |
| Selector check | 32 | 96 | Check weighted and equal predictions |
| New city test | 48 | 144 | Locked primary evaluation |
| Previous examples | 2 | 6 | Check London and Sydney separately |

The 3,328 development worlds generated 9,984 paths. Each uses 384 input futures and 384 independent label futures, totaling 7,667,712 simulated path futures. The eight groups share a label and the three paths share disturbances. No world crosses partitions. The test uses a separate random stream for the 8,192-draw reference. The first two rows in the table include all eight groups per path. The selector uses the first group only.

The [protocol commit](https://github.com/ornab74/decisions_for_decisions/commit/3515c67) fixes cities, clock, seed, controls and primary metric. Weights and the selector were frozen before the test. The evaluator saves all [forecasts](../routes/v2/predictions.json.gz) before drawing any reference samples. Error intervals use 20,000 paired bootstrap resamples of whole cities, keeping related paths together. They describe variability over this panel under resampling. A single clock, seed and simulator cannot establish performance across all scenarios. The references have finite sampling error.

## Reproduce the experiment

Use a separate checkout for retraining. The following commands assume the dependencies above and a fresh scratch directory. The first two stages reuse existing shards. Use an empty directory when changing the generator.

```sh
python scripts/generate_routes.py ../route-corpus --jobs 3
python scripts/route_design.py ../route-corpus
python scripts/route_gate_data.py ../route-corpus --models PATH --device cpu
python scripts/fit_threshold.py ../route-corpus
```

The [frozen calibration logits](../routes/v2/gate-data.json) allow repeating the fit without new 7B calls by skipping the third command. Training checks those inputs against the regenerated calibration worlds. The [checkpoint](../routes/v2/threshold.npz) includes the baseline, expanded network, feature normalization and selector coefficients. Compare the resulting SHA-256 with [training.json](../routes/v2/training.json) and the pin in [route_estimator.py](../route_estimator.py). Library versions and hardware can affect the result. Review any changed weights before intentionally updating that pin in a separate experiment.

To recompute the independent simulation references, tables and report from the published forecasts, use the original checkpoint and run

```sh
python scripts/evaluate_threshold.py --audit-only
python scripts/route_report.py
python -m unittest test_route_threshold
```

For a new end-to-end run, move the existing predictions archive to a separate location in your experimental checkout first. Run `python scripts/evaluate_threshold.py --models PATH --device cpu` and then rebuild the report. The evaluator refuses to overwrite forecasts. Fresh runs have different request IDs and timings. Use a new test panel for further model selection. The [legacy field hypothesis procedure](ROUTE-LAB.md#testing-the-physical-link-claim) refers only to v1 receipts generated with `--legacy`.
