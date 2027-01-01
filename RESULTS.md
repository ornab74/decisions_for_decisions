# Results and limitations

## Version 3 spatial queue experiment

**Question** · Can different destinations change the raw class scores, and what does the direct long-range graph contribute? The [operator trace](results/v3-grid-audit.json) inspects the live model. Its reference scans were computed separately from the Linux GUI. See [how to reproduce both](docs/SPATIAL.md#verification).

The earlier version sent 28 fixed scene descriptions through the transformer. Our comparison of five archived London, Sydney and Seattle runs found the same raw score digest, `9f1ab7b03b04ab2be73a00807b723f7af52cd951868cfe14f07124b3209afdb0`, for every location and time tested. That was possible because the location adjustment followed classification. The new version puts a city prefix and site states inside every destination pass. It also changes the target to simulated six-minute queue occupancy. The two versions' bands have different meanings.

### Four cities at one time

Linux x64, CPU, BF16, four worker threads, Roadscanner, 1 January 2027 at 06:30 UTC. Airport data were off. Both graphs saw identical starting states within a scan. The same UTC instant corresponds to the previous evening in Seattle. The centre scores below use the class order Low, Medium, High.

| City and screenshot | Local clock | Full graph | Centre logits | Low | Medium | High | Nearby only | Largest shift |
|---|---|---|---|---:|---:|---:|---|---:|
| [London](docs/grid-london.jpg) | 06:30 | **High** | `-3.38535, -1.18083, -0.46797` | 3.50% | 31.74% | 64.75% | High | 12.33 pts |
| [Sydney](docs/grid-sydney.jpg) | 17:30 | **High** | `-3.28583, -1.30989, -0.43843` | 3.93% | 28.34% | 67.74% | High | 12.24 pts |
| [Seattle](docs/grid-seattle.jpg) | 22:30 | **Low** | `+0.98362, -1.67217, -4.34537` | 93.02% | 6.53% | 0.45% | Low | 4.84 pts |
| [Tokyo](docs/grid-tokyo.jpg) | 15:30 | **Medium** | `-2.04667, -1.47332, -1.51414` | 22.33% | 39.63% | 38.04% | High | 23.84 pts |

The long links changed the Tokyo band. The nearby-only graph assigned 61.88% to High. With direct long links, High fell to 38.04% and Medium became the largest at 39.63%. The 1.59 percentage point margin is small. The other cities kept their winning bands despite changes in all three scores. Percentages can differ slightly from 100 after rounding.

| Full receipt | City token digest | Centre state digest | All primary logits digest |
|---|---|---|---|
| [London](results/v3-desktop/london.json) | `eda7de85728bc851` | `1a5d756dbe8b46e0` | `05bc7a352d06cf11` |
| [Sydney](results/v3-desktop/sydney.json) | `221c49078ebebbfa` | `99f54176c42835e7` | `32deee5be5fda825` |
| [Seattle](results/v3-desktop/seattle.json) | `661495f74d8fa7c9` | `df05f591a68cfccc` | `a5e0a90e1eff4fb4` |
| [Tokyo](results/v3-desktop/tokyo.json) | `da8642756e54abd9` | `2cc381c350ad4d32` | `659283c519c7a2c4` |

These are the first 16 hexadecimal digits of each SHA-256. The linked JSON files contain the complete digests, site vectors and both sets of 81 three-class outputs. The last column hashes only the primary 81 by 3 logit array. Changing a timestamp, execution ID or city label outside the model cannot change that digest. The following command recomputes the scores and compares the two executions for every city.

```bash
python scripts/verify_receipts.py results/v3-desktop --compare --audit results/v3-grid-audit.json
```

### How well did the four scans approximate the numerical simulation?

After saving all four desktop predictions, we ran [65,536 new queue trajectories per city](results/v3-city-targets.json) from the same starting fields. These are fresh draws from the synthetic process that supplied the training labels. They provide a reference for this numerical experiment only. The demonstration cities are separate from the 24-city test set.

| City | Teacher Low | Teacher Medium | Teacher High | Most frequent | Full graph | Nearby only |
|---|---:|---:|---:|---|---|---|
| London | 1.25% | 15.14% | 83.61% | High | High | High |
| Sydney | 1.97% | 18.85% | 79.17% | High | High | High |
| Seattle | 89.84% | 9.52% | 0.63% | Low | Low | Low |
| Tokyo | 10.14% | 36.16% | 53.70% | High | Medium | High |

The full graph agreed with the most frequent simulated band in three cities. The nearby-only control agreed in all four. In Tokyo, the reference favoured High by 17.54 percentage points over Medium. The direct links moved the model's top score to Medium. This is a concrete case where a large shift made the result worse. It is also a reason to keep the numeric scores and the control visible.

### Controls

Twelve fresh CPU passes each followed the expected sequence of 32 transformer blocks. An observer checked the order of the 128 square projections, 64 attention operations, 64 feed-forward expansions, 32 reductions and the final readout. On each pass the H200-trained projection, classifier weight and bias exactly matched the tensors loaded from the pinned files. Every returned logit matched the observed affine output. All 1,944 class logits across the four independent GUI comparisons matched as well, counting 81 sites, three classes and two graphs per city.

The London repeat had a different execution ID, identical normalized centre state and identical raw logits across both graphs. When we set the direct coupling to zero, both graphs produced identical outputs at every site. The centre logits also matched the original London control exactly. These are CPU comparisons on the same machine and software.

| London intervention | Centre state distance | Raw logits · Low, Medium, High | High score | Nearby-only High |
|---|---:|---|---:|---:|
| Reference | 0.000000 | `-3.38535, -1.18083, -0.46797` | 64.75% | 77.08% |
| Fresh repeat | 0.000000 | `-3.38535, -1.18083, -0.46797` | 64.75% | 77.08% |
| Sydney name and coordinates only | 0.036539 | `-3.20682, -1.34015, -0.48718` | 67.02% | 80.92% |
| Sydney field only | 0.157191 | `-3.12604, -1.14598, -0.76215` | 56.33% | 75.45% |
| Maximum distant queues and inflows | 0.224775 | `-5.09973, -1.27693, +1.34248` | 93.07% | 45.67% |
| Coupling zero | 0.039839 | `-4.03269, -1.13399, +0.13252` | 77.08% | 77.08% |

Distance is the Euclidean distance between L2-normalized centre states relative to London. The identity swap preserved London's local time, offset and all 324 field values. The field swap preserved the exact London token sequence. The deliberately inconsistent inputs test the two pathways separately.

The distant intervention left the centre, all sites within three simulated kilometres and the entire prefix untouched. Setting the distant queue and inflow channels to one changed High by +28.32 percentage points with direct links and by -31.41 points in the control. The difference between these changes was +59.73 points. The control permits information to travel several steps over multiple layers. This comparison only describes the model's response to the chosen perturbation.

In a [separate signed loopback experiment](results/v3-coordinate-check.json) we changed just one digit of London's latitude, from 51.50853 to 51.51853. The city name, longitude, clock, field and token count (74) remained fixed. The three logits changed to `-3.20553, -1.23383, -0.59479`. High moved from 64.75% to 62.45%. This isolates a change in numeric text from changes in sequence length. With the [local signed service](LOCAL_SETUP.md#6-connect-naza-and-roadscanner-on-the-same-computer) running and `ROAD_KEY_FILE` set, run `python scripts/probe_latitude.py --out coordinate.json` for two fresh passes.

### Holding the local clock fixed

We set each local date to 1 January 2027 and time to 06:30, with airport data off. London is the original reference. Other cities now use different UTC instants. Time zone offsets, geographic inputs and simulated daylight still differ.

| City | Band | Low | Medium | High | Raw logits · Low, Medium, High |
|---|---|---:|---:|---:|---|
| London | **High** | 3.50% | 31.74% | 64.75% | `-3.38535, -1.18083, -0.46797` |
| Sydney | **Medium** | 20.62% | 42.78% | 36.60% | `-2.11260, -1.38280, -1.53873` |
| Seattle | **Medium** | 31.72% | 42.54% | 25.74% | `-1.70621, -1.41279, -1.91509` |
| Tokyo | **High** | 6.69% | 29.88% | 63.42% | `-2.92630, -1.43016, -0.67769` |

Sydney changed from High at 17:30 local in the common-UTC comparison to Medium at 06:30. London and Sydney still differed at the same civil time. A different clock changes both the text input and the simulated field.

### Held-out simulation evaluation

A case is one of 24 held-out cities. The target at each centre is the distribution of final occupancy bands across 256 rollouts of the numerical teacher. A match means agreement with the most frequent band. Cross-entropy uses the complete distribution in natural units. Lower losses and total variation indicate a closer match to the synthetic target.

| Predictor | Dominant centre matches | Mean cross-entropy | Mean total variation | All-site matches out of 1,944 |
|---|---:|---:|---:|---:|
| Llama spatial classifier | 21 / 24 | 0.6492 | 0.0751 | 1,824 |
| Linear classifier using four site inputs | 22 / 24 | 0.6376 | 0.0522 | 1,882 |
| Training centre frequencies | 14 / 24 | 1.0277 | 0.3643 | 1,726 |

The Llama grid classified 14 of 14 Low, 2 of 5 Medium and 5 of 5 High centres in this small test. Two Medium cases became Low and one became High. The four-input model had the best overall results here. The all-site comparison contains many correlated Low cases, so it gives a different impression than the centre-only breakdown. No test or demonstration label changed the weights, thresholds or graph strength.

### Paired test of direct links

The [paired evaluation](results/v3-grid-links.json) ran the same 24 cities through both graphs with fixed weights. Direct links changed seven bands and raised the match count from 17 to 21. The largest absolute class probability change averaged 14.22 percentage points per city. Cross-entropy fell from 0.6740 to 0.6520 nats. The full graph lowered loss for 17 cities and raised it for seven. The slight difference between 0.6520 and the unpaired 0.6492 result above comes from separate evaluations with different batch layouts and finite-precision arithmetic.

The mean difference in loss, nearby minus full, was +0.0220 nats. The central 95% of 10,000 paired city resamples ranged from −0.0082 to +0.0534. This descriptive interval includes zero. The sample is small, nearby catchments can overlap and every target is simulated. The result does not establish a general advantage.

[Training report](spatial/report.json) · [Exact training and evaluation data](spatial/training.json.gz) · [Published head](spatial/head.npz) · [Code and limitations](docs/SPATIAL.md)

## Release verification for 3.0.0

All three [native CPU jobs and publication](https://github.com/ornab74/decisions_for_decisions/actions/runs/53112599169) passed. We downloaded all 18 [public release files](https://github.com/ornab74/decisions_for_decisions/releases/tag/v3.0.0) and verified GitHub's digests and the checksum manifest. We compared 186 source files and all ten files in the spatial archive against the tagged commit. The [independent verification record](results/release-3.0.0.json) covers 1,701 Windows portable files, 1,125 Linux x64 files and 1,124 Linux ARM64 files. It also checks the worker source, engine locks, spatial classifier and Linux benchmark records. See [performance and memory measurements](REQUIREMENTS.md#published-linux-cpu-builds).

We also ran a NAZA-format London request through the installed Linux x64 terminal release. The [installed release record](results/v3-installed-london.json) matches the [desktop run](results/v3-desktop/london.json) across all 486 logits and both central hidden-state hashes. The two runs have distinct scan IDs. This verifies reproducibility for that input on this CPU.

---

The following historical tests used other targets or interfaces. The field test below cannot be transferred to the version 3 queue estimate. There is no field accuracy estimate for version 3.

## Archived version 2 local Llama 2 7B inference

The [CPU report](results/llama-local-cpu.json) compares two fresh passes on the trained model. The risk score matrix had the same SHA-256 across both runs. Against the original H200 reference, the first CPU pass matched all 28 risk bands and all 28 surface and visibility bands. The largest absolute score differences were about 0.00002293 for risk and 0.000000395 for surface and visibility. The archived record contains no corresponding 28-scene conflict score matrix.

At the historical Seattle time the new calculation returned Low, with shares of 60.9% Low, 20.7% Medium and 18.4% High. The three complete examples produced Low, Medium and High. The fourth was withheld. The [comparison script](scripts/check_local.py) finishes inference before it reads the archived scores. These are fidelity measurements on simulated scenes.

### Which operations ran during a scan?

The [CPU operation trace](results/llama-forward-trace.json) records a separate scan using the same inference code as the worker. A PyTorch observer recorded the actual calls to linear layers and scaled dot-product attention. It checked all 32 blocks in order, independently of the progress messages and receipt. The observer does not read the H200 predictions. The following counts apply to one batch of 28 scenarios and 25 field probes.

| Operation | Calls |
|---|---:|
| Causal attention across 32 heads | 32 |
| 4,096 by 4,096 query, key, value and output matrices | 128 |
| 11,008 by 4,096 feed-forward matrices | 64 |
| 4,096 by 11,008 feed-forward matrices | 32 |

The 4,096 by 4,096 matrix used on the last 28 scene vectors matched all 16,777,216 FP32 entries of `base.blocks.31.w.attention_wo` in the H200 checkpoint. Of these, 16,777,200 differed from the original base projection decoded at training precision. The selector gave mean risk weights of 24.05% to the lexical expert, 29.83% to context, 11.36% to the final semantic readout and 34.75% to the field expert. Those weights describe one batch and are not measures of causal importance or accuracy.

To repeat this test from a [source installation](LOCAL_SETUP.md#5-source-installation) with PyTorch, run `python scripts/audit_forward.py --device cpu --models /path/to/models`. The [script](scripts/audit_forward.py) accepts `--device cuda` for a GPU test. It raises an error for missing blocks, unexpected devices or a projection that differs from the trained checkpoint. Use [check_local.py](scripts/check_local.py) separately for comparison with the H200 reference.

### Testing the public release

We downloaded all 17 assets from [v2.0.0](https://github.com/ornab74/decisions_for_decisions/releases/tag/v2.0.0) and verified GitHub's SHA-256 digests, the release manifest and every file in the three portable package manifests. The [release record](results/release-2.0.0.json) includes the 144-file source archive check, worker source checks, runtime lock files and links to the installed CPU tests. The portable packages excluded the v1 Seattle table, lexical checkpoint and portable classifier weights. Historical research files remain available separately in the source tree.

The [second Linux check](results/v2-local-installed.json) used the public x64 download with the GUI and terminal running concurrently. The Roadscanner-format GUI showed scan `11856be9…` and the NAZA-format terminal showed `8214b3a7…`. With live weather off, both Seattle simulations displayed 61.1% Low, 20.7% Medium and 18.2% High. Those figures describe the weighted scenarios. The same executable produced no classification for an empty model folder, a one-bit error in a temporary checkpoint copy, or a request for an absent CUDA engine.

A separate [signed service check](results/v2-scanner-clients.json) exercised the patched NAZA CLI, the four Roadscanner client functions and direct requests on a local CPU. For each of four examples the three paths agreed on Low, Medium, High or manual review. The two destination calls each returned a simulated Low band for Seattle. The log recorded all 14 model passes through the projection and four experts. The test covered the signed integration layer. The Roadscanner website, accounts and databases were outside its scope.

Finally, we ran the public Linux x64 executable as a loopback service with four CPU threads. The patched Roadscanner client verified the signed status response. NAZA completed a fresh destination request in 167.95 seconds, with 2,178 tokens, 32 layers and a [distinct scan ID](results/v2-local-installed.json). See [instructions for both clients](LOCAL_SETUP.md#6-connect-naza-and-roadscanner-on-the-same-computer).

## Destination study with observed pavement

The frozen destination-only model predicted **Low at all 411 eligible Finnish stations** in a single winter check. It matched 12 of 411 derived pavement bands (2.92%) and missed all 162 High bands. Always Medium matched 237 of 411. The local control made the same categorical predictions. Road surface categories are a proxy and cannot measure a person's travel risk. [Protocol](results/FIELD_PROTOCOL.md) · [Scores](results/field-scores.json) · [Input sensitivity after the test](results/sensitivity.json)

For Linux desktop scans, memory measurements, disk use and timing, see [system requirements](REQUIREMENTS.md). [Historical v1 parity](results/parity.json) checks whether the implementation preserved the CPU and motion models. It supplies no evidence of real-world accuracy.

## Simulation results

The scene and motion results below come from synthetic inputs. The risk target is a rule in [simulate.py](simulate.py). The reported scores measure agreement with that rule. No measured road outcomes, cameras or verified crash probabilities appear in these tests.

## H200 run

One NVIDIA H200 ran 16 epochs. The lowest validation loss selected epoch 15. The run updated 18,837,072 parameters in 65.6 seconds including feature extraction and evaluation. This excludes installation, base download, vision training and transfer.

| Overall risk classifier | Held-out combinations | New phrases | Paired rewording |
|---|---:|---:|---:|
| Lexical | 99.48% | 54.75% | 49.91% |
| Nonlocal context lattice | 99.66% | 71.06% | 75.86% |
| Dense Llama readout | 98.80% | 70.17% | 79.98% |
| Separate fields | 100.00% | 97.99% | 99.91% |
| Uniform blend | 99.91% | 75.98% | 87.54% |
| Learned selector | 100.00% | 95.53% | 99.14% |
| Standalone CPU model | 99.66% | 55.64% | 50.17% |

The separate-fields classifier matched or exceeded every other individual classifier and the learned selector on all three splits. The selector beat the uniform blend on each. Neither result establishes performance on real road scenes.

These are **raw accuracies before abstention**. The new-phrases partition was used to diagnose the first run. The paired rewording set was reserved for the final evaluation. It expresses the same held-out conditions as the first column in a different way. The paired observations are correlated. Do not average the columns as independent samples.

| Selector metric | Held-out combinations | New phrases | Paired rewording |
|---|---:|---:|---:|
| Risk macro F1 | 100.00% | 94.98% | 99.01% |
| High risk recall | 100.00% | 99.54% | 99.82% |
| Surface and visibility accuracy | 100.00% | 98.66% | 98.97% |
| Traffic conflict accuracy | 100.00% | 95.98% | 99.48% |
| Risk calibration error (10 bins) | 0.00% | 1.68% | 1.15% |
| Accepted by review policy | 1164 / 1164 | 0 / 895 | 0 / 1164 |

Of 1164 accepted held-out combinations, 1164 matched the simulator and 0 crossed from High to Low. Unverified wording is always flagged for review even if a head assigns a high score. Human review is also required for accepted scenes.

[Reloaded sample outputs](h200/predictions.txt) are included. [H200 metrics](h200/report.json) contain confusion matrices in Low, Medium, High order, with actual labels by row. They also record the temperatures, mean routing weights, calibration error and Brier scores. The [earlier three-expert run](results/first-run.json) scored 62.35% on new phrases. The final run changed the router, schedule, calibration and expert set together. The comparison cannot isolate a single cause. [CPU metrics](cpu/report.json) come from an independently trained model.

## YES / NO screening

The [offline generator](simulate.py) produced 22,878 candidates. 18,933 passed the exact scene and label checks. The remaining 3,945 violated simulator constraints. For example, the simulator excludes dry pavement during heavy rain. The checks reject unrecognized strings, mismatched targets and duplicate normalized text. A YES is a filter result, never a guarantee against poisoning.

| Partition | Rows | Purpose |
|---|---:|---|
| train | 9505 | Fit experts |
| dev | 1225 | Select epoch |
| route | 2492 | Fit selector with alternate descriptions |
| cal | 2488 | Fit temperatures |
| test | 1164 | Evaluate held-out combinations |
| stress | 895 | Evaluate new words and combinations |
| challenge | 1164 | Evaluate paired rewording |

The generator keeps weather, surface, traffic and obstacle combinations together across road types. Paired rewordings stay on the same side of the training boundary. [Approved archive](results/approved.zip) rows contain observation text and integer labels in the order risk, conditions, conflict. Zero, one and two mean Low, Medium and High. Recreate with `python pack_data.py`. [All votes](results/votes.md) are in generator order. [Screen examples](simulations.md) are separate filter tests.

## Nonlocal surface experiment

Two simulated occupancy grids are sampled one second apart. The lattice is 12 rows by 16 columns at 1 metre per cell. The ordinary target is whether one object will occupy the center four columns two seconds later while remaining in the grid. For constant velocity the extrapolated position is `3 p(0) − 2 p(−1)`. This simple kinematic baseline is exact under the simulator assumptions. The neural comparison tests what each model can recover from the frames. A local 3 × 3 readout can lose the previous position. The nonlocal model attends to every cell. Neither network receives the answer.

| Test | Local accuracy | Nonlocal accuracy | Nonlocal recall |
|---|---:|---:|---:|
| Intact frames | 87.50% | 99.17% | 99.12% |
| Gaussian noise (σ = 0.08) | 81.39% | 91.94% | 81.58% |
| Prior frame shifted one column | 71.39% | 73.89% | 56.14% |
| Prior frame erased | 61.67% | 51.94% | 48.25% |
| Frame order reversed | 58.89% | 58.61% | 28.07% |

The simulator kept 1,440 unique motion pairs for training and 360 for testing. Always predicting outside gives 68.33%. The [vision report](h200/vision.json) includes recall and specificity. The trained interface requires two valid one-object masks and rejects missing frames.

## Impossible prediction control

[Counterfactual experiment](counterfactual.py) pairs each history with opposite outcomes from a fair bit chosen after the last frame. Any ordinary decision sees identical inputs in each pair and therefore gets exactly one of the two right. The fictional branch is given the future bit by assumption, violating ordinary causal order. It does not participate in training or inference. Run `python counterfactual.py h200` to reproduce the [paired results](results/fork.json).

The provenance tags distinguish SIMULATED scenarios, IMPORTED user observations, DERIVED model scores and the ASSUMED-IMPOSSIBLE future readout. Real-world accuracy is UNKNOWN.
