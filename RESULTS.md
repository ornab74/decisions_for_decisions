# Results and limitations

## Fresh local Llama 2 7B inference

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
