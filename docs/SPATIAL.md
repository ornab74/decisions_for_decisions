# Inside a destination scan

A scan estimates which of three **simulated queue occupancy bands** will contain the destination cell after six synthetic minutes. The user supplies one place. The program can run entirely offline. The only static geographic source is the bundled [GeoNames extract](../assets/README.md). If the user enables airport data, nearby observations can influence synthetic starting values.

**Real road risk remains unknown.** There is no device location, trip origin, road topology, actual queue, traffic camera, GPS fix or hidden measurement. In this experiment a nonlocal edge is a direct connection between simulated cells separated by at least three kilometres. It is a numerical operation. A different model response to two cities establishes input sensitivity. Field validation would require a different study.

## Why the earlier raw scores matched

The 2.0 destination method sent the same 28 descriptions of hypothetical scenes to the Llama scene classifier on every invocation. Llama recomputed the same answers. Location and time entered the weights applied afterwards. A fresh invocation and a changed input are distinct properties.

Version 3 submits the resolved city and a varying spatial field directly to the transformer. It changes the prediction target too. A previous scenario risk band and the new queue occupancy band cannot be compared as two estimates of the same quantity. The scene classifier remains available for five-field observations. The old templates and flow model are excluded from the desktop build.

## From one field to a graph

1. [Place resolution](../places.py) uses the local index, region qualifiers and time zones. A city resolves to its centre. Coordinates are allowed with an approximate local clock. Two aliases resolving to the same place should give the same input at a fixed time. A street prefix does not imply street-level accuracy.
2. [Initial conditions](../city_grid.py) project neighbouring settlement centres within 35 km into an east/north tangent plane. Population, distance, the direction of surrounding settlements, daylight, local hour, weekday and season help construct a hypothetical field. A location without surrounding points still has a clock, coordinates and a zero density surface.
3. [Initialization](../grid_priors.py) applies rotations and controlled bit flips to a 16-component vector in NumPy. It launches a nearest-neighbour walk with a potential depending on the initial geography. The mean normalized occupancy over nine times contributes to the starting field. This calculation uses ordinary numerical linear algebra. Both inference arms receive the same initial field.
4. Each of 81 sites has four bounded continuous channels in a fixed order. They encode queue occupancy, incoming demand, loss of grip and loss of visibility. All are simulated. The field is ordered north-west first, one kilometre per step, row-major. The centre index is 40. Distances describe this constructed grid. The layout is independent of any street map.
5. [The prefix](../grid_spec.py) contains the canonical city, latitude, longitude and local minute with offset. A fixed instruction supplies the horizon and `[action]road_review[/action]`. The worker constructs it from validated values. The app sends no arbitrary instruction string to the model.

The synthetic starting conditions matter. The program has explicit rules for density, commuting peaks and weather exposure. Those assumptions can be wrong for a particular city, holiday or hour. In particular, a public holiday on a weekday uses the ordinary weekday multiplier.

## What the 7B model computes

The [grid encoder](../grid_llama.py) uses the verified Llama 2 7B Chat Q8_0 file. Each channel interpolates between a pair of embeddings from this model. The endpoints are empty and queue, quiet and busy, dry and ice, clear and fog. The sum includes the embedding for road, scaled to the typical endpoint norm. These continuous site tokens carry the starting conditions. They contain no desired output label.

A causal text prefix precedes two independent copies of the site tokens. The spatial rotary positions alternate east and north coordinates over frequency pairs. Each of Llama's 32 transformer blocks uses its original query, key, value and feed-forward matrices. The output projection in block 31, counted from zero, uses the full trained 4,096 by 4,096 H200 matrix.

For each block the first 16 heads at a site can read the prefix and the site's own state. The other 16 heads at that site read an explicitly masked graph. A prefix position can never read a site. Both branches use the same prefix projections. The site sequences go into separate equally sized batch rows during attention. This prevents cross-arm reads and aligns the reductions in the two arms when their masks are equal.

For sites `i` and `j` define `d` as their Euclidean distance and `degree_i` as the number of cardinal neighbours. The attention prior on the graph is

```text
F_ij = exp(-d_ij / 2.5) × 1[d_ij >= 3], normalized to sum to one in each row
A_ij = 1[i = j] + 1[d_ij = 1] + coupling × degree_i × F_ij
attention_ij = softmax_j( q_i · k_j / sqrt(128) + log(A_ij) )
```

In the last line `k_j` denotes the projected key vector. A prior of zero masks the edge. The primary graph uses a default coupling of 0.85. The control uses zero in every block. Both branches permit many hops via adjacent cells across successive layers. The control removes only the direct long links. The final layer trace recomputes centre attention from the actual rotary queries, keys and mask in FP32. The value shown as far attention sums the weights for distances of at least three over the mean of the 16 spatial heads. The four strongest such cells supply the dashed lines. Neither this visualization nor the control branch adjusts the result.

The worker takes the final normalized 4,096-dimensional state at each site, applies L2 normalization and then [one trained affine readout](../grid_model.py). For each site the formula is `z = W h + b`. The three entries are classifier logits in Low, Medium, High order. They are distinct from the language model's vocabulary logits. The maximum at index 40 of the primary graph sets the displayed band. The only conversion to percentages is softmax over those three numbers. No city multiplier, risk threshold, template selection, random seed or stored answer is applied to these scores during inference.

This is a learned approximation to a six-step numerical experiment. One graph forward pass predicts the state at the horizon. The 32 transformer blocks are not traffic minutes. The stochastic rollouts described below are training targets and never run inside a desktop prediction.

## Training and evaluation

[The generator](../grid_training.py) draws 136 distinct GeoNames IDs across three population strata with seed 39017. It holds out a 100 km buffer around London, Sydney, Seattle and Tokyo before sampling. The closest sampled places are about 211, 1,681, 909 and 674 km from those cities respectively. These four cities are demonstrations, separate from the test split.

The training, development and test sets have 96, 16 and 24 cities. Some fields have a localized demand or weather perturbation. The training set also includes changes to edge strength. Each site has a capacity of 24. For each grid an independent generator starts 256 stochastic rollouts with a binomial occupancy. At each of six simulated minutes it computes incoming pressure from adjacent cells and a separate distance-decaying transport kernel. It then draws Poisson arrivals and service completions. The queue is clipped between zero and capacity. The target distribution is the fraction of rollouts in each band at the end.

| Band | Simulated fraction occupied | Slots occupied out of 24 |
|---|---|---|
| Low | Below 0.50 | 0 to 11 |
| Medium | At least 0.50 and below 0.85 | 12 to 20 |
| High | At least 0.85 | 21 to 24 |

The base and H200 weights are frozen for this experiment. One training pass extracts the site states. The [fitting code](../scripts/fit_grid.py) learns 12,291 dense parameters, three rows of 4,096 coefficients plus three biases. It averages two losses with equal weight. One is soft-label cross-entropy at the centre. The other is the mean over all 81 sites, including the centre. Features are centred and scaled during optimization. The transform is folded into the final affine matrix and bias. L-BFGS fits four L2 penalties. Development loss selects one. Neither the demonstration cities nor test labels select any model parameter.

The [report](../spatial/report.json) includes the tested penalties, frozen file identities, full split IDs, confusion matrices, mean cross-entropy, squared distribution error and total variation. Two comparisons use the training centre frequencies and a regularized classifier on the four raw site channels. A more expensive representation need not be more accurate. Reported test counts compare the predicted band with the most frequent simulated outcome. There are **24 test centres**. The 1,944 site scores include correlated neighbours. Different city IDs can have overlapping catchments. The closest test city to any training city is about 9 km away. This evaluation does not measure field accuracy or establish an advantage over a different tuning method.

## Reproduce training

Use the [source installation](../LOCAL_SETUP.md#5-source-installation) with Python 3.12, a compatible PyTorch build and NumPy. The spatial head was fitted on CPU. It reuses the earlier H200 projection. CUDA is selectable on a compatible machine. Training requires additional memory beyond the application because it retains hidden states for all microbatches between layers. Choose a new output directory for each run. The shipped weights remain untouched.

```bash
python -m pip install -r requirements-live.txt
python weights.py inference --dest models
python weights.py spatial training --check
python scripts/encode_grid.py --base models/llama.bin --device cpu --batch 8 --out runs/reproduction --dataset spatial/training.json.gz
python scripts/fit_grid.py runs/reproduction --out runs/fit
```

Omit `--dataset` to regenerate all inputs and Monte Carlo labels. The canonical JSON SHA-256 must match `043dd439a64c4120ce758ce0cae9312036baa9b479e2d60ab5180c5a6feb36bc`. The supplied gzip file makes the same inputs available if a different time zone database or numerical library changes regeneration. It is included in source and downloadable with `python weights.py training`. The app does not load training data.

The original unpaired training encoder is preserved at [848fc16](https://github.com/ornab74/decisions_for_decisions/tree/848fc1630c5ac66d1b63f2bd34f36358a8d62556d15501a8c83d7d37f8d857c7). Serving subsequently aligned the two branch layouts during attention and added diagnostics. The training path uses one branch. The scripts record the exact encoder and activation hashes for each run. Different tensor precision, thread counts, libraries or hardware can produce different floating-point results. Verify the published weights by their pinned byte hashes.

## Do direct links improve the prediction?

Run the paired evaluation separately after fitting. The published classifier is locked by digest. Each of the 24 held-out primary fields enters both graphs simultaneously. Both predictions are scored against the same six-minute rollout distribution, including the original long-range transport terms. This evaluates whether direct links help approximate that *one fixed target*. It does not simulate a second teacher without distant transport. No parameters are updated.

```bash
python scripts/evaluate_links.py --models models --device cpu --batch 8 --out link-test.json
```

The primary measure is mean centre cross-entropy in natural units. The difference uses nearby-only loss minus primary loss, so a positive number favours the direct links. A secondary measure counts dominant bands. A fixed-seed resample of the 24 paired city differences gives descriptive percentiles. The [full link test](../results/v3-grid-links.json) includes both sets of centre logits and the target proportions for every test city. Batching and padding can introduce small differences from the unpaired training-time evaluation.

## Check the four demonstration targets

This optional step reads the [four desktop receipts](../results/v3-desktop) after verifying their integrity and the displayed softmax values. The script takes the starting grid from each receipt, then runs 256 new batches of 256 numerical trajectories per city. Seeds 80000 through 81023 cover London, Sydney, Seattle and Tokyo in that order. These seeds differ from the training and test draws. The resulting frequencies refer to the same synthetic process that defined the training task.

```bash
OPENBLAS_NUM_THREADS=1 python scripts/check_city_targets.py --out city-targets.json
```

This check can run on CPU without the base file. It never makes a new Llama prediction. See the [new trajectory counts](../results/v3-city-targets.json) and the [comparison with the four saved predictions](../RESULTS.md#how-well-did-the-four-scans-approximate-the-numerical-simulation). On Windows, set `$env:OPENBLAS_NUM_THREADS="1"` in PowerShell and run the Python command without the environment assignment.

## Verification

Use a source installation with the same PyTorch version and processor precision as the desktop when requesting exact cross-process equality. The CPU comparison used four inference threads. The first command performs fresh model work on the four cities plus controls. The second checks saved GUI or TUI JSON files without running the model. Use a directory containing one Roadscanner receipt per reference city at the same instant, with the default coupling and airport data off.

```bash
python scripts/audit_grid.py --models models --device cpu --out audit.json
python scripts/verify_receipts.py scans --compare --audit audit.json --csv comparison.csv
```

At every scan the observer checks the ordered sequence of 128 square projections, 64 attention operations, 64 feed-forward expansions, 32 feed-forward reductions and one spatial readout. It compares the actual final attention matrix, readout weight and bias to the files. It independently compares the normalized centre state hash and all 486 returned logits to the inputs and outputs of the observed affine operation. The observer forwards each call to the original PyTorch operation. It never reads reference scores.

| Intervention | Fixed | Changed | What it tests |
|---|---|---|---|
| Repeat London | All model inputs | Execution identity | Stability across fresh passes |
| Identity only | London clock, offset and all 81 site vectors | Canonical city and coordinates | Direct token pathway |
| Field only | London prefix | All 81 site vectors replaced with Sydney's field | Continuous input pathway |
| Distant queues only | Prefix and all sites closer than three kilometres | Distant queue and inflow channels set to one | Transmission from distant site states |
| Coupling zero | All text and site inputs | Both graph masks become nearest-neighbour | Numerical control and branch isolation |
| Matched civil time | Calendar date and local 06:30 | City, UTC offset and simulated geography | Reduces local-hour confounding |

The two mixed-city interventions are deliberate synthetic controls. They are never presented as actual trips. A one-layer unit test separately perturbs a far site and checks that it reaches the centre through the direct graph alone in that layer. The twenty-four city holdout, the operator audit and the intervention checks answer different questions. None of them establishes remote sensing.

See also the [setup guide](../LOCAL_SETUP.md), [measurements](../REQUIREMENTS.md) and [results](../RESULTS.md).
