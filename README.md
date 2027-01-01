# Road review

## Six Minutes Ahead

| [<img src="docs/film/Poster.jpg" width="440" alt="Six Minutes Ahead poster showing a red light through a rain-streaked windscreen">](https://github.com/ornab74/decisions_for_decisions/releases/download/film-six-minutes-ahead/Six-Minutes-Ahead.mp4) | [<img src="docs/film/Preview.gif" width="440" alt="Animated preview of London traffic, the simulation grid and the Tokyo result">](https://github.com/ornab74/decisions_for_decisions/releases/download/film-six-minutes-ahead/Opening.mp4) |
|:---:|:---:|
| **[▶ Watch the full documentary](https://github.com/ornab74/decisions_for_decisions/releases/download/film-six-minutes-ahead/Six-Minutes-Ahead.mp4)** · 24:45 | **[▶ Watch the preview](https://github.com/ornab74/decisions_for_decisions/releases/download/film-six-minutes-ahead/Opening.mp4)** · 1:59 |

What can a city name tell you about the next six minutes on the road? Follow Graylan’s work from NAZA and Roadscanner to four local Llama 2 runs. The film imagines two collisions. The software simulates traffic queues, and its ability to predict real crashes remains unproven.

[Film release, English subtitles and checksums](https://github.com/ornab74/decisions_for_decisions/releases/tag/film-six-minutes-ahead) · GitHub may download the MP4 for playback in your video player.

---

**[Route lab v2 · 48-city experiment](docs/THRESHOLD.md)** — Enter a destination to compare three simulated paths. Two local Llama 2 passes weight six event experts using a 13-qubit simulated walk. Across 144 held-out paths, mean error fell from 3.54 points for raw sampling to 1.79 for the full pipeline. The plain trained model scored 1.74. The test could not establish a separate benefit from Llama weighting or the larger walk. [All paths](routes/v2/comparison.csv) · [Controls and uncertainty](docs/THRESHOLD.md#results-across-48-new-cities) · [Original London and Sydney experiment](docs/ROUTE-LAB.md)

The comparison measures agreement with a longer simulation. The physical road-link hypothesis remains untested. The default starting point and all roads are simulated. Run `python app.py route "London UK"` after [source setup](docs/THRESHOLD.md#run-a-fresh-scan). The v3.0.0 downloads below predate Route lab.

**3.0 · Windows and Linux · Local Llama 2 7B · GUI and terminal**

Enter one city or a coordinate pair. Road review feeds the **place, coordinates, local time and 81 simulated cells directly into Llama 2 7B**. Two attention graphs run within the same forward pass. The application displays the predicted queue occupancy band six simulated minutes later, the three raw class logits, their softmax percentages and a comparison with long edges turned off.

> [!WARNING]
> The queue is simulated. Current road safety, traffic, route and the user's location remain unknown. No field study has validated these bands. Do not use them to make driving, dispatch or vehicle-control decisions.

[Download v3.0.0](https://github.com/ornab74/decisions_for_decisions/releases/tag/v3.0.0) · [Setup and troubleshooting](LOCAL_SETUP.md) · [RAM and disk](REQUIREMENTS.md) · [Grid verification](docs/SPATIAL.md#verification) · [Layer and weight trace](results/v3-grid-audit.json) · [Release tests](.github/workflows/desktop.yml) · [Original H200 backup](backup/README.md) · [Research paper](#paper)

| Platform | Download | First launch |
|---|---|---|
| Windows x64 | [Installer](https://github.com/ornab74/decisions_for_decisions/releases/download/v3.0.0/RoadReview-3.0.0-Windows-x64-setup.exe) · [Portable ZIP](https://github.com/ornab74/decisions_for_decisions/releases/download/v3.0.0/RoadReview-3.0.0-Windows-x64-portable.zip) | Start menu or `RoadReview.exe` |
| Linux x64 | [Archive and installer](https://github.com/ornab74/decisions_for_decisions/releases/download/v3.0.0/RoadReview-3.0.0-Linux-x64.tar.gz) | Extract, then `./RoadReview` |
| Linux ARM64 | [Archive and installer](https://github.com/ornab74/decisions_for_decisions/releases/download/v3.0.0/RoadReview-3.0.0-Linux-arm64.tar.gz) | Extract, then `./RoadReview` |

Check the [package hashes](https://github.com/ornab74/decisions_for_decisions/releases/download/v3.0.0/SHA256SUMS.txt) and keep the extracted folder together. Linux users can run `./install.sh` for a per-user installation. The GUI and terminal share the same model directory.

### Start in the desktop

1. In **Models**, read the [Llama 2 license](h200/LICENSE) and [use policy](h200/USE_POLICY.md). Select **CPU**, **NVIDIA GPU** or **Auto**, choose a weight folder, then **Install and activate**. Allow 12 GB of free disk for CPU setup or 26 GB for CUDA. The application downloads an isolated Python engine, hash-checked PyTorch wheels and 7.24 GB of weights and metadata.
2. In **Destination**, enter `London, UK` or another place. Leave airport weather off for a fully offline simulation. Confirm the resolved city and clock.
3. Choose **Simulate destination**. The white square marks the centre. Dashed lines show where the centre gives the most attention among the permitted distant cells in the last layer. **Models** shows processor, layers, scan ID, token count and runtime.
4. Use **Scene lab** to submit five observations to the earlier expert selector. The separate **Surface lattice** tab is a two-frame motion experiment.

![Linux application after a fresh London scan with the city and site tokens inside Llama](docs/grid-london.jpg)

[Four-city comparison](RESULTS.md) · [How the attention graph works](docs/SPATIAL.md) · [Read the research note](#paper) · [Download the spatial readout and training data](https://github.com/ornab74/decisions_for_decisions/releases/download/v3.0.0/RoadReview-spatial.zip)

### Start in the terminal

On Windows use `.\RoadReview.exe` in place of `./RoadReview`. Use `--device cuda` instead of `--device cpu` for a compatible NVIDIA GPU.

```bash
./RoadReview setup --device cpu
./RoadReview verify
./RoadReview tui
./RoadReview destination "London, UK" --at 2027-01-01T06:30Z --json
./RoadReview destination "Sydney, AU" --at 2027-01-01T06:30Z --json
./RoadReview self-test
```

The terminal supports `/models`, `/folder`, `/device`, `/download` and `/verify`. Enter a destination directly or use `/scene`. For weight transfers, the [standalone downloader](weights.py) supports `python weights.py inference --dest models` and `--check`. Missing or damaged files stop a scan.

### Upgrading

Use **Verify and use existing installation** if the previous 7.24 GB of model files and CPU or CUDA engine are installed. The new application includes and verifies the spatial classifier. Restart any signed service with the same version. For a fresh machine, use the [step-by-step instructions](LOCAL_SETUP.md). To retain receipts for the current session, launch `./RoadReview gui --receipts scans` or `./RoadReview tui --receipts scans`. These optional JSON files contain resolved coordinates. Keep personal queries private.

<a id="paper"></a>

## City-conditioned spatial attention in Llama 2 7B

*Software research note, version 3.0.0. This experiment uses synthetic queue targets. It has not undergone external peer review.*

### Question

Can two destination queries change a transformer's internal spatial computation before a classifier makes a decision? A second question asks which part of the input accounts for any difference. A city string can change a text embedding. A simulated city can also change a tensor of spatial inputs. A defensible experiment should vary each pathway separately, then turn long links off without changing either input.

Version 2 performed a fresh forward pass on the same 28 hypothetical descriptions for every place. Those raw vectors could be identical for Seattle and Sydney because location entered afterwards in a weighting step. Comparing execution IDs only showed that inference had run again. In version 3, the identity of the city, the contents of the spatial field and the effect of distant edges can be tested independently.

### Model and target

The pinned Q8_0 base file is unchanged. The H200-trained 4,096 by 4,096 attention output matrix replaces the entire corresponding projection in the final transformer block. Only this dense update from the earlier training run participates in the destination encoder. The four experts and selector continue to handle the separate five-observation scene task. A new 12,291-parameter spatial classifier is fitted on the normalized final states of the frozen city encoder. No part of this update requires a new cloud GPU.

A local index supplies the resolved city, coordinates, time zone, population and nearby settlement locations. A model of commuting time, daylight, weather exposure and settlement density supplies hypothetical initial conditions. A four-qubit state-vector simulation and a nearest-neighbour graph walk generate the initial approach pattern. That part is ordinary computation in NumPy. It has no access to hidden states of the physical world.

The encoder receives a causal prefix containing place and time. It appends 81 site embeddings to represent a nine by nine square. Each embedding interpolates between endpoint vectors for initial queue, incoming demand, grip loss and visibility loss. The placement of each site is encoded using two-dimensional rotary coordinates. Each transformer block dedicates 16 attention heads to text context and 16 to spatial interaction. The spatial heads have an additive log prior that admits self-links, cardinal neighbours and distance-weighted connections of at least three simulated kilometres. Another branch shares the prefix and starting field and disables those direct long links in all 32 blocks. Equal-length attention sequences keep the two computations numerically comparable.

One primary centre vector enters a three-output classification layer. The largest centre logit selects the band. The Low, Medium and High percentages are the softmax of those three logits. The control branch is measured separately. The input grid, place identity and clock have no downstream path into the calculation after that projection. The classifier logits are the raw scores of the queue task. The model does not generate a sentence and parse a band out of it.

### Synthetic supervision

Each city grid initiates 256 stochastic queue trajectories over six minutes with storage for 24 units per site. Demand and neighbouring occupancy influence arrivals. Grip, visibility and spillback influence service. The training distribution counts trajectories ending below half capacity, at half to below 85 percent, or at least 85 percent full. The loss averages centre and all-site cross-entropy. The numerical teacher supplies targets during training. At inference the transformer approximates the teacher's six-minute endpoint in one pass.

The 96 training cities supply 7,776 correlated site states. Sixteen development cities select the regularization strength. Twenty-four held-out cities supply the test results. A 100 km exclusion zone around each of the four demonstration cities separates those examples from all three partitions. The generator, exact inputs, target counts, source hashes, split identifiers, selected penalty and baselines are available in the [reproduction guide](docs/SPATIAL.md#reproduce-training) and [training report](spatial/report.json).

### Findings and limitations

At 06:30 UTC on 1 January 2027, the Linux desktop returned High for London (64.75%) and Sydney (67.74%), Low for Seattle (93.02%) and Medium for Tokyo (39.63%). The [screenshots and raw centre logits](RESULTS.md#four-cities-at-one-time) show that even the two High results have different underlying scores. An independent CPU run matched all 1,944 class logits across both graphs in the four cities. A repeat of London was identical. Changing only its latitude from 51.50853 to 51.51853 with the whole simulated field held fixed moved High to 62.45%.

Turning on direct long links changed the top band for seven of 24 held-out cities. The full graph matched the most frequent simulated band in 21 cases, compared with 17 in the nearby-only control. A simpler four-input classifier matched 22. The mean cross-entropy improvement from direct links was 0.022 nats and a descriptive resampling interval included zero. On the four demonstration cities, [fresh numerical simulations](results/v3-city-targets.json) agreed with the full graph on three. In Tokyo, the nearby-only graph got the dominant band right and the full graph missed it.

These observations establish a response to location inside the model. The limited synthetic results leave accuracy on actual roads unknown.

The training generator can reward relationships built into its own assumptions. Population is an imperfect proxy for demand. Grid connections ignore the road network, water crossings and physical barriers. A common UTC comparison changes civil time, and a common civil-time comparison changes sunlight and UTC offset. A controlled identity swap helps isolate the text pathway by holding even the clock offset fixed. It is a model probe with deliberately inconsistent geographic inputs.

Long-distance attention here describes an edge in a matrix. Nearby connections can also propagate information across multiple blocks. A large attention weight is not a measurement of vehicles or a causal estimate of a road's influence. Establishing a field claim would require independent, time-aligned queue measurements at real sites. A model that only knows a destination cannot distinguish otherwise identical inputs in which an unreported crash did or did not occur.

[Exact equations and replication steps](docs/SPATIAL.md) · [Operator trace](results/v3-grid-audit.json) · [Results and baselines](RESULTS.md) · [Linux and Windows setup](LOCAL_SETUP.md)

---

> [!NOTE]
> **Historical paper for versions 1 and 2** · The following original study preserves the H200 training procedure, earlier destination weighting experiment, field outcomes and limitations. Its scenario tables, old commands and performance figures describe those versions. The version 3 queue model is documented above.

# What can a destination tell us about a road?

## A study of ordinal decisions, simulated traffic, long-range interactions and a prospective pavement check

**Research report · Seattle model revision [seattle-low-v1](https://github.com/ornab74/decisions_for_decisions/tree/seattle-low-v1) · 1 January 2027**

This repository report accompanies a software release. It has not undergone external peer review. The code, checkpoints, selected predictions, analysis protocol and retained observations are available for inspection. The report identifies which experiments use generated scenes, which use observations and which depend on deliberately fictional assumptions.

### Abstract

A driver may know a destination while having little information about the roads between here and there. This study asks how much can be inferred from that limited input, what is gained by explicitly simulating possible conditions, and where an inference system should stop. We examine the question through three tasks. A scene classifier reads five structured observations and answers three ordered questions. A motion experiment uses two synthetic frames to predict entry into a corridor. A destination simulator assigns weights to a fixed set of scenes using geographic context, time, a graph model and a learned traffic ensemble. A shared desktop makes their differences visible.

For scene classification we trained four experts and a selector with a dense update to the final attention output projection of Llama 2 7B. The complete trainable state contained 18,837,072 parameters. The selected model reproduced all 1,164 held-out combinations of a synthetic rule system. Accuracy before abstention was 95.53% on a separate wording stress set. An expert that represented the fields independently performed better than the mixture on that set. In the motion experiment, attention across a small frame raised clean simulated accuracy from 87.50% to 99.17%. The advantage largely disappeared under misregistration. When one observed frame was removed, the attention model performed worse than the local alternative.

The destination experiment used a different information budget. No road scene was observed. A five-member traffic ensemble learned from simulated queues and improved conditional agreement with the simulator's risk rules from 84.76% to 87.25% when the weather category was supplied. A control using fixed seeds performed nearly identically. The final destination band combined these conditional predictions with a spatial distribution over hypothetical approaches. A single verified H200 supplied 28 conditional score rows. Storing those rows made the complete destination calculation reproducible on ordinary CPUs without rerunning the large model.

Before reading station outcomes, we published predictions for 529 public Finnish sites and an analysis plan. Of 411 eligible pavement observations, 12 fell in the Low reference band, 237 in Medium and 162 in High. The location-only system predicted Low across the entire evaluation. Its mean absolute error was 1.365 bands. Always predicting Medium yielded 0.423. The long-range graph and its local control made identical categorical decisions. On the 238 eligible sites with nearby airport data, adding a weather snapshot increased exact matches from 2.94% to 46.22%. Even this variant missed every High surface band. The evaluation measures correspondence with a pavement proxy during one winter snapshot. It supplies no estimate of travel incident probability.

The main result is a separation between learning a conditional decision and identifying which conditions actually occurred. Extensive training can make the first calculation nearly exact in a controlled environment. The second requires information that distinguishes the candidate situations. The software preserves that distinction in the user interface, the signed scanner protocol, the release artifacts and the evaluation code.

### Contents

| Part | Question |
|---|---|
| [1. Research question](#question) | What information reaches each model? |
| [2. The one-field interface](#one-field) | How does a destination become a reproducible query? |
| [3. Scenario construction](#scenarios) | Where do the labels come from and what does screening test? |
| [4. Model architecture](#architecture) | Which parts of Llama 2 change and how do the experts differ? |
| [5. Training and selection](#training) | How are ordinal errors, routing, calibration and review handled? |
| [6. Scene results](#scene-results) | Which claims survive rewording and abstention? |
| [7. Spatial dynamics](#spatial) | What does a long-range lattice compute? |
| [8. Traffic and entropy](#traffic) | How are queues, timing variability and uncertainty represented? |
| [9. Destination decisions](#aggregation) | How do the components produce one band? |
| [10. Motion and counterfactuals](#motion) | When does global attention help, and what could an oracle change? |
| [11. Field protocol](#field) | How were predictions fixed before the pavement reports? |
| [12. Field results](#field-results) | What failed, how badly and for whom? |
| [13. Portable inference](#portable) | What is actually computed on a laptop? |
| [14. Integration and preservation](#integration) | What crosses the network and what can be restored? |
| [15. Interpretation](#conclusions) | What innovations are useful, and what evidence is still missing? |
| [Reproduction ledger and references](#ledger) | Where can each result be checked? |

<a id="question"></a>

## 1. Research question and information budget

### Three experiments behind one interface

Consider two conversations. In the first, a user describes an urban street, rain, moderate traffic, an unobstructed lane and wet pavement. In the second, the user types the name of a city. The same person may want the same three possible answers in both conversations. The evidence available to the inference system changes substantially. The first interaction describes several variables directly related to the target. The second identifies a region containing thousands of roads, many possible routes and potentially incompatible conditions. A useful study should keep those distinctions visible even when both results are displayed as three colored bars.

The first task is **conditional scene review**. Given a structured description, can a trained system recover the classifications assigned by a published set of simulation rules? This task has an exact answer for each generated example. Accuracy means agreement with that answer. The choice of language matters because different descriptions may encode the same scene. We can therefore change the words while keeping the modeled conditions fixed, or keep the vocabulary familiar while holding out combinations. Failures are observable and can often be traced to the representation of one field.

The second task is **motion extrapolation**. A grid contains one occupied cell in each of two frames. Given the pair, can a model determine whether the hypothetical object will enter a central corridor two seconds later? The simulated world supplies an explicit law of motion. A short calculation can solve the clean problem. A learned system offers an opportunity to study which pieces of evidence are accessible to a limited receptive field, whether long-range attention can recover information from outside that field, and what happens when the frames cease to have a reliable relationship. That experiment has its own label, clock and failure modes.

The third task is **destination simulation**. The user supplies a destination. A local geographic index provides a city centre or a coordinate pair. The clock supplies time. We create a distribution over possible approaches and environments, then integrate the outputs of a trained scene model under that distribution. A separate optional mode imports nearby airport weather. The result represents the assumptions of that mixture. Whether it tracks any independently recorded condition is an empirical question. Section 11 specifies an attempt to answer a narrow version of that question with road station data.

Treating the tasks separately avoids a tempting error. One could train a highly accurate conditional classifier, place it after a destination entry box and carry its accuracy figure into the interface. The figure would describe the classifier when given the relevant facts. It would say nothing about the preceding step that supplied those facts. In a multistage system the missing evidence can dominate the error even when every numerical component executes as designed.

### Why three levels

Low, Medium and High are ordered categories. The ordering expresses that a change from Low to High spans two boundaries. It leaves open how much harm attaches to either boundary. A low-visibility observation, a traffic conflict and a damaged surface are different phenomena. A single number cannot preserve all of their distinctions. The scene model therefore produces three distributions, one for overall simulated risk, one for surface and visibility, and one for traffic conflict. The interface exposes the component distributions when it has a complete scene. A destination query integrates the overall question for a compact primary result.

The ordering gives the evaluation several useful measures. Exact agreement counts every wrong band once. Absolute error counts a two-band miss twice. A confusion matrix identifies the direction of each miss. A probability score reveals whether the model assigned weight to alternatives even when its chosen band was wrong. None of these measures specifies a correct policy for operating a vehicle. A real deployment would need a defined action, a cost model, independent safety assurance and a way to defer when relevant evidence is missing. This application has no actuator interface.

A model with three outputs also encourages a clearer conversation about uncertainty. A share of 0.61 for Low may represent the fraction of simulated mass assigned to a particular rule outcome. A person may naturally interpret it as a 61% chance that an actual journey is safe. The denominator and event differ. We retain the expression “scenario share” throughout the destination display. The model has no exposure denominator in vehicle-kilometres, no verified personal route, no arrival-time model and no incident outcome against which such a probability could have been calibrated.

### What counts as information

We distinguish five sources of variation. A user provides a string. A geographic index attaches public facts to one interpretation of that string. A clock locates the query within a daily and annual cycle. A simulator encodes assumptions about the relation between these facts and possible roads. A model maps a candidate road description to a distribution over labels. An optional report from a nearby airport adds a separate observation. Each source has a different relationship to the state that matters to the person asking the question.

For example, knowing the local hour can change a reasonable expectation about traffic at a city scale. Knowing the hour does not say which lane a particular vehicle occupies. Large cities contain both congested and empty roads at the same moment. A report of rain at an airport is relevant to surrounding weather, but drainage, shelter, treatment, elevation and pavement temperature can make a nearby road behave differently. The appropriate question is how much these variables improve predictions for a precisely defined target under an independently checked protocol.

The system also contains randomness. Randomness is useful when representing alternative worlds, fitting ensembles and assessing how sensitive a result is to assumptions. A timing sample from a memory copy may change the initialization of a neural network. It cannot specify which of two otherwise indistinguishable streets has a fallen branch unless some process connects that timing to the branch. A claim that such a relationship exists suggests an experiment with precommitted predictions, hidden outcomes, appropriate controls and enough independent observations to measure the association. The report includes both a deliberately symmetric counterfactual and a real, geographically restricted test.

### Claims and possible refutations

We consider four specific claims. The first is that structured representations can learn interactions in a simulated rule system and remain useful under controlled rewording. A held-out evaluation against simpler experts can weaken that claim or identify a stronger alternative. The second is that access across a spatial field can help when evidence is present outside a local neighborhood. A comparison of local and attention-based readers, with the same frames, tests that proposition. Corrupting the spatial relation gives a stronger diagnostic than a clean score alone.

The third claim concerns training diversity. A learned distribution of traffic states may improve a hand-coded mixture. One can compare both with outcomes from the same family of queues and then change the generating process. A second control separates the learned model from the source of its seeds. The fourth claim concerns the practical one-field experience. If the destination calculation discriminates real pavement states, its decisions or probabilities should compare favorably with simple alternatives on observations hidden at prediction time. The field experiment found strong evidence of failure for its chosen conditions.

These tests have different scopes. Evidence supporting long-range reasoning on observed pixels offers a reason to study attention in other settings. It offers no measurement of distant objects. Evidence against a particular Finnish winter prediction is directly relevant to this frozen version and its defaults. One snapshot cannot characterize every possible deployment. The evidence is sufficient to reject claims of demonstrated general reliability and to identify concrete requirements for a stronger study.

<a id="one-field"></a>

## 2. The one-field interface

### The design inherited from the scanners

The starting point was a request to preserve a familiar interaction. A user opens a scanner, enters where they are going and receives a short answer. The [NAZA source](https://github.com/ornab74/NAZA/blob/65914e1a5f950f8a6b43811bfd54c792ce8c4cd1/main.py) provides an instructive example of the hidden choices behind that simplicity. Its road flow accepts a location and prompts for additional fields. Pressing Enter through those fields can fill them with a highway, clear weather, low traffic and no reported obstacles. A concise interaction can therefore result in a fairly specific internal account of the scene. A caller who entered only a destination may have little reason to notice how much of that account was supplied by defaults.

The source also constructs an entropic score using host-level measurements. It can derive inputs from CPU activity, memory occupancy, load, temperature and process counts. Availability depends on the operating system and installed libraries. The code transforms these measurements, uses them in an optional circuit or a fallback computation and includes a textual summary in the prompt. This is valuable context for understanding the experience that motivated the project. It also presents a design challenge. If a quiet laptop and a busy server produce different answers for an otherwise identical scene, which environmental fact changed? A system that cannot explain the connection risks confusing activity on one machine with conditions in another place.

The Seattle release takes a particular approach to both issues. It integrates over multiple possible values for the missing road observations. It uses host timing variation during a separate ensemble fit and stores the resulting seeds. Ordinary inference uses the fixed weights. A change in CPU load during inference can affect latency without intentionally changing the prediction. The two choices preserve a one-field interaction while making some of the hidden assumptions inspectable. They do not remove the assumptions. A distribution over unobserved roads can be as wrong as a single default.

The [Roadscanner service interface](https://github.com/ornab74/roadscanner/blob/5a56c1748801ff83032a2de86e46fae31469d80d/services/llama_scanner/app.py) motivated a second requirement. A decision may be consumed by software that expects a small, authenticated response and that has its own interpretation of missing input. The inference service supports a narrow scene envelope for this reason. A destination-only mode is opt-in. It is exposed separately from the five-field path so that one accidentally blank input cannot silently change the meaning of a request. Section 14 discusses that boundary in detail.

### How a city is resolved

[The resolver](places.py) works with a local, checksummed extract of [GeoNames](assets/README.md). An entry includes an identifier, name, country, administrative region, coordinates, population and time zone. The index is compressed for delivery and read into an in-memory name lookup the first time a city is needed. Subsequent matches in the same process reuse the lookup. Startup costs and sustained inference costs should therefore be reported separately when profiling the application.

The resolver treats a single input as a possible coordinate pair first. Decimal latitude and longitude must be within the usual geographic bounds. A valid pair bypasses the name lookup and carries no implied city population. This matters for comparisons. A person may type coordinates at a city centre and expect exactly the same answer as the city name. The coordinate path uses a generic density prior and an approximate solar clock. The name path has an associated population and, where available, a civil time zone with daylight-saving rules. The two paths supply different features. They can yield different bands at the same physical point.

For names, the matching code normalizes case and combining marks and treats punctuation as separators. Some familiar aliases such as NYC are expanded. A country or region suffix can narrow the candidate list. The resolver recognizes country names and codes, US state names and codes, selected Canadian and Australian subdivisions and several UK forms. This coverage follows the bundled data and explicit rules. A local spelling absent from the index may fail. An unrecognized town with a familiar country suffix should fail as a whole. A regression test prevents an invalid city from being reassigned to an unrelated city whose name happens to be that country or state.

Where multiple entries remain, the largest population can settle the choice if it dominates the next candidate by at least a factor of five. Otherwise the interface asks for a more specific region. Population dominance is an engineering heuristic. A visitor to a smaller town may still intend the less prominent candidate. The resolved name and resolution appear beside the result, giving the user an opportunity to catch a mismatch. For destinations that share a name and administrative code, a coordinate pair provides a more direct way to specify the location. The city index cannot locate a driveway, lane or entrance.

A recognized street prefix may be removed to recover a city and region. This feature supports an input such as a street followed by Seattle and a state suffix. The retained match remains a city centre. Supplying additional street detail creates no extra road evidence. If the destination is a particular road station in a study, using its published coordinates avoids this ambiguity and gives another researcher a way to reproduce the intended input.

### How the clock enters the simulation

The local clock affects the traffic and environment weights. The time is recorded in UTC and translated to a destination clock before constructing the features. Named places use their civil zone when the zone database is available. Coordinates use a rounded longitude divided by fifteen degrees per hour. This approximation can be useful for a solar phase. It can be a poor representation of a legal time zone, particularly near a political boundary or during a seasonal time change. The receipt identifies the clock mode so the difference can be examined.

Two broad Gaussian peaks around 08:00 and 17:30 represent commuter demand. A weekend multiplier reduces the peak feature. A smooth daily cosine represents night phase. A yearly cosine, latitude and hemisphere provide a coarse cold-season feature. These are compact assumptions chosen for a simulator. A port with overnight freight, a stadium on a match day, a holiday, a school closure or a high mountain pass may violate those assumptions. Even a correct estimate of the hour can feed an inappropriate traffic model.

Time in this release is the time of the query. A destination several hours away may have different conditions at arrival. The model does not infer a starting point or estimate travel duration. An important consequence follows for the interpretation of the experiment. The phrase “where I am going” selects a destination to study. It does not turn the application into a navigation service. No route geometry, personal travel time or sequence of intersections is generated. The nine-by-nine grid describes possible approaches to one centre.

The original Seattle study fixes the UTC clock to 03:57 on 1 January 2027. The local time in the matched zone was 19:57 on 31 December. Both dates appear in the same calculation for a legitimate reason. When the terminal shows a later result, comparing its local hour, date, backend and weather setting is usually more informative than comparing the city string alone. The recorded example includes a full score table to make this distinction testable offline.

### When an observation is allowed in

Weather is disabled by default. Enabling a refresh downloads a bulk aviation weather snapshot over HTTPS. The client reads the entire permitted snapshot and performs spatial matching locally, which avoids sending the destination as a location query to the weather provider. Network metadata such as the requester's IP address can still be visible to that provider. With the option disabled, the standalone destination path has no need to query an online map, a remote model, an airport or a location service.

Station matching uses great-circle distance. The code rejects reports dated after the query and reports older than ninety minutes. It keeps the most recent record per station and at most the four nearest within forty-five kilometres. Missing or out-of-range values, unsupported weather strings and selected maintenance or signal flags can exclude a report. For nearby stations the horizontal displacement is approximated with a wrapped longitude difference and the cosine of mean latitude. A separate test checks that points on opposite sides of the antimeridian can still be close.

A global snapshot offers privacy and reproducibility advantages. It also has operational costs. Importing data from an airport brings the airport's measurement practices, equipment limitations and local geography into the result. Visibility measured along a runway may have little relationship to visibility in a forested valley. Freezing rain is relevant evidence, yet it cannot tell the model how recently a particular lane was treated. A station's report of clear air does not rule out residual ice. The application labels these records as imported airport evidence and keeps observed road risk unknown.

A missing or malformed snapshot leads to a stated fallback to the simulated prior. It never becomes a fabricated clear observation. The distinction affects prospective studies. An evaluator who silently mixes covered and uncovered locations may attribute a change in population to the weather input. Our weather comparison uses the same eligible subset for both branches. An end user should similarly read coverage before comparing runs. A score changing after the weather switch can mean a new station, a new report, an expired report or the absence of any report.

### The visible contract

The first screen asks only for a destination. The scanner selector chooses the request format. A separate switch controls airport evidence. The result shows the selected band, the three shares, the matched city or coordinate resolution, the local time and a stylized lattice. The local-only comparison and the five votes are diagnostics. Even unanimous agreement can occur when the underlying priors are badly wrong. The physical road remains unobserved in this path.

The most important interaction happens when the user edits an input while a calculation is still running. A response for the old query should never appear under the new destination. The desktop associates an incrementing revision with each request. Editing the place, scanner or weather setting clears the old output. When a worker returns, the interface checks the revision before displaying the result. This is a small software detail with a substantive implication. A correct answer attached to the wrong city would be an incorrect user experience even if every matrix multiplication were perfect.

<a id="scenarios"></a>

## 3. Constructing a decision problem with known answers

### A compact grammar of road observations

A useful synthetic training set needs a precise account of what is being simulated. The scene generator in [simulate.py](simulate.py) begins with tables for five factors. There are eleven descriptions of the sky or visibility, eleven surface conditions, nine traffic patterns, twelve obstacle situations and six road types. A state is a tuple of five integer indices. The tuple supplies the meaning. A renderer chooses words for that meaning. Keeping the two operations separate makes it possible to ask whether a model responds to a change in conditions, a change in vocabulary, or a combination of both.

A sky entry can describe a clear horizon, drizzle, limited visibility in a downpour or a whiteout. A ground entry can describe clean pavement, slush, ice or floodwater. The traffic table includes sparse traffic and more serious conflicts. The obstacle table distinguishes an object off the road from a blocked lane or a person in the lane. Road type affects how combinations interact. Entries carry small ordinal severities. Choosing such a table is an act of modeling. It says which distinctions the experiment admits and which remain outside its scope.

For example, the grammar can express an icy road and it can express moderate traffic. It does not express a measured coefficient of friction, a driver's tire compound, a vehicle's load or the distance to a bend. A human looking at the word “ice” may imagine any of several different physical situations. The classifier learns how the table uses the word. Its success on the table should be judged with that narrower semantics in mind.

The full product contains many combinations of conditions that would be unlikely to occur together. It also contains many combinations that yield a high label because several of the rules take maxima. Drawing uniformly over the product would give a particular class mix with little connection to the prevalence of actual road hazards. Instead, the generator shuffles groups defined by the first four factors, buckets those groups by the reference risk on the first road type, and applies caps of 625, 1,100 and 1,350 groups. A cap is an upper bound. The number of distinct available groups in a bucket can be smaller. Road variants are then generated within the selected groups.

This sampling scheme lets one examine interactions without making a claim about how often those combinations arise on a public road. The final counts are affected by consistency checks and by the number of renderings assigned to each partition. The training distribution is a deliberately constructed teaching distribution. The prevalence of a class in that file is a poor substitute for a prior over the roads around a real destination.

### Three labels from five factors

Write the severities for visibility, grip, flow and obstacle as `v`, `g`, `f` and `o`. Each is in the set {0, 1, 2}. The starting conditions label is the larger of `v` and `g`. The starting conflict label is the larger of `f` and `o`. The rule system then considers combinations. A road classified as a highway or tight mountain pass can elevate simultaneous visibility and grip problems. Heavy rain paired with particular surface conditions also elevates the conditions question. Parallel rules address the combination of moving traffic and obstacles, including a school crossing situation.

The overall question starts at the larger of the two component labels. When both components are nonzero, the road category and the sum of the original severities can elevate the result to High. In the resulting examples the overall band cannot fall below either component. The runtime checks this property explicitly. A neural network that fits each output separately can otherwise produce an internally inconsistent triple even if its average per-question accuracy looks attractive.

Consider three stylized cases. On a clear urban street with dry pavement, moderate traffic and no obstacle, the rules give little reason for an elevated label. Replace dry pavement with a wet surface and add light rain. The conditions component rises, and the overall result can become Medium. Now introduce a lane blockage. The conflict component can elevate the overall band to High. This sequence illustrates the intended ordering and interactions. It does not imply a calibrated relationship between the word “moderate” and a collision rate.

The ability to recover an exact rule from features raises an obvious question. If the rules are known, why use a network? For a deployment confined to the original tuples, direct rule evaluation is simpler and offers an exact reference. The learned task has a different purpose. It measures the preservation of structure across representations, the cost of wording changes, the usefulness of expert specialization and the burden of maintaining a separate input policy. The rules remain a benchmark against which the learned machinery can be challenged. The report makes no claim that a large language model is needed to compute a maximum.

### Rendering and grouping

The generator has several ways to express a factor. Canonical wording and short alternatives make up the familiar vocabulary. A deterministic mask from the state tuple chooses some of those alternatives to create variation within the main distribution. The [variant tables](variants.py) supply additional phrasing for fitting the router and examining transfer. The stress partition also uses held-out descriptions. A new phrase can change the length, subword decomposition and surface resemblance of the input without changing the hidden tuple that supplied the label.

The grouping rule is important. A developer might be tempted to place examples into partitions one row at a time, especially after rendering. That procedure could give the training set an almost identical condition under a different road type or wording. In this project, the four-factor group is assigned to a partition before iterating through road types. All road variants of that group remain on the same side of the fit and evaluation boundary. Some partitions deliberately include a second rendering. The paired challenge set shares held-out physical combinations with the familiar test set. This supports paired reasoning and precludes treating those rows as an independent second population.

The group order is seeded by samples from a four-qubit circuit simulated in NumPy. A conventional pseudorandom generator drives the simulation and the circuit defines a nonuniform categorical distribution over sixteen basis states. The sampled bytes initialize the scene shuffle. An independent process can repeat the construction with the same seed and software. The recorded circuit Shannon entropy is about 3.307 bits. That number describes a distribution over the sixteen possible outputs. It does not measure a hardware random source or a road.

### What YES and NO establish

Each candidate is screened before it becomes a training record. The generator checks the shape and range of the state, consistency of the rendered fields, the target rule, the admissibility of the combination and the uniqueness of the normalized text. Some combinations are excluded by explicit assumptions. A downpour paired with a nominally dry surface is an example. A traffic state describing no other traffic is inconsistent with a particular lane conflict. The exact list is short enough to inspect in the `feasible` function.

The decision is recorded as a single YES or NO for each candidate. Of 22,878 candidates, 18,933 passed and 3,945 failed the consistency screen. The [vote file](results/votes.md) preserves the requested one-line decisions. The [manifest](results/manifest.json) records the counts and the digest over the serialized candidate sequence. The [approved archive](results/approved.zip) makes the accepted data available without requiring another data-generation run.

A YES establishes compliance with these rules. It cannot guarantee that a label is scientifically valid, that a rare combination is physically impossible, or that the code used to make the decision is free of defects. A highway can have dry patches during rain. A storm can produce conditions that a simplified categorical grammar excludes. The screening policy trades realism at the boundary for a clearer internal experiment. That trade is reasonable for checking a software pipeline when it is explicitly stated. It would be risky to present the same decision as a certificate of clean real-world data.

There is also a separate [screening module](screen.py) with text normalization and control-pattern checks. The presence of these checks is useful for rejecting malformed strings and some instructions disguised as observations. The specific generated corpus has a stronger property. Its candidate text comes from finite tables and the generator checks it against the corresponding tuple. A free-form input from a future application cannot automatically inherit the guarantees of that construction.

### Partition ledger

| Partition | Accepted rows | Main use |
|---|---:|---|
| Training | 9,505 | Learn the four expert heads and the dense projection |
| Development | 1,225 | Choose the epoch by a held-out objective |
| Routing | 2,492 | Fit the mixture on frozen expert scores |
| Calibration | 2,488 | Choose temperature parameters by question and novelty |
| Test | 1,164 | Examine held-out combinations with approved wording |
| Stress | 895 | Diagnose transfer to new phrasing |
| Paired challenge | 1,164 | Change wording for the same held-out combinations |

The distinction between development and routing is deliberate. An expert that is extremely certain on its own training cases may produce a different pattern of disagreement on an unseen group. A router that learned only from the first pattern might learn to trust whichever expert overfits hardest. Fitting it to a separate partition reduces this particular incentive. The calibration partition then corrects the temperature of the combined distribution after the mixture has been fixed.

The stress data informed development of the later implementation. Its score is diagnostic. Repeatedly consulting a split can transfer information through human choices even when no gradient is evaluated on that split. The paired challenge is a useful additional check, with the explicit qualification that its labels and underlying state groups are shared with the familiar test. This is why the tables present separate columns and the paper avoids an aggregate accuracy over all evaluation renderings.

### Integrity through reconstruction

The training command reconstructs the generator output in memory and checks its digest against a pinned value. Editing a downloaded JSON Lines file alone cannot change which examples are passed to this training path. The check makes silent changes in ordering, serialization and candidate content detectable. The digest covers the full sequence of candidate descriptions and their screening outcomes. It is distinct from the digest of the compressed archive. Verifying one answers a different question from verifying the other.

For a maintainable experiment, both checks are useful. The distribution archive tells a reader exactly which portable bytes were released. The construction digest tells a developer whether a rerun has produced the same stream of candidate decisions. Neither proves that the original designer chose sensible conditions. That question belongs to an analysis of the label rule and to comparisons with independent outcomes. A correct checksum is the start of that investigation.

<a id="architecture"></a>

## 4. A dense Llama readout and four ways to read a scene

### Why this exact base matters

The full model starts with TheBloke's distribution of Llama 2 7B Chat in the legacy GGML family of formats. The specific binary has a GGJT version 3 header and Q8_0 tensor blocks. Its length is 7,160,799,872 bytes. Its expected SHA-256 is `3bfdde943555c78294626a6ccd40184162d066d39774bd2c98dae24943d32cc3`. The release binds the trained checkpoint to that input. A file with a similar name, another quantization or a newer container can carry different tensor values and tokenization details. The loader checks the entire digest before interpreting the file.

[The base reader](llama.py) is written for this specific object. It verifies the header, reads the vocabulary and its token scores, indexes tensors at their aligned offsets and checks that the indexing process ends at the file boundary. The expected geometry includes a 32,000-entry vocabulary, width 4,096, 32 attention heads and 32 transformer blocks. These checks establish a limited contract for a known file. They should not be generalized into a claim that arbitrary files in a much larger family of binary formats are safe or compatible.

A Q8_0 block stores thirty-two signed quantized values with a floating scale. Reconstructing a tensor requires interpreting those bytes in the correct order, applying the scale and placing the values in the numerical type expected by the model. The implementation also handles the floating tensors used by this base. Most of the backbone runs with BF16 weights on a compatible CUDA device. The final block is converted to single precision for the dense readout experiment. The disk size of the quantized object therefore understates the memory required for the full inference process.

The model computes hidden states directly. It uses a small tokenizer for the relevant vocabulary, token embeddings, root-mean-square normalization, rotary position information, causal attention and the original feed-forward transformations. The road task has a fixed output vocabulary and benefits from reading hidden states without generating an answer token by token. There is no need to sample an English explanation, locate a label in that explanation and repair it when the generated text contains multiple choices. Each decision question is read from a fixed tensor position in the output schema.

### What was trained

The most consequential choice was to update the complete final attention output matrix. For model width 4,096 this is a matrix with 16,777,216 scalar entries. The update participates in the original residual and feed-forward path of the final block. The earlier transformer blocks and the other parameters of that final block stay fixed. Four expert heads and the selector account for the remaining 2,059,856 trained values. The total saved trainable state contains 18,837,072 parameters. The [H200 checkpoint](h200/model.pt) is 75,367,623 bytes including serialization overhead.

A low-rank adapter commonly represents a change in a matrix through a product of two thinner matrices. This experiment optimizes the full output matrix directly. It imposes no chosen low-rank factorization on that update. The distinction is architectural. A dense update has greater freedom along some directions and consumes more trainable storage. Greater freedom can help express a change or make overfitting easier. It does not imply a higher score than a carefully tuned adapter. There is no matched LoRA experiment in this release, so the evidence cannot establish superiority over LoRA.

There is an important limitation to the apparently large number of trainable parameters. The trainable projection affects the final semantic readout. It cannot change how the earlier frozen layers encoded an ambiguous observation. It cannot repair every deficiency in a fixed field representation. It cannot supply an unobserved fact. A smaller head that isolates the fields can be more effective on a particular evaluation, as the comparison below illustrates. Counting parameters and describing where they act are complementary parts of the model specification.

The historical standalone CPU checkpoint has 412,675 trained parameters and was fitted independently. Version 1 used it for individual scenes and integrated stored conditional outputs for destinations. Version 2 uses the full Llama model and trained decision parameters for both tasks on either device. The CPU choice now specifies a processor.

### Caching at an exact dependency boundary

The training implementation exploits the position of the trainable matrix. Let `r` denote the residual at the last relevant token entering the final transformer block. Let `a` denote the concatenated attention output for that token before the block's output projection. Both quantities depend on the frozen model and the input. The update under study acts after both have been computed. Consequently, the system can cache `r` and `a` and apply the current output matrix to them repeatedly during optimization.

In simplified notation, the next residual is `u = r + W a`. The original normalized feed-forward transformation then produces another residual, and final normalization yields the semantic representation. Gradients pass through those downstream operations to `W` even though the downstream weights remain fixed. Reusing the earlier values saves repeated passes through the backbone for identical training prompts. This arrangement would cease to be valid if an earlier attention query, key or value matrix were trainable, because the cached values would then change with each optimizer step.

The implementation batches texts of similar token length to limit padding. It records the index of the last true token for each row. Pooling at intermediate depths masks the padded region, and causal attention prevents future padding positions from altering an earlier real token. These are mechanical details worth checking in any reproduction. A single indexing error can make a feature depend more strongly on batch composition than on the intended scene. Since the final attention projection is trained after the cache is collected, a systematic cache error would survive every subsequent epoch.

The same feature extraction phase computes several additional representations. A lexical indicator matrix is built from the normalized text. A set of intermediate transformer tiles captures variation over depth and token position. A field-specific cache stores the difference between an individual observation and an unknown reference. This gives the experts different views of a shared example without paying the cost of a separate 7B training process for each view.

### Expert one, lexical structure

The first expert converts text into a sparse set of indicators across 2,048 positions. Tokens include individual normalized words and adjacent word pairs. A deterministic CRC32 mapping selects positions. A repeated token activates the same indicator. This representation preserves some local phrase information while discarding counts and most long-range order. The small dimension is convenient for local execution, but distinct tokens can collide. The CRC here is a feature mapping. It has no security role.

A dense embedding maps the indicators into 192 coordinates and applies a Gaussian error linear unit. The result is reshaped into three 64-dimensional states, one per question, and receives learned question offsets. A normalization and four-head attention operation let the three states exchange information. A residual connection adds that exchange to the earlier states. The last stage applies a second normalization, a 32-dimensional transformation and a three-class projection.

This architecture encourages the overall question to use evidence that is also useful to the component questions. It does not impose the exact ordering rule on the output. The uncertainty and consistency checks remain necessary. The CPU version of this expert is particularly useful as a control. If a very small model almost saturates the familiar test, then a larger model's success on that test carries little information about its broader language understanding.

### Expert two, a surface of intermediate features

The second expert reads hidden states after blocks with zero-based indices 7, 15 and 23. At each depth the token sequence is divided into eight relative-position bins. Each bin receives a masked average of hidden vectors. Together these features form a three-by-eight array of 4,096-dimensional vectors. The positions refer to language and network depth. No cell refers to a physical location on the road.

A learned transformation reduces each tile to 96 coordinates and adds a position embedding. A depthwise three-by-three convolution mixes adjacent tiles within each channel. A normalization stabilizes the residual update. A four-head attention operation can then exchange information across the entire set of twenty-four tiles. Three learned question vectors attend to the resulting representations, and a classifier turns each question state into three logits.

The local operation can favor interactions between neighboring bins or adjacent sampled depths. Attention can connect a late observation to an early one or combine representations from distant depths. This is one precise meaning of nonlocality in the code. The computational graph permits a direct interaction between nonadjacent elements of the representation. The graph has access to those elements because they were computed from the supplied prompt. It has no additional sensory input.

Relative-position binning offers a convenient way to compare prompts of different lengths. It also creates a weakness. Adding a phrase near the beginning of a prompt can move later evidence between bins. A new wording may change the spatial pattern in this learned surface even when the meaning of the observation remains constant. The field expert addresses a related problem by keeping each observation in a separately identified location before combining them.

### Expert three, the dense semantic readout

The third expert uses the final residual described earlier. Its input contains the effects of the entire prompt through the frozen transformer and the updated output projection. A layer normalization and a joint question head map the final 4,096-dimensional representation to the ordered questions. This is the branch in which the large dense update acts directly. It can adapt the way attention information is injected into the residual while relying on the original feed-forward path.

The full prompt asks the model to consider overall road risk, surface and visibility, and traffic conflict. The normalized observations are serialized as a quoted scene. A fixed `[action]road_review[/action]` marker signals the task. The model does not interpret arbitrary text between action tags as a command. The application constructs prompts and restricts outgoing actions to named choices. For the complete mixture a successful scene response generally uses `[action]blend[/action]`. An abstention returns the review action.

The semantic branch provides a useful comparison with the intermediate surface. Its final token has access to the entire preceding prompt through causal attention, but the information must survive the compression into one vector. Some fine-grained field distinctions can become less accessible. The data show that a dense update at this location does not automatically solve the problem of transferring to a new description of a familiar condition.

### Expert four, separate field representations

The fourth expert encodes each observation under a field-specific question. It also encodes an unknown reference for each field. Identical field values can reuse the same features across many scenes. For a particular input, the extractor pools selected tiles from the middle and deeper sampled layers and combines their normalized representations with the normalized residual. Subtracting the field's unknown reference provides a representation of the contribution associated with that observation in its own context.

A shared transformation normalizes the 4,096-dimensional difference, applies dropout during fitting, reduces the vector to 64 coordinates, applies a nonlinear transformation and normalizes again. The five resulting vectors are concatenated in a fixed order. A joint head reads the 320-dimensional result. The head can learn interactions such as a wet surface being more consequential under certain visibility conditions. The field positions stay identifiable even if one particular phrase becomes much longer.

The benefit has a practical boundary. This model depends on a trustworthy separation of fields. If a user puts a traffic conflict into the pavement field, the structure becomes misleading. A free-form account that mixes three situations in a single sentence may require a separate extraction and verification process. The application therefore gives the fields explicit names and rejects several ambiguous forms. A structured interface is part of the model's operating conditions.

In the experiments, the field representation was the strongest individual expert across the principal evaluation columns. This finding supports the decision to preserve structured observations in the pipeline. It also limits claims for the more elaborate selector. A design can contain an interesting combination of mechanisms while a simpler component remains the stronger predictor on the available tests. Reporting both results is essential to understanding where the improvement actually arose.

<a id="training"></a>

## 5. Training, routing and the decision to withhold a label

### Two different kinds of objectives

A three-level label can be learned with ordinary categorical cross-entropy. For the same assigned probability of the correct class, this loss treats the remaining probability mass alike regardless of where it falls. Suppose the observed answer is High. One model puts 0.6 on High and 0.4 on Medium. Another places 0.6 on High and 0.4 on Low. Their negative log likelihoods for the correct answer agree, yet the second model assigns more weight to a distant outcome. The experiment adds a cumulative term to distinguish such distributions.

For a predicted vector `p` and a one-hot target `y`, let `F_p(k)` denote the cumulative share through class `k` in Low, Medium, High order. The implemented objective sums the negative logarithm of the assigned target probability and half the mean squared difference between the two cumulative vectors. The implementation clamps the input to the logarithm at a small positive value. The cumulative average is taken over three positions, including the final position where both normalized distributions reach one.

In the example above, both models assign a cumulative mass of 0.4 through Medium. Only the second assigns 0.4 through Low. It therefore incurs an additional squared deviation of 0.16 at that boundary. Averaged over the three positions and multiplied by 0.5, this adds about 0.0267 to the second loss relative to the first. The example gives the ordinal term a concrete interpretation without treating a difference of one band as a measured quantity of physical harm.

The model applies this objective to all three questions. In the expert-fitting phase it also averages across experts. The same form guides the selector and temperature search later. This design gives the stages a consistent notion of a good probability distribution. The eventual decision rule still depends on the task. An individual scene uses the largest calibrated probability, subject to review checks. The destination aggregation uses an ordinal median. Those choices correspond to different loss functions for the final point decision. We report absolute error along with exact matches for the destination task.

### Optimization on the H200

The recorded run used one NVIDIA H200, PyTorch 2.7.1 with CUDA 12.6 and a seed of 74 for the main scene fit. The feature extraction batch size was 128. Each expert update used a shuffled batch of up to 128 training rows. The AdamW optimizer assigned a learning rate of 0.002 to the task heads and 0.00002 to the final attention output matrix. The latter started from pretrained values. The difference in learning rates was intended to permit larger changes in newly initialized weights while keeping the existing projection relatively stable.

The optimizer used weight decay of 0.01 and a cosine learning-rate schedule over the selected epoch count. Gradient norm clipping at one limited large updates, and a nonfinite gradient triggered a failure. After each epoch the system entered evaluation mode and computed the held-out development objective. The lowest recorded development loss selected epoch 15 of 16. The archived state contains the selected parameters. Anyone inspecting the run log should distinguish the final epoch that executed from the epoch represented by the saved weights.

The reported 65.6 seconds describe the timed scene training procedure, including the feature computation and evaluation within that procedure. The number excludes creating a machine, installing libraries, obtaining the base, running the separate vision experiment, transferring checkpoints and building the desktop. It is also specific to the small generated dataset and the cache boundary in Section 4. It would be misleading to present it as the time required to train a seven-billion-parameter language model from scratch.

The CPU model follows the same broad classification task with the lexical branch alone. It uses a different parameter budget and sees no Llama features. This provides an accessible reproduction path and a useful check on the degree to which familiar tokens solve the task. The exported desktop representation contains the original CPU tensors in an array container. Export does not invoke the optimizer. The frozen Seattle release can therefore be packaged multiple times without creating a family of different trained models.

### Learning how to combine classifiers

For each question the selector receives four distributions over three classes. It builds a 31-dimensional feature vector. Twelve coordinates contain the expert probabilities. Four contain the entropy of each expert. Four measure the difference between the largest and second-largest class probabilities. Another four measure each expert's absolute deviation from the mean distribution, summed over classes. Three coordinates contain the mean distribution itself. A three-dimensional indicator specifies which question is being answered. The remaining scalar is five times the fraction of words absent from the training vocabulary.

Those inputs allow the mixture to respond differently when an expert is confident but isolated, when all experts agree, and when the wording looks unfamiliar. The selector contains a linear map to forty units, a SiLU nonlinearity and another linear map to four logits. A softmax gives nonnegative weights summing to one. The output distribution is the corresponding weighted sum of the four expert distributions. There is one mixture per question. A classifier can have more influence on the conditions answer than on the conflict answer for the same scene.

The router is fitted after the best expert state has been restored. The expert logits for the routing partition are computed in evaluation mode. The routing optimizer then updates the small network for 160 iterations with a learning rate of 0.012 and weight decay of 0.04. A regularization term adds 0.012 times the average relative entropy of the weights with respect to a uniform four-way mixture. Concentrating all mass on one expert is possible, yet doing so carries a small cost. Whether this cost is useful depends on the diversity and quality of the experts.

This model is sometimes described as a classifier-selection agent. Its actual authority is narrow. It allocates weight to a fixed collection of predictions. It has no tools, no ability to invent new classes and no capacity to request information from a remote sensor. Describing the inputs, outputs and optimization objective is more informative than assigning broad autonomy to a small routing function. It is entirely possible for the correct empirical recommendation to be a single expert on some tasks.

### Novel vocabulary and calibration

The lexical stage calculates an unfamiliar-word fraction using a vocabulary built from the training partition. Words are normalized before matching. A threshold of 0.15 separates the two calibration groups. This is a deliberately simple way to distinguish familiar wording from more novel descriptions. It can miss an important semantic change made entirely with familiar words. It can also mark a harmless synonym as unfamiliar. The richer input policy checks complete field values in addition to this scalar.

Calibration uses the reserved partition after routing. For each question and novelty group, the code evaluates 141 temperature candidates ranging from 0.5 to 4. The transformation takes logarithms of the mixture probabilities, divides by the candidate temperature and applies another softmax. A temperature above one softens a distribution. A temperature below one increases the gap between larger and smaller entries. The chosen temperature minimizes the same categorical and ordinal objective on its calibration subset.

The H200 run selected 0.5 for the three familiar questions. For the novel group the values were approximately 0.975, 1.075 and 0.975 in overall, conditions and conflict order. A value at the lower edge of the search range is informative. The chosen grid favored sharper distributions for this particular simulated calibration set. One cannot conclude that a much sharper distribution is justified on roads in general. Calibration is always relative to a population and target. A temperature fitted to descriptions with exact simulator labels has no automatic validity when those descriptions are themselves uncertain.

The report also provides a ten-bin expected calibration error for overall scene risk and a multiclass Brier score. The first summarizes how closely average maximum probabilities align with empirical correctness in bins of reported confidence. The second considers all three predicted probabilities for each example. A small calibration error can coexist with failure under a change of distribution. A small value in a high-confidence bin can also hide a shortage of examples elsewhere. Confusion counts and the evaluation design are necessary context for either number.

### When a scene is withheld

The scene checker requires a supported input schema. It limits text lengths and rejects unexpected control patterns, missing required fields and malformed values. A second layer checks the field vocabulary and whether the combination is supported by the simulation. Novel vocabulary, an uncertain question, an inconsistent ordering of the three answers or substantial disagreement among influential experts can trigger review.

The calibrated top share for each question must reach at least 0.70. The weighted mass of experts that disagree with the selected overall class must be no greater than 0.20. Overall risk cannot be below a component. These thresholds are choices in a research policy. They were not derived from an empirical loss analysis of real accidents. They should be read as transparent operating rules for a controlled demonstration.

Where the service returns a null label, the downstream consumer should retain the absence. An unavailable model, a rejected request and an accepted High prediction describe different states. Converting a missing answer to Low would introduce an optimistic default. Converting it to High would introduce a different unmeasured policy. The application uses a distinct review state and asks a human to look at the input. It keeps human review enabled for accepted results as well.

The destination computation applies a stricter completeness requirement to the component table. Each of the 28 conditional scenes must yield a valid result on the same verified instance. If one is withheld, the software declines to issue a destination band from the remaining rows. Renormalizing the remaining mass could remove precisely the scenario that was most difficult to classify. Even a complete table leaves the uncertainty about the actual road intact.

<a id="scene-results"></a>

## 6. Scene results and the cost of selective prediction

### What held up under new wording?

The first outcome is the fraction of descriptions assigned the simulator's overall class. Each entry in the following table uses the model's raw choice before any review policy. All entries except the last belong to branches of the H200 experiment or combinations of those branches. The final row comes from a smaller, independently fitted network. Keeping the comparison in one table makes it possible to see both the advantages of sharing features and the cost of a compact runtime.

| Classifier | Held-out combinations, 1,164 | New phrases, 895 | Paired rewordings, 1,164 |
|---|---:|---:|---:|
| Lexical | 99.48% | 54.75% | 49.91% |
| Context lattice | 99.66% | 71.06% | 75.86% |
| Dense Llama projection | 98.80% | 70.17% | 79.98% |
| Separate fields | 100.00% | 97.99% | 99.91% |
| Uniform mixture | 99.91% | 75.98% | 87.54% |
| Learned selector | 100.00% | 95.53% | 99.14% |
| Independent CPU model | 99.66% | 55.64% | 50.17% |

With familiar language, almost any of these models can recover the rule. A network that recognizes a small number of salient phrases can achieve a high score. Performance changes sharply when the same conditions are described in different terms. On paired rewordings, the lexical expert drops by nearly fifty percentage points. Its behavior is consistent with reliance on the exact words or adjacent word pairs. The dense projection and context lattice retain more accuracy. The separate-fields model gains the most from the structure of the input.

There is a practical lesson for someone building the next version. Preserve the distinction between weather and pavement when the data supplier already knows it. A short text such as “wet” has a different role in an observation of lane markings, a forecast of future precipitation and a report of the current surface. Keeping the field boundary lets a model exploit that distinction directly. Asking the model to rediscover all boundaries from an undifferentiated string adds work and may discard useful information. The present dataset makes the boundaries especially clean. A different data source might deliver overlapping or unreliable fields.

### What did the selector learn?

For the overall question on familiar held-out combinations, the average weights were 26.70% lexical, 31.21% context, 11.31% dense projection and 30.77% separate fields. In the new-phrase set they moved to 2.83%, 25.01%, 13.94% and 58.23%. In the paired set they were 2.33%, 22.97%, 16.64% and 58.06%. The shift away from lexical evidence is large and directionally consistent with the decline in that branch's accuracy. Averages conceal scene-specific behavior. A high average weight also does not measure the loss incurred by removing an expert and refitting the selector.

The learned mixture improves on a uniform mixture in each column. Its advantage over the uniform choice on new phrases is 19.55 percentage points. The separate-fields branch alone is still 2.46 percentage points ahead of the selector there. The paired set has a similar ordering with a smaller gap. These observations place a limit on claims about the value of routing. Routing can protect a naive average from an expert that has become unreliable. This experiment does not show that a router consistently beats a carefully chosen individual classifier.

An earlier three-expert configuration reached 62.35% on the new phrases. The later experiment changed the expert set, fitting schedule, calibration and routing together. The increase is an engineering result for the package of changes. Attributing it to a particular change would require a controlled comparison. By then the new-phrase set had also informed development. The final paired rewording evaluation gives an additional check, subject to its dependence on the original combinations and the same text generator.

### Counting the errors

A confusion matrix reveals which errors contribute to a percentage. Rows in the following table are the simulator's overall band. The three count columns give the final selector's raw prediction. Splitting by true class is especially important for a system that assigns different importance to opposite ends of the scale.

| Set | Truth | Called Low | Called Medium | Called High |
|---|---|---:|---:|---:|
| Held-out | Low | 288 | 0 | 0 |
| Held-out | Medium | 0 | 319 | 0 |
| Held-out | High | 0 | 0 | 557 |
| New phrases | Low | 207 | 15 | 0 |
| New phrases | Medium | 2 | 214 | 21 |
| New phrases | High | 0 | 2 | 434 |
| Paired | Low | 282 | 6 | 0 |
| Paired | Medium | 0 | 316 | 3 |
| Paired | High | 0 | 1 | 556 |

The 40 errors on new phrases all move by one band. Thirty-six move upward and four downward. Only two of the 436 High examples move downward. This asymmetry explains how an overall accuracy of 95.53% can coexist with High recall of 99.54%. The ten paired errors also move by one band, with nine moving upward. A system that issues more warnings might achieve a desirable recall in a simulated task while imposing an unacceptable review burden elsewhere. No cost for issuing a warning was measured here.

For the three splits in order, overall macro F1 was 1.0000, 0.9498 and 0.9901. Macro averaging gives equal weight to the three class-specific F1 scores. For surface and visibility, raw accuracy reached 100%, 98.66% and 98.97%. For traffic conflict it reached 100%, 95.98% and 99.48%. Comparing the questions suggests that recognition of conflict phrases remains an especially useful diagnostic on the new-phrase split. Each question still derives from a shared set of factors, so treating three correct answers as three independent successes would exaggerate the evidence.

### What can a consumer actually receive?

The review policy accepts all 1,164 familiar held-out scenes. It accepts zero of 895 new phrases and zero of 1,164 paired rewordings. This is an extreme demonstration of the difference between performance on an internal benchmark and service coverage. A consumer following the supported interface will receive a review state for every one of those rewordings. The policy deliberately restricts generalization to the vocabulary that can be checked. A report of perfect accepted accuracy on a set with zero acceptances would be undefined.

The ten-bin calibration errors were 0.000004, 0.016793 and 0.011495 in probability units. The corresponding Brier scores were 0.000000 at the recorded precision, 0.067300 and 0.015952. A score near zero on the familiar set is plausible because the labels are effectively deterministic once the simulated fields are supplied. The model has no mechanism here for estimating whether a person, sensor or scenario generator supplied the correct field values. The distinction becomes consequential when those same conditional probabilities are used as ingredients in a forecast.

For future audits, report coverage alongside accepted accuracy, retain the rejection reasons and count who supplied each field. If the object of interest changes from matching a vocabulary to recognizing road conditions, include missing, incorrect and delayed observations in the evaluation. Give a simple rule using the supplied fields the same opportunity as a neural system. A large model can solve an easy part of a pipeline while a hard problem remains in the collection of the inputs.

<a id="spatial"></a>

## 7. Spatial dynamics on a finite surface

### Geometry, units and the meaning of a link

Start with a square of 81 cells centered on the destination. Its east and north coordinates run from minus four to plus four in one-kilometre increments. The first row is north. Distance between cell centers is Euclidean in this small local plane. An adjacent link joins cells a kilometre apart horizontally or vertically. Corner cells have two such neighbors and interior cells have four. There are no links that wrap around the boundary. A scalar radius runs from zero at the center to one at the most distant corners, obtained by dividing distance from the origin by the square root of 32.

An important implementation choice is the absence of a real road map. A cell could fall on a bay, an industrial building or open land. A line between two cells does not imply that anyone can drive between them. In particular, the Seattle square can span water. This abstraction is useful for studying how a distribution changes under a specified graph operator. It makes any visual interpretation of the surface as a route inappropriate. The separate motion demonstration uses metres and seconds with a different grid and a different objective.

Let `L` be the binary matrix of adjacent links. A second symmetric matrix `F` connects cells at least three kilometres apart. Before rescaling, its value for a qualifying pair is `exp(−distance / 2.5)`. Distances below three, including the diagonal, have zero weight in this matrix. All entries receive the same rescaling factor, chosen so that the largest row sum of `F` is four. This bounds the magnitude of the additional linkage relative to the adjacent graph and preserves symmetry. Dividing each row by its own sum would generally break that symmetry at the edge.

The combined adjacency matrix is `A = L + γF`. The released value of γ is 0.85. The function accepts finite values from zero to two. Setting it to zero removes every long link and leaves the same adjacent graph. This gives an explicit control for the effect of including long links while retaining the other inputs. There are many plausible alternatives, including a graph based on travel time over a documented network. No fit to actual trajectories selected the present kernel, radius or coupling.

### From four bounded inputs to sixteen starting modes

Four scalars enter the initial condition. They summarize city size, commute peaks, the daily night cycle and average weight outside the dry scenario. The city term scales log population between a lower anchor of one thousand and an upper anchor of about 3.16 million. It clips at the endpoints and uses one half when population is missing. The commute term takes the larger of two Gaussian curves centered at 08:00 and 17:30 local time. Each has a width parameter of 1.7 hours. Weekend values receive a factor of 0.52. The night term is a cosine shifted and scaled to run between zero at noon and one at midnight.

The last input depends on the environmental mixture described in Section 9. Calling the quantity damp in code is convenient, though the set of alternatives includes reduced visibility as well as surface moisture. Its numerical meaning is precisely one minus dry weight averaged over cells. These features are bounded design variables. The clock does not ask whether a particular driver works nights. The population estimate carries no observation of the number of vehicles present.

To encode each input `x`, choose an angle `π / 2 + 0.86(x − 0.5)`. Apply a real Y rotation to the zero state, producing the pair `[cos(angle / 2), sin(angle / 2)]`. The Kronecker product of the four pairs is a vector of length sixteen with squared norm one. Three controlled bit flips permute its entries in succession. Control bit zero flips bit one, control bit one flips bit two and control bit two flips bit three. This is a conventional four-qubit state-vector simulation computed with NumPy.

Assign the sixteen amplitudes to a ring. Angles advance in steps of π divided by eight, and a nominal radius of four puts the ring near the edge of the square. Rounding the Cartesian coordinates gives sixteen distinct starting cells for this geometry. Every other cell starts at zero. The ordering of the bit patterns around the ring affects the evolution. The project has no observation of a driver's true direction of approach. Changing this orientation or averaging over different orientations would be a reasonable sensitivity experiment.

### Evolution and conservation

For each cell calculate a potential from three terms. The radius contributes 1.5 times its normalized value, an approximate congestion share from the simple traffic heuristic contributes 0.8 times that share and the complement of dry exposure contributes 0.75 times its value. The heuristic is used at this stage to avoid solving an implicit equation in which a learned queue depends on the very occupancy it helps create. Learned queue probabilities enter after evolution.

Define the real symmetric matrix `H = diag(A1 + potential) − A`, where `1` is the all-ones vector. This is a weighted graph Laplacian plus the diagonal potential. With an orthonormal eigendecomposition `H = U diag(λ) Uᵀ`, the initial amplitude vector `a` evolves to `U diag(exp(−i λ t)) Uᵀ a`. Squared magnitudes give a nonnegative distribution over cells at each time. This formulation implements a finite continuous-time quantum walk on an ordinary computer. The phases arise from the chosen matrix and numerical time.

The implementation samples nine evenly spaced values from 0.6 to 5.4 inclusive. The parameter is in simulation units. It has no conversion to journey duration. At every sample the sum of squared magnitudes must differ from one by at most ten to the minus ten, with zero relative tolerance. A failed check stops the computation. The final cell weights are the mean of the nine distributions, normalized again to remove floating point drift. Averaging the squared magnitudes is important. Averaging the complex amplitudes first would allow additional interference across the sampling times and would define a different calculation.

Conservation is a useful software invariant. The graph is symmetric, the initial state has unit norm and each spectral phase has absolute value one, so a substantial loss of mass would indicate an implementation problem. Passing this check establishes internal consistency for this operator. It says nothing about the accuracy of the kernel, the environmental prior or the relationship between the resulting mass and travel.

### What a change to long links can affect

The comparison uses the same initial amplitudes, potential, environmental weights and component scores twice. In one run the walk uses adjacency alone. In the other it also uses the long links. The resulting weights affect the mixture in two places. They determine how much each cell contributes and change the pressure input to the learned traffic model. Recomputing the queue for both graphs captures both effects. Holding the queue fixed would measure only the direct reweighting.

The occupancy display reports half the sum of the absolute differences between the two mass vectors. This quantity is total variation distance. A value of zero means the two distributions are equal. A value of one requires disjoint support. It measures a change in the assignment of probability across cells, with no claim that the change is beneficial. Two cells can have very different weights yet supply nearly identical conditional distributions. Moving mass between such cells can change the image without materially changing a class probability.

That distinction is central to a fair test of nonlocal interactions. A dramatic change in a map is easy to produce by changing the kernel or sampling times. A useful predictive change requires a prespecified outcome, an appropriate control and lower error on the same observations. Sections 11 and 12 examine that stronger requirement. The laboratory terminology describes links within the calculation. No remote object sends information through one of these links, and the computer has no physical connection to an unobserved hazard through the simulated state.

<a id="traffic"></a>

## 8. Simulated traffic, ensemble fitting and the entropy experiment

### A second learning problem

The scene classifier can answer a question about a specified traffic state. A destination usually leaves that state unspecified. One way to bridge the gap is to write a heuristic that assigns probabilities to traffic categories. A second way is to specify a process for how traffic might arise, generate possible outcomes and learn a compact approximation to the resulting distribution. We retained the heuristic as a baseline and used the second approach in the Seattle release. This moves some assumptions into an inspectable process. Its accuracy depends on the realism of that process.

The queue experiment uses six inputs between zero and one. Three come from the city and clock features in Section 7. The fourth is normalized distance from the center. The fifth assigns stress to the weather archetype. In dry, rain, mist, slush, ice, heavy rain and dense fog order, the stress values are 0, 0.35, 0.41, 0.58, 0.94, 0.85 and 0.91. The final feature is a pressure variable. During destination inference it is the square root of the ratio of a cell's mass to the maximum cell mass in that walk. This transformation reduces the gap between lightly and heavily weighted cells.

Training draws the underlying features from a broad uniform design, replacing the fifth coordinate with one of the seven stress values. Actual values in a destination plan can be strongly dependent. For example, the commute peak and night features share the same clock. Broad independent training coverage simplifies the approximation problem but spends some capacity on combinations that the released application seldom evaluates. A future study could draw contexts from a measured deployment distribution or explicitly weight regions by their operational importance.

### A six-step queue

Each draw within a context samples a road type, a lane obstruction, an arrival rate, a discharge capacity and an initial backlog. The highway chance increases with radius, smaller city size and pressure. Obstruction probability increases with weather stress, peak and pressure. A lognormal multiplier with log standard deviation 0.18 introduces persistent variation in the arrival rate across draws. An independent uniform multiplier between 0.83 and 1.17 varies the discharge rate. The queue starts with a Poisson count whose mean is 0.55 plus four times city size times commute peak.

Each of six one-minute steps samples Poisson arrivals and available departures. The backlog evolves as `max(0, previous backlog + arrivals − departures)`. A step counts as congested if the resulting backlog is at least six. This is a simple aggregate process. It does not simulate a signal schedule, lane changing, the detailed geometry of an intersection or the interactions among neighboring queues. The unit of simulation is a hypothetical approach. The process cannot assign a waiting time to a particular road user.

A blocked approach takes the fourth traffic category. Otherwise a backlog above the threshold on at least three steps takes the heavy urban category. A remaining highway draw takes the low-traffic highway category. All other draws take the moderate urban category. This explicit priority order resolves overlapping events. In particular, a congested highway can be represented by the heavy urban prototype. There is a loss of detail in that mapping. Separating highway congestion, stationary queues and temporary closures would expand both the simulator and its table of conditional scenes.

For each context the target is the four frequencies across independent draws. Estimating these soft labels reduces sensitivity to one unusual realization. The program checks that all contexts and target shares are finite and bounded, that shares sum to one and that no context is duplicated. The recorded screen accepted 25,600 contexts. A failed check would stop the experiment. This verification concerns the numerical design. It cannot establish how often a lane is blocked in a particular city.

| Context split | Unique contexts | Draws per context | Simulated queues |
|---|---:|---:|---:|
| Training | 16,384 | 48 | 786,432 |
| Development | 3,072 | 96 | 294,912 |
| Ordinary test | 4,096 | 192 | 786,432 |
| Shifted test | 2,048 | 192 | 393,216 |

The four streams use fixed seeds 7601 through 7604. The shifted test increases arrivals by 14%, reduces discharge by 10% and increases the chance of blockage by 70%. This is a deliberate test of a change to the generating process. Large numbers of draws improve the precision of estimates within that process. They supply no independent examples of weather or actual traffic.

### Five fits and two ways to initialize them

Each small network transforms the six rescaled inputs through 48 and 32 hidden units with hyperbolic tangent nonlinearities, ending in four logits. The five members together have 10,180 learned parameters before temperature scaling. Each member sees a different exponential weight per context, normalized to mean one. This implementation of a Bayesian bootstrap varies the emphasis given to examples while preserving the joint target distribution within an example. The network also starts at a different initialization and uses a different minibatch order.

Training uses 32 epochs, batches of 512, AdamW with initial learning rate 0.012, weight decay 0.003 and a cosine schedule that reaches 0.001. Each member preserves the state with the lowest development cross-entropy. A shared temperature is chosen from 61 evenly spaced values between 0.85 and 1.15 using development loss for the mean probabilities. The released value is approximately 0.995. The compact implementation stores the weight matrices as stacked NumPy arrays so that one set of operations can evaluate all five networks.

The alternative seed experiment asks whether combining several local sources of variation makes a practically useful difference. During fitting, a short arithmetic loop and a two-mebibyte memory copy are timed 128 times. The measurements are mixed with 32 random bytes from the operating system using a NumPy seed sequence. Five child sequences are created. One word from each child selects the parameters and sampling stream of a four-qubit simulation. A second word is combined with 256 sampled indices to produce the final bootstrap seed. Duplicate member seeds cause the procedure to stop.

The recorded run produced 124 distinct arithmetic timings and 127 distinct copy timings. The simulated distributions had mean Shannon entropy of 3.304 bits on a sixteen-outcome space. A uniform distribution on that space would have four bits of Shannon entropy. These quantities answer different questions. Distinct timer values can arise from scheduling, caches and timer granularity. A high Shannon entropy of simulated outcomes can arise entirely from a pseudorandom generator with a fixed seed. Neither diagnostic measures the physical unpredictability of a machine or its ability to receive distant information.

There is a reproducibility benefit to separating the sources. The context seeds remain fixed so two initializations encounter identical training targets. The five final bootstrap seeds appear in [the report](flow/report.json). A replay can use them without recreating a particular sequence of timing fluctuations. During inference the networks read their saved weights. Repeated scans at a fixed place and time have no dependency on CPU load or memory contention except for runtime and the usual numerical variation across machines.

### Results conditional on the weather category

The flow score is the mean fraction of draws falling in the predicted modal traffic category. The risk comparison maps all four categories through the simulator's labels for the supplied weather category, then uses an upper median for the predicted band. It averages the frequency of that predicted band across contexts. This calculation uses the simulation rules directly. The experiments below do not include the additional uncertainty of choosing a weather category from a city name.

| Predictor | Test flow accuracy | Test risk agreement | Shifted flow accuracy | Shifted risk agreement |
|---|---:|---:|---:|---:|
| Handwritten heuristic | 53.91% | 84.76% | 50.21% | 85.10% |
| Training mean | 52.07% | 85.22% | 44.54% | 82.08% |
| Five fixed seeds | 58.50% | 87.25% | 54.33% | 85.68% |
| First mixed-seed member | 58.50% | 87.26% | 54.41% | 85.67% |
| Five mixed seeds | 58.51% | 87.25% | 54.47% | 85.67% |

On the ordinary test, mean traffic log loss fell from 1.02778 for the heuristic to 0.89292 for the released ensemble. Traffic Brier score fell from 0.58368 to 0.52284. The mapped risk mean absolute error fell from 0.15459 to 0.12967 bands. Under the shifted process that last difference narrowed to 0.15256 versus 0.14684. The direction of the comparison with the heuristic survived, with considerably less margin on the shifted risk task.

The two ensemble families differ by about four thousandths of a percentage point in ordinary risk agreement. The fixed seeds have a slight advantage under the shifted process. One mixed-seed member even has slightly higher ordinary risk agreement than the average. This experiment supplies no persuasive evidence of an accuracy gain from hardware timing. The five fits remain useful as a diagnostic of variation within a common design. Whether that variation tracks error is a separate question, and the field study gives an example in which agreement offers little protection.

<a id="aggregation"></a>

## 9. From hypothetical scenes to one destination decision

### Building the environmental distribution

Seven environmental prototypes distinguish dry conditions, ordinary rain, mist, partial slush, ice, heavy rain and dense fog. Each specifies both a weather description and a pavement description from the supported vocabulary. Four traffic prototypes distinguish an urban road with moderate flow, an urban road with heavy flow, a lightly used highway and an urban road with a blocked lane. Taking their product creates the 28 ordered scenes. The whole calculation relies on this particular set. Several combinations a traveler may care about, such as an icy highway closed by a collision, have no separate prototype.

The environmental prior begins with seven positive weights. In order these are `0.68`, `0.135`, `0.05 + 0.05n`, `0.005 + 0.105c`, `0.003 + 0.09c`, `0.026` and `0.006 + 0.012n`. Here `n` is the night feature and `c` is a cold-season proxy. Dividing by their sum produces the distribution. The cold proxy scales the absolute latitude above 22 degrees over a range of 36 degrees and clips to the unit interval. It multiplies that result by a seasonal cosine with offset 0.52 and amplitude 0.48. The northern peak lies near January 15. The seasonal phase is reversed south of the equator.

These values express assumptions, including a substantial default weight on dry roads. Within the offline configuration every cell starts with the same environmental distribution. A change in cell occupancy therefore cannot alter the marginal weather probabilities on its own. It can still alter the conditional traffic distribution and the overall band. This distinction explains an important feature of the saved Seattle calculation and the failure analyzed in Section 12.

### Bringing in optional observations

The optional import uses the global aviation weather cache from the NOAA Aviation Weather Center. The parser reads a bounded gzip response, checks the expected columns and discards invalid or flagged reports. A report must have an identifiable station, valid coordinates and an observation time with a time zone. Reports flagged for loss of signal, maintenance or disabled present-weather sensing are skipped. Values outside the supported temperature and visibility ranges are rejected. The latest eligible report per station is retained before sorting by great-circle distance.

At most four stations within 45 kilometres and 90 minutes of the query can enter a calculation. Future reports are excluded. A station contributes a distribution over the seven prototypes according to a fixed set of weather rules. Freezing precipitation and ice pellets concentrate weight on ice. Snow shifts it toward slush and ice. Rain near freezing produces a different mixture from rain in warmer conditions. Fog, mist and very low visibility receive their own adjustments. These are heuristic translations between meteorological observations and hypothetical road surfaces.

Spatial weighting uses the offset from each cell to the selected station. Its multiplier decays as `exp(−distance_km / 25 − age_minutes / 80)`. The prior receives weight 0.35 before station terms are added. The seven entries are then normalized separately for every cell. Conditions can vary across the square in this configuration. Nearby stations can be affected by the same storm. Combining several reports does not guarantee a corresponding increase in independent information.

An airport can be a particularly poor guide to a treated road, a shaded bridge or a steep change in elevation. The software cannot resolve those differences from airport data alone. A user can see how many stations contributed and whether the available weather source fell back to the ordinary simulation. Switching this feature on changes the information available to the model. Any comparison with a destination-only run should identify that change explicitly.

### Integrating the table

Let `mᵢ` denote the time-averaged mass in cell `i` and `eᵢⱼ` the environmental probability for prototype `j` there. For ensemble member `b`, let `qᵦᵢⱼₖ` denote the probability of traffic prototype `k` conditional on the cell and environment. Each member produces a seven-by-four joint table by summing `mᵢ eᵢⱼ qᵦᵢⱼₖ` over the 81 cells. The five joint tables are averaged element by element. The result assigns a nonnegative weight to each of the 28 scenes.

Let `sⱼₖₗ` denote the H200 score for overall band `l` given the corresponding scene. The final probability vector is the sum of each scene's score vector multiplied by its joint weight. This is an application of total probability within the defined simulation. A conditional table, a traffic distribution and an environmental prior can each be examined independently. They also create different opportunities for error. If the score for an icy road is correct but the environmental distribution almost never places weight on ice, the overall prediction can severely understate the frequency of a difficult surface.

To produce one band, order the probabilities from Low through High and take the first position whose cumulative mass is strictly greater than one half. A distribution of 0.40, 0.35 and 0.25 gives Medium even though its largest individual entry is Low. With exactly 0.50, 0.30 and 0.20, the result is also Medium. This tie choice gives the upper median. A median minimizes expected absolute error for ordinal indices under the modeled distribution. A policy that treated missing a High case as disproportionately harmful would need a separately justified loss function.

Two uncertainty measures accompany the shares. The first is Shannon entropy in bits of the averaged three-band distribution. Its maximum is about 1.585 bits at equal shares. The second is the entropy of the average minus the average entropy of the five individual distributions. This difference measures how much members diverge in their probability allocations. The software clamps a tiny negative numerical difference to zero. Vote counts summarize how many individual medians agree with the combined median. A vote ignores magnitudes and can change discontinuously as a share passes one half.

### Reconstructing the Seattle reference

The fixed query is `Seattle, WA` at 03:57 UTC on 1 January 2027. The matched civil time is 19:57 on 31 December 2026 in Seattle. No airport observation entered this reference. The dry environmental weight was approximately 62.52%. Rain received 12.41%, mist 8.02%, slush 7.21%, ice 6.07%, heavy rain 2.39% and dense fog 1.37%. Rounding can cause displayed totals to differ slightly from 100%.

| Graph | Low share | Medium share | High share | Upper median |
|---|---:|---:|---:|---|
| Adjacent links | 60.8325% | 20.6705% | 18.4970% | Low |
| Adjacent and long links | 60.8778% | 20.7446% | 18.3776% | Low |

The occupancy distributions differed by 0.12042 in total variation. The Low share increased by about 0.045 percentage points, far smaller than the movement in the spatial distribution. Both calculations remained on the same side of the median threshold. All five ensemble members returned Low. The total entropy was approximately 1.35577 bits and the between-member difference was about 0.0000104 bits. The scenario mixture was considerably less concentrated than a glance at the unanimous vote might suggest.

A useful reproduction compares the complete vectors and the query time. The [reference](results/seattle.json) includes the template digest, model digests, conditional scores, expected shares and individual bands. The [local comparison](scripts/check_local.py) runs the transformer before loading that reference for comparison. Typing Seattle in the ordinary interface uses the current clock and can give different numbers. There is no location-specific override. The preserved example offers no validation of the surface in Seattle that evening.

<a id="motion"></a>

## 10. Motion, long-range attention and an impossible prediction control

### A setting in which distance matters

To see a task where access to a distant signal can genuinely help, consider two small occupancy frames taken one second apart. There is one moving object. The grid has twelve rows and sixteen columns, each representing a square metre. Given the earlier location and the present location, will the object be in the central four columns two seconds from now while still within the vertical extent of the grid? The simulated motion is constant velocity. Both locations are available to the model. The issue is whether its architecture allows them to be combined.

The generator selects a present row from one through ten and a present column from two through thirteen using zero-based indexing. Vertical velocity takes values from minus one through one. Horizontal velocity takes values from minus two through two. Subtracting velocity from the present location defines the earlier location. These ranges ensure both supplied frames have exactly one occupied cell. The target checks whether the extrapolated horizontal coordinate lies from six through nine inclusive and the vertical coordinate remains between zero and eleven inclusive.

This task has an exact non-neural solution. Write the positions as `p(−1)` and `p(0)`. The one-second displacement is their difference, so the two-second projection is `3p(0) − 2p(−1)`. Under the stated assumptions this calculation solves every valid noiseless case. It also provides an independent decoding check for the generated masks. Any learned system should be judged alongside that simple baseline. The experiment tests what a neural representation can recover and where it fails. For a real tracker, the constant-velocity assumption would itself require evaluation.

The generator creates 50,000 draws, groups them by the ordered pair of occupied positions and retains one copy of each pair. The 1,800 unique histories are split into 1,440 training examples and 360 tests. Because the velocity choices and positions are finite, these histories cover a small combinatorial space. A held-out history can still share one position or a velocity with many training histories. It would be a substantial change of task to include several objects, occlusion, unknown scale, frame jitter or a moving camera.

### The local and global readers

Both readers receive two occupancy channels and fixed horizontal and vertical coordinates scaled to the interval from minus one to one. A one-by-one convolution projects these features into 32 channels. A three-by-three convolution with padding then mixes neighboring cells. Both layers use GELU activations. The current occupied position determines the token from which the model makes its decision. In the local reader this token passes directly to the decoder. The decoder uses 48 hidden units and produces two class logits.

The second reader uses that same type of token as a query into a four-head attention operation over all 192 encoded cells. Its result is added to the query before the decoder. A displacement of two columns moves the previous object outside the local reader's immediate window. A global reader can still access its earlier coordinate. The difference is particularly clear if two histories put the present object in the same cell, with the earlier position two columns to the left in one history and two columns to the right in the other. Both local windows may look identical even when the future corridor outcomes differ.

Both networks were fitted with cross-entropy, AdamW at learning rate 0.004, batches of up to 192 and 45 epochs. Their parameter counts differ because one contains an attention layer. An alternative experiment could give a local network more layers, a larger receptive field or a dedicated displacement calculation. The comparison here is specific to the released readers. It cannot establish that attention is the only or most efficient way to recover motion.

### What happens when a frame is damaged?

The clean test contains 114 positive and 246 negative histories. Always predicting outside would yield 68.33% accuracy. The local network gets 315 of the 360 examples right. The attention network gets 357 right, identifying 113 of the 114 positive cases and 244 of the 246 negatives. The gain on this clean task is substantial. The direct kinematic computation still reaches 360 under the construction rule.

| Intervention | Local accuracy | Global accuracy | Global recall | Global specificity |
|---|---:|---:|---:|---:|
| Two intact frames | 87.50% | 99.17% | 99.12% | 99.19% |
| Clipped Gaussian noise | 81.39% | 91.94% | 81.58% | 96.75% |
| Previous frame shifted right | 71.39% | 73.89% | 56.14% | 82.11% |
| Previous frame erased | 61.67% | 51.94% | 48.25% | 53.66% |
| Frame order reversed | 58.89% | 58.61% | 28.07% | 72.76% |

Gaussian noise has standard deviation 0.08 before values are clipped into the unit interval. The drift test rolls the earlier frame by one column, including wrapping at the edge. It represents a registration error while retaining the original targets. Reversal changes the temporal meaning of both frames. Erasure creates a history containing no earlier position. The experimental evaluation feeds these interventions directly to the networks. The ordinary application enforces stricter validity checks and will refuse many of these examples.

The erasure case is particularly informative. The reader that performed best with two intact frames falls below the constant outside baseline after losing the earlier position. An architecture can be more dependent on evidence precisely because it learned to use that evidence well. A system that expects a valid signal needs a way to recognize missing data and a policy for handling the absence. It also needs a separate check for plausible but misaligned data. A shifted earlier position can pass basic mask validation yet give the network a misleading estimate of motion.

### Pairing each history with opposite futures

The [counterfactual experiment](counterfactual.py) replaces the deterministic future with a balanced hidden branch. Each of the 360 histories appears with both possible labels. The earlier and current frames are identical in the two copies. The ordinary models produce one prediction per history and that prediction is compared to both labels. Exactly one comparison in every pair succeeds. Both models therefore score 50%, regardless of the quality of their ordinary kinematic predictions.

For a randomized decision generated independently of the hidden branch, the expected success remains one half. If the probability of choosing the positive class is `p`, then success under a fair hidden branch is `0.5p + 0.5(1 − p)`. Additional local random draws cannot change that identity. Conversely, a future event that leaves correlated evidence in the present can be partially predictable. Testing such a proposition requires specifying which evidence is available, when it is available and how it relates to the event.

The fictional branch in [the result file](results/fork.json) copies the future bit by assumption and achieves 100%. Flipping the supplied answer for every fifth pair reduces that score to 80%. These numbers illustrate the value of access to the label and an imposed error rate. They are constructed consequences of the rules of the thought experiment. No hardware measurement, fitted model or software interface in the application receives a future bit.

A related control appears in the destination result. It enumerates three possible hidden states while holding the visible destination input fixed. A single ordinary prediction can agree with one of the three. A fictional observer granted perfect access can agree with all three. The three worlds are deliberately balanced for the illustration. The result gives no reason to assume that actual road conditions have equal prior probabilities. Its role is to reveal exactly what extra information the fictional claim requires.

These two examples clarify why the word nonlocal needs a precise object. In a frame, the relevant earlier location exists in the input and may lie outside a receptive field. In a graph walk, the nonlocal edge is an assumption about connections among abstract cells. In the hidden-branch experiment, there is no differentiating information in the input at all. Combining techniques from the first two cases cannot supply the missing variable in the third. That leaves a genuine empirical question about correlations in available geographic and temporal features, which the next study begins to address.

<a id="field"></a>

## 11. Prospective pavement protocol

### Choosing a test that can fail

A destination experiment needs a reference that exists independently of the simulation. The obvious reference for a claim about road safety might be a later collision on the proposed route. No route is supplied, the outcome is rare, and a reliable denominator would require an exposure study over many journeys. A short experiment cannot answer that question. We chose a narrower observable with broad coverage and an independent clock. Finnish road weather stations report categorical pavement states. A prediction can be assigned to each public station location before a new pavement observation becomes available.

The operational question was whether the destination band, the five-member consensus or the presence of long links could anticipate a more concerning pavement category in the next eligible bulk update. This test is deliberately imperfect. The simulated overall band includes traffic and conflict, while a station looks at a particular patch of pavement. Even a perfect representation of one target could disagree with the other. The separate conditions head offers a second comparison closer to pavement, though that head still includes visibility. Both questions and the reference mapping are recorded so readers can judge the extent of the mismatch.

The [analysis plan](results/FIELD_PROTOCOL.md) and [prediction file](results/field-forecasts.json.gz) were committed together in [the forecast commit](https://github.com/ornab74/decisions_for_decisions/commit/d87b418652e4996abf5211d02547a1afd267806bd7a6320bc0e7d5b85cd144ce). The forecast had a detached SHA-256 digest. The later observation extract includes the digest of the file against which it was collected. A mismatch prevents combined scoring. This procedure helps preserve the order of the experiment and makes any future replacement visible when a reader uses the original commit as the reference.

### Population and chronology

The primary population includes every station marked `GATHERING` in the Fintraffic Digitraffic road weather registry at query time. The registry supplied the station IDs and geographic coordinates. The separate sensor definitions supplied the expected name and code meanings for sensor 27, `KELI_1`. The procedure checked uniqueness of station identifiers and broad geographic bounds. It did not select roads according to the outcomes, the model's confidence or the availability of airport coverage.

For each site the application received a latitude and longitude rounded to six decimal places, with the same query time for the entire registry. No station name, station identifier, recorded condition or traffic estimate entered the primary classifier. Raw coordinate input follows the default population and approximate clock path. The environment and queue therefore vary principally with latitude and the estimated local hour. This is a loss of potentially useful context compared with matching a named city. Its consistency across the registry makes the limitation easier to describe.

The H200 evaluated each of the 28 scenes once for the common table. Checks for model identity and abstention were applied to every row. The conditional table in the field forecast is identical to the one preserved for Seattle, including the model and template fingerprints. A second query for each station would repeat the same neural calculation without changing its inputs. Reuse also kept station identifiers out of model calls. Each site still received its own spatial and traffic calculation.

| Event on 1 January 2027 | Time in UTC |
|---|---|
| Shared prediction time | 04:00:44 |
| Forecast lock used by eligibility rules | 04:00:50 |
| Recorded forecast commit time | 04:00:54 |
| Earliest eligible measurement | 04:03:17 |
| Latest eligible measurement | 04:09:55 |
| Bulk result acquired | 04:11:05 |
| Outer eligibility cutoff | 04:25:50 |

The plan called for the first valid bulk response approximately ten to twenty minutes after the lock, with an outer limit of twenty-five minutes. The acquired response is about ten minutes and fifteen seconds after the lock. The actual station measurement times differ. This is a study of the next available reports during a short window. It does not assign every observation a common ten-minute prediction horizon. An existing surface can persist across the lock even when its reported timestamp is later.

### Reference bands and eligibility

The reference is a grouping of the source codes. The provider supplies condition names and numerical values. The following assignment to ordinal classes is a project design choice. It was recorded before inspecting the outcomes.

| Reference | Sensor values | Interpretation used here |
|---|---|---|
| Low | 1 | Dry |
| Medium | 2, 3, 4, 8, 9 | Moist, wet, wet and salty, probably moist and salty, or slushy |
| High | 5, 6, 7 | Frost, snow or ice |
| Excluded | 0, unavailable or invalid | Fault or no interpretable current value |

This assignment gives slush the same band as the corresponding partial-slush template. A different application could have sound reasons for assigning some slush or heavy wet conditions a higher priority. Salting can also change the meaning of a moisture observation. The grouping should be preserved when reproducing this test. New groupings should be identified as sensitivity analyses or as new protocols before collecting fresh data.

A station needs exactly one matching site entry and one interpretable value for the selected sensor. Its timestamp must be strictly after the lock and no later than the earlier of retrieval and the outer cutoff. The script excludes missing sensors, ambiguous records, earlier observations, future observations, faults and invalid measurements. It makes no attempt to impute unknown categories or use a second sensor to fill gaps. The archived extract retains station identifiers, values and timestamps sufficient to reapply the eligibility decisions. The analysis does not independently certify sensor calibration or quality.

### Comparisons and decision criteria

The primary effect is the difference in mean absolute error between the full destination model and its adjacent-only control. Both are evaluated at the same stations. For each station, encode Low, Medium and High as zero, one and two, take the absolute difference between each method and the reference and subtract the adjacent-only error from the full error. A negative average would favor the extra links. The predeclared criterion for improvement requires the upper endpoint of the paired interval to be below zero.

Road stations nearby can share weather and road conditions. Treating all sites as independent would generally give an overly simple uncertainty calculation. The plan divides the map into blocks one degree of latitude by two degrees of longitude using the floor of latitude and the floor of longitude divided by two. For each block the evaluator retains the sum of paired differences and the number of observations. A bootstrap draws the same number of blocks with replacement, divides the resampled error sum by the resampled count and repeats this 2,000 times with seed 214365.

The 2.5th and 97.5th percentiles define the interval. Fewer than ten blocks would limit interpretation to a descriptive result. Blocking can account for some local dependence but cannot supply independent days or independent storm systems. A weather pattern extending across many blocks is an important remaining source of dependence. An especially simple case occurs when both methods make exactly the same choice at every station. Then every possible resample of the paired error differences is zero.

The plan also calls for confusion counts, class-specific recall, exact matches, the multiclass Brier score, a constant Medium comparator and a pooled forecast. The pooled distribution is the average primary prediction over the entire registered population, computed without conditioning on later eligibility. It tests how much site-specific variation matters. The vote analysis separates unanimous decisions from split votes. If one group is empty, its performance and the difference between groups remain undefined.

The exploratory weather comparison uses only eligible sites for which a recent airport report was available before the lock. Each method is scored on those same sites. The archive includes [the original aviation snapshot](results/field-airports.csv.gz) with its digest in the forecast, allowing the spatial matching and weather calculations to be repeated locally. Airport observations remain outside the primary analysis. No outcome in the pavement file was used for training or to revise the Seattle checkpoint.

<a id="field-results"></a>

## 12. Field results and diagnosis

### A single predicted category

The registry contained 529 active sites. Of those, 48 lacked the chosen sensor, 15 had an invalid or fault reading and 55 supplied measurements no later than the lock. That left 411 sites, about 77.7% of the registered population. The results describe the eligible subset. Sensor availability and reporting cadence can depend on geography and weather, so it would be unsafe to assume the omitted sites have the same distribution.

Among eligible readings, 12 were dry. The Medium group contained 48 moist, 113 wet, 73 wet and salty and three probably moist and salty readings. The High group contained 127 snow and 35 ice readings. There were no eligible frost or slush values in this snapshot. The resulting reference distribution was 12 Low, 237 Medium and 162 High. The Low class made up just 2.92% of the sample.

The destination-only model assigned Low to every eligible site. Its nominal recall for Low was therefore 100%, while its precision for Low was only 2.92%. It recovered zero of the 237 Medium observations and zero of the 162 High observations. The two-band errors alone contributed 324 units of absolute error. The 237 one-band errors brought the total to 561, or 1.36496 bands per site.

| Observed pavement band | Predicted Low | Predicted Medium | Predicted High |
|---|---:|---:|---:|
| Low | 12 | 0 | 0 |
| Medium | 237 | 0 | 0 |
| High | 162 | 0 | 0 |

A simple rule that always assigns Medium matched 237 of 411 sites, or 57.66%. Its 174 errors each cost one band, giving mean absolute error 0.42336. This comparator is intentionally crude. It shows how much performance can be lost by insisting on a narrow Low decision in a winter snapshot. The constant rule itself never identified a High observation, so it would be inadequate for any task where recognizing those cases matters.

### The graph comparison

| Forecast on 411 sites | Exact matches | Mean absolute error | Brier score |
|---|---:|---:|---:|
| Destination with long links | 2.92% | 1.36496 | 0.98884 |
| Destination with adjacent links | 2.92% | 1.36496 | 0.98841 |
| Surface and visibility with long links | 2.92% | 1.36496 | 1.01382 |
| Surface and visibility with adjacent links | 2.92% | 1.36496 | 1.01397 |
| Pooled destination probabilities | 2.92% | 1.36496 | 0.98888 |
| Always Medium | 57.66% | 0.42336 | 0.84672 |

The primary paired difference was zero. There were 43 geographic blocks, and the reported 95% percentile interval was [0, 0]. Every individual paired difference was exactly zero. This degenerate interval comes from identical categorical decisions in the observed sample. It provides no evidence that the two models are equivalent under different conditions. The prespecified criterion for improvement was unmet. The Brier scores differed slightly, with the adjacent-only version of overall risk performing marginally better on that measure.

The full model's Low share ranged from 58.43% to 58.96%, with a mean of 58.49%. The mean Medium and High shares were about 21.40% and 20.12%. The average distribution put considerably more weight on Low than the observed frequency of the pavement proxy. These shares are generated for simulated overall risk, so the difference cannot by itself quantify miscalibration for the separate target of real collision probability. It is compelling evidence against interpreting these shares as accurate forecasts of the selected pavement categories in this setting.

The site-level entropy varied from about 1.3867 to 1.3949 bits. Every eligible case had the same five-member agreement, including 399 incorrect decisions. Thus 97.08% of unanimous decisions missed the reference, and every incorrect decision was unanimous. There was no split-vote group. The missing comparison should be reported as unknown. Returning a score of zero for an empty group would invent a result. More fundamentally, five similar queue networks trained on the same simulator share the same environmental assumptions. None has a separate view of the road.

### What changed with airport observations?

An airport report was available for 336 registered sites before the lock. Among eligible pavement measurements, 238 were covered. Their reference counts were seven Low, 147 Medium and 84 High. On these same 238 sites, the primary model achieved seven matches and mean absolute error 1.32353. The airport-assisted model achieved 110 matches and mean absolute error 0.57143. Its Brier score was 0.77392 compared with 0.98787 for the destination-only model on this subset.

| Observed pavement with airport coverage | Assisted Low | Assisted Medium | Assisted High |
|---|---:|---:|---:|
| Low | 7 | 0 | 0 |
| Medium | 44 | 103 | 0 |
| High | 8 | 76 | 0 |

The assisted forecasts moved 179 decisions to Medium and left 59 at Low. This recovered 103 Medium cases and reduced the absolute distance of 76 High errors. Eight High cases were still called Low. None was correctly recognized as High. The assisted conditions head produced the same categorical counts as the overall head. Its Brier score was slightly different at 0.77655.

The apparent improvement from 2.94% to 46.22% needs a comparator on exactly the same population. Always assigning Medium would have produced 147 matches, or 61.76%, and a mean absolute error of about 0.38235. The weather-assisted result is substantially better than the primary result yet falls short of this simple rule on both exact matches and absolute error. The substantive question for another study is how to turn a weather observation into an appropriately uncertain estimate of a specific surface, including the possibility of snow and ice after precipitation ends.

### An algebraic reason for the bias

We examined the mechanism after seeing the outcomes. This diagnosis and the following input sweep are exploratory. Neither changed the released model. The dry weight before normalization is always 0.68 in an unassisted query. Summing the seven raw terms in Section 9 gives `0.905 + 0.062n + 0.195c`. Both inputs range from zero to one, so the normalized dry weight has a lower bound of `0.68 / 1.162`, approximately 0.585198. Every cell in an unassisted query receives this same environmental distribution.

On the frozen conditions head, all four dry traffic prototypes allocate almost all their mass to Low. Multiplying the lower bound for dry weather by the smallest normalized Low score of the four dry prototypes yields about 0.58519792. Each traffic distribution sums to one. Consequently, dry conditions alone force the conditions head above the one-half threshold for every valid destination-only plan using this table and prior. Even an extreme redistribution of mass over the cells cannot change the conditions median in that branch. This is a structural limitation that follows from the actual numbers.

The overall risk head has a different table. Congested dry and obstructed dry approaches can move mass away from Low. The preceding lower bound does not apply to that head. To investigate the overall output, [a separate script](audit_destination.py) evaluated a designed grid of 3,360 inputs. It crossed seven latitudes, five population settings including absent population, four January and July weekday or weekend dates and all 24 whole hours at longitude zero. No station readings or outcome labels enter that computation.

The resulting [sensitivity report](results/sensitivity.json) contains 3,144 Low, 216 Medium and zero High decisions. The largest High share on this grid was about 28.73%. Only eight inputs produced split votes. Adding long links changed two median decisions, both from Medium to Low. The median total variation of cell mass was about 0.127, while the median of the largest absolute shift among the three band shares was only about 0.00094. Even the largest shift in any band across this grid was about 0.00304.

This grid is a diagnostic design and does not represent the travel frequency of different populations or locations. Its absence of High decisions cannot prove that every possible continuous setting has the same limitation for overall risk. The algebraic argument for the conditions head is stronger and more specific. Together the two results suggest that changing the occupancy graph while retaining this prior would be a poor way to solve the observed winter failure. A new research version would first need an explicit and testable model of which environments occur.

### The scope of the negative result

One short winter sample cannot settle performance in summer, at night in a tropical city or during another storm. A single sensor may have local effects that are absent elsewhere on the road. The study has no direct observation of near misses, injuries or a driver's path. There is no basis for converting a pavement agreement percentage into an estimate of accident risk, either positively or negatively. The operationally relevant finding is narrower and clear. In this prospective check the frozen destination-only system provided no useful separation of the three selected pavement classes. It should not be used to make travel decisions.

<a id="portable"></a>

## 13. Portable inference on Linux and Windows

### Version 2.0 and the distinction between resident weights and fresh predictions

The second desktop release changes the execution contract. For every valid scene it computes the transformer features, the learned projection, all four expert outputs, the selector, temperature calibration and policy checks. A destination request evaluates all 28 generic scenes in a single forward pass. Neither the destination interface nor the five-field interface can use the historical CPU-only classifier or the archived Seattle scores. The app can open without weights so a user can install them. If installation is incomplete, an attempted scan stops before producing a band. Inspection of the [build recipe](scripts/build_desktop.py) reveals which model inputs the executable includes. The reference scores and small decision export are absent. The [worker](worker.py) has a separate, explicit list of source dependencies.

The weights have two distinct origins. The first file is the original 7,160,799,872-byte GGJT v3 Q8_0 model. Each quantized group represents 32 signed values with a half-precision scale. The reader checks the model digest, dimensions, tensor types and alignment. It maps the verified descriptor read-only, loads embeddings and reconstructs tensors from the block scales. The second file, `h200/model.pt`, contains the trained parameters retained by the selected run. Their identities and shapes matter. A dense output projection from the last attention layer accounts for 16,777,216 of the 18,837,072 updated parameters. The remaining 2,059,856 parameters belong to the experts and their selector. The code checks the expected set of trainable names. It then restores those tensors, including the entire learned projection in floating point. The calibration temperatures, lexical vocabulary and output schema come from a separately verified report. Substituting the original Llama base alone would leave out the learned road task.

The word “scan” refers to supervised classification. The model reads a formatted prompt with a fixed action tag and uses activations of the last input token as a readout. It also extracts information over intermediate depths and token positions. A language-generation pipeline could apply a vocabulary projection and sample a next token. Here the training target was a distribution over three ordered labels for each of three questions. The classifier uses the trained attention output projection and feed-forward pathway at the last position, then evaluates its heads and policy. It has no need to generate text. A short answer with no autoregressive decoding still requires all 32 transformer layers.

The destination batch includes 28 full prompts and 25 field prompts. The latter consist of five unknown references and the distinct combinations of field name and observed value needed to reconstruct every field representation. Each is encoded with the base vocabulary and processed again when the user submits the next request. The batch totals 2,178 input tokens. The [prefix implementation](scan_llama.py) builds a tree whose edge key is the parent node and the next token ID. Identical tokens with different histories occupy distinct nodes. This is important for a causal model. Two suffixes that happen to contain the same word need not have the same representation after attention. The complete path from the beginning of the sequence determines whether two positions can share a computation.

For this grid the 2,178 tokens reduce to 1,014 distinct prefix nodes. At a given layer, the worker evaluates the linear projections for those nodes. It rotates the query and key vectors using the depth of each node in its own sequence. It then expands the projections back to ordinary padded sequences for causal attention. The mask prevents attention to later positions, including right padding. Selecting one representative for each prefix after attention recovers a compact tensor for the feed-forward operation. The position pools for the surface expert use each original sequence's length. At the end of a pass the tree and node activations go out of scope. There is no persistent prefix cache across user requests. The [attention regression](test_scan_llama.py) compares branching, repeated and differently sized paths against ordinary independent causal forward passes.

A second design choice concerns storage. A process that dequantizes the entire base in memory can have a much larger footprint than the Q8_0 file. For CPU execution the worker keeps its embeddings and the final classifier block available, then reconstructs and releases each of the first 31 blocks in turn. Linux can also discard the corresponding pages from the process mapping after each step. File pages may remain in the operating system's cache. This explains why resident process memory, system file cache and the physical file size are three different quantities. Nonresident blocks still contribute to the forward pass. The machine pays for reading and reconstructing them on every scan. On hosts with appropriate instructions the first layers use BF16. A CPU lacking this acceleration uses FP32 matrix operations with the base weights rounded through the training representation. The final block and trained projection use FP32.

A CUDA engine with at least 18 GiB free at initialization can hold all the blocks in device memory. On a smaller device it attempts the streaming approach. This switch controls the placement of weights. It is not an experimentally established minimum GPU specification. The model prefers native BF16 and provides an FP16 computation path on other compatible CUDA devices. Memory fragmentation, OS reservations, the selected wheel's architecture coverage and driver compatibility still matter. Explicit CUDA mode stops on device failure. The original H200 training and deployment confirm the original model's accelerator path. They do not constitute a benchmark of this new desktop CUDA worker.

Each worker verifies the weights at load. The app and worker check file metadata before and after scans and stop on a change. The launcher sends the five fields, a batch size implicit in the list of scenes and a fresh request identifier over local pipes. It requires the corresponding response, one completion event for each layer in order, the expected backend and a consistent batch receipt. A second execution receives a different ID even when every probability is identical. IDs help diagnose accidental reuse. They cannot prove correctness independently of the code that emits them. For independent inspection, a reader can build the application without historical assets, monitor the worker, inspect the layer loop and compare two new executions before opening the reference data.

In one [CPU comparison](results/llama-local-cpu.json), the direct forward pass and a second pass through the installed worker produced identical digests for the ordered risk score matrix. The direct CPU pass matched all 28 risk choices and all 28 surface and visibility choices previously recorded on the H200. Across the 84 risk probabilities, the largest absolute difference was approximately 0.00002293. For surface and visibility it was below 0.00000040. The reference contains no conflict matrix, so we do not report an equivalent 28-scene comparison for conflict. At the recorded Seattle clock the fresh aggregate was 0.60877780 Low, 0.20744586 Medium and 0.18377634 High. The median was Low. The example suite separately produced Low, Medium, High and an abstention for an unknown surface. Every comparison here uses simulated scenes. None adds evidence about hidden conditions.

This change costs time and makes the runtime easier to inspect. It also enables an arbitrary admissible scene to use the same supervised model as a destination's component scenarios. The mechanism that connects a destination to the 28 scenarios remains the same. An improved execution contract does not repair the gap in the field experiment. That would require new observations and a new evaluation.

### Historical comparison with version 1.0.0

The remainder of this section documents the archived [version 1 implementation](https://github.com/ornab74/decisions_for_decisions/tree/v1.0.0), its numerical checks and its smaller memory measurements. The executable described below has been superseded. The original study remains reproducible using the historical tag.

### Separating three kinds of computation

A research application is easier to audit if a reader can run it without obtaining the original accelerator. That goal creates a practical question about what needs to be carried over. The Seattle desktop uses three distinct execution paths. A finite table supplies conditional scores for destination simulation. A NumPy implementation of the CPU scene network handles the supported five-field interface. The motion view runs both learned raster networks on retained test examples. Each path has its own reference and verification method.

The destination path takes advantage of a property of the experiment. The scene model never sees the city, current time or name of a weather station. For a fixed grid of descriptions its neural outputs are constant apart from numerical variation. Computing these outputs once and storing their full class vectors preserves all values the subsequent calculation needs. The table contains no preassigned list of cities and labels. The application resolves a place, constructs the environmental field, solves two graph evolutions, evaluates the queue ensemble and performs the weighted reduction on the user's CPU.

The implementation checks the template order against a hash of the encoded scene list. It verifies the pinned digest of the recorded scores and the identities of the base, H200 checkpoint and queue ensemble. The lookup is keyed by the exact serialized scene. A new or modified scene cannot borrow the score of its nearest neighbor. This gives the replay a useful property for research. If the experimental vocabulary changes, the application must acquire a new table from an identified model or use a separate model service. An old lookup cannot silently answer a new question.

The five-field path has a different contract. Its inputs can vary within the observed schema. The portable release evaluates the independent CPU model, including its trained embeddings, interaction between questions, temperature scaling and review gates. Its performance on unfamiliar wording is shown in Section 6. A person requiring the H200 expert mixture for arbitrary supported scene inputs must run the original PyTorch service with the verified base and checkpoint. Downloading extra weights to a folder does not switch a running desktop to a different classifier.

### Preserving numeric behavior

The [exporter](scripts/export_portable.py) loads the CPU and motion checkpoints with tensor-only deserialization after verifying their hashes. It stores all retained tensors in an uncompressed NumPy container, with a prefix distinguishing the two motion readers. The test frames are represented by two occupied-cell indices per example. Because the grid has only 192 cells, an unsigned byte holds each index exactly. The exported targets use the same compact integer representation. Every stored array is reopened with object deserialization disabled and compared element by element with its source.

The [historical portable implementation](historical_v1.py) uses matrix products, stable softmax, layer normalization, the error-function form of GELU and multi-head attention. It takes advantage of the binary hashed lexical vector by summing the selected embedding columns. For motion, it computes the local convolution over padded neighborhoods, then forms the attention output for the current object token. These operations can have different orders of floating point accumulation from a training framework. Identical weight tensors therefore do not imply bit-identical probability vectors across every implementation.

A numerical check should include behavior at policy boundaries. In an early comparison one calibration example with exactly three unknown words out of twenty produced different diagnostic flags. The original PyTorch review check converted a single-precision value to a Python scalar. Its representation of 0.15 is slightly above the Python comparison value. The tensor comparison that selects the temperature uses a threshold at tensor precision. The CPU port now reproduces both decisions separately. The output was withheld in both versions. The missing diagnostic flag was still a discrepancy worth fixing, and the case remains in the regression suite.

The expanded [parity test](check_parity.py) reconstructs the original five fields across all seven approved partitions, includes the 28 destination templates as ordinary scene inputs and adds four integration cases. This yields 18,965 inputs, with overlap possible between those groups. It compares all three raw choices, all nine probability values, the final label, the action, review reasons and the human-review flag. The original CPU model withheld 4,671 of these responses. The portable decisions and flags matched throughout. The largest absolute difference among 170,685 class probabilities was approximately 0.0000008345.

The motion check first reconstructs the entire held-out frame split independently and compares the frames and labels. It then compares the two probabilities of corridor entry, one per model, for each pair of frames. Across 720 scores the maximum absolute difference was about 0.0000007749 and all binary decisions matched. The tolerance for both comparisons was 0.00001. These measurements in [the parity report](results/parity.json) evaluate implementation fidelity. Many of the inputs are training examples. The counts should never be presented as a second estimate of generalization.

### Which part uses the memory?

The first profiled Linux executable allocated a dictionary with fully decoded records for each name in the city file. This made repeated lookups easy but required a large number of Python strings, tuples, lists and numeric objects. On the test desktop the median peak through five tabs was 167.48 MiB, compared with about 61 MiB resident before the first scan. A command using a coordinate pair bypassed the city dictionary and consumed far less. The comparison pointed to a concrete optimization outside the model.

The compact version preserves the original compressed CSV and adds a sorted table of numeric name codes and row offsets. A search finds the small set of candidate rows, decodes those records and checks the full normalized names before doing any regional or population filtering. Name codes are only a search aid. Different names that share a code still require an exact string comparison. The binary table adds 1,293,296 bytes before archive compression. The record comparison checked the returned values and original order for all 141,530 normalized names in 161,662 records.

In three fresh runs of the compact local build, the median desktop peak fell to 77.90 MiB and the maximum reached 78.09 MiB. The median first city scan from submission through widget update fell from about 1.056 seconds to 144 milliseconds. Fifteen subsequent queries across the three sessions took a median of 56.64 milliseconds through the interface, with 9.04 milliseconds spent inside the simulation. The timer for the graphical result includes event dispatch and rendering work. The measured launch time to a verified window, about 1.13 seconds at the median, is additional.

The [requirements report](REQUIREMENTS.md) distinguishes the development build from the downloadable release. On the locally built Debian comparison package, the archive occupied 43.16 MiB, the extracted application allocated about 112.10 MiB and the per-user installer made a second copy. Different toolchains and filesystems can change those numbers. A Linux user can repeat the graphical sequence with `gui-benchmark`. The measurement script also runs the plain terminal, city command and coordinate command, records resource usage at process exit and separates those figures from the display server and operating system.

### A release a reader can inspect

Native builds target Windows x64, Linux x64 and Linux ARM64. The packaging workflow fetches the exact Git commit, checks model files and the complete city lookup, runs portable tests, builds a directory containing the executable and its libraries, then exercises the actual program. The Linux jobs use a virtual display for the graphical checks. The local measurements above used the shared desktop. The Windows job builds a per-user installer, installs it into a fresh directory and executes the installed self-test. These checks give evidence for the tested configurations, with no guarantee about every possible distribution or graphics environment.

The model library offers verification without downloading anything. When a download is requested it streams into a temporary file, enforces the declared byte count and compares SHA-256 before making the file available at the final name. An existing conflicting file is preserved. The same checks support inspection of the original research checkpoints. Using one set of pins across the executable, the standalone downloader and the repository reduces the opportunity for a user to pair an incompatible report with an apparently plausible checkpoint.

<a id="integration"></a>

## 14. Integration, provenance and preservation

### Two clients, one set of boundaries

The original source applications use different envelopes for a scene. NAZA can supply a direct mapping or a saved export with an input object and accompanying text. Roadscanner places the description inside a scene object. The [client adapter](live_client.py) accepts these supported formats, validates the field names and lengths and extracts five observations. An old prompt, the output of a previous model and a timestamp in an export do not become new observations. The classifier should not be able to reproduce a stored answer merely by reading the previous result.

The [NAZA patch](integrations/naza-live.patch) adds an optional entry point that asks for one destination. An alternative mode collects the five fields. This keeps the ordinary menu available and gives an operator a deliberate choice of task. The Roadscanner service can accept a signed destination-only request when the optional destination mode is enabled and all five observations are absent or unknown. A partially described scene continues through the normal validation and review path. Treating an incomplete observation as an invitation to simulate a replacement would erase an important distinction.

The desktop resolves the place locally. Only generic scenario fields reach its own model worker. The patched NAZA client can request the same set as one signed batch by specifying the template digest. It combines the returned scores with its local destination plan. A Roadscanner client submitting a destination directly to a service gives that service the destination. In the packaged configuration that service runs on loopback. A separate private deployment should account for which path it uses before making claims about location privacy.

The integration check uses a pinned NAZA revision with the documented patch and verifies its source digest. For Roadscanner it verifies the matching application and authentication sources, extracts the four client functions for configuration, status, readiness and prediction and runs them in an isolated test harness. This permits an actual signed request through the client logic without starting unrelated database, user-account or billing components. It is a service compatibility check. A deployment of the entire web application would require additional tests of its own user interface and runtime configuration.

### What a signed response means

On loopback, the service uses the existing QRS request and response format. A shared secret authenticates the timestamp, nonce and request body using HMAC with SHA-256. The response binds its body to the same request nonce. The verifier checks a thirty-second clock window. The service keeps a bounded record of recently used nonces for 125 seconds and rejects a duplicate or a full cache. This is a single-process design. A scaled deployment would need consistent replay handling across replicas.

The service exposes simple health and readiness indicators separately from authenticated classification. The full model status check gives the client the expected device, training type and checkpoint fingerprints. A sequence of destination evaluations must remain on a consistent backend. A change of instance, a failed request or a withheld conditional scene prevents completion. Response status also distinguishes review, input problems and temporary unavailability. A consumer should preserve these states when displaying results to a person.

Authenticity of a response means that the expected service supplied those bytes to the holder of the shared secret. It does not verify the truth of any reported condition. Message authentication also leaves the contents visible to anyone with access to an unencrypted link. The recommended remote arrangement uses a private service behind a protected transport such as an SSH tunnel. The optional encrypted bridge uses a separate transport key, expiring encrypted envelopes and independent request identifiers. Both sides enforce a sixty-second envelope lifetime. Deployment instructions and key creation are in [the local setup guide](LOCAL_SETUP.md).

Human review remains part of the output regardless of whether the request originated in the GUI, terminal or scanner. In particular, a bare band extracted by a legacy client loses context about simulation, unsupported evidence and uncertainty. An integration should keep the warning visible near the value. Its failure behavior should be reviewed using incomplete scenes before anyone connects it to a broader workflow. Nothing in this project authorizes vehicle control.

### End-to-end observations

The [H200 service test](results/live-h200.json) sent four cases in each client format over three sequential rounds. The cases represented ordinary Low, Medium and High examples and an incomplete scene. All 24 checks used the same verified model instance. The median model duration was 40.71 milliseconds, with a 95th percentile of 50.29 milliseconds. Median round-trip duration was 100.78 milliseconds and its 95th percentile was 122.49 milliseconds. The observed maximum round trip was 129.34 milliseconds. Those times include the particular network path used for the experiment.

The [v1 portable service check](results/portable-smoke.json) repeated the eight cases twice on a local CPU. Median model time was 0.46 milliseconds and median round-trip time was 10.16 milliseconds. The complete ranges were 0.41 to 2.18 milliseconds for the model and 6.80 to 12.21 milliseconds end to end. The CPU backend uses the lexical network and the test is over loopback. Comparing these times as an acceleration factor for an identical computation would be misleading. The service, model size and transport all differ. The checks establish that both paths can support a small interactive example under their tested conditions.

The tests were sequential and used a small vocabulary. They do not estimate throughput under concurrent use, reliability over a long-running deployment or the tail of a public network latency distribution. The service serializes model work behind a bounded gate. A busy service can return an error. A realistic load study would record how often that happens, identify the number of simultaneous users and keep model initialization separate from steady-state request timing.

### Reconstructing the original host's project

A model checkpoint alone would omit much of the historical experiment. The H200 contained distinct training and deployed sources, a run log, sample responses, reports, the original vision and decision checkpoints, a large base and files used for the deployment. The project inventory records byte counts and SHA-256 for thirty files totaling 7,236,605,789 bytes. The repository also keeps interpreter and environment details, the service unit and replay instructions. It excludes machine credentials, service keys, cloud credentials, operating-system files, installed dependency payloads and bytecode caches.

The [backup release](https://github.com/ornab74/decisions_for_decisions/releases/tag/h200-backup-v1) contains the inventory and run archive, the trained H200 decision checkpoint, the separate license materials and eight numbered ZIP parts of the base. Reassembling those parts yields 7,160,799,872 bytes. The expected SHA-256 is `3bfdde943555c78294626a6ccd40184162d066d39774bd2c98dae24943d32cc3`. The packed base is also available through the original model distributor. Either route must produce exactly the same bytes. The research loader expects this particular GGJT version and tensor layout.

The [restore script](scripts/restore_h200.py) verifies the pinned archive and inventory, restricts archive members to expected safe relative files, verifies the independent checkpoint copies and checks all thirty restored files. The [verification record](backup/verification.json) documents a successful restoration from a fresh checkout and a separate pass over the eight original release payloads. Verification preceded removal of the one training Droplet. The software does not presume the historical GPU endpoint is still running. A fresh deployment requires new service keys and an explicitly configured endpoint.

Preserving original state and reproducing an optimizer trajectory are distinct tasks. A fresh fit can differ because of numerical libraries, GPU reductions or changed hardware. Keeping the exact fitted state permits inference and later analysis even if a repeat fit differs slightly. The best first test of a restoration is therefore to verify the stored files and replay known examples. A controlled new training experiment belongs in a new directory with its own model identity, seeds, logs and evaluation plan.

<a id="conclusions"></a>

## 15. Interpretation, limitations and useful next experiments

### What was learned from the system as a whole?

The most informative comparison in this project is between two tasks using the same trained scene scores. When supplied with a supported description of a simulated environment, the H200 model recovers the underlying rules with high accuracy. When supplied with only a destination, it first needs a distribution over possible environments. A serious error in that distribution can dominate the final decision. The Finnish snapshot makes the difference visible. High conditional accuracy and poor destination agreement coexist because the information reaching the two tasks differs.

The field-separated representation is a useful design result. Reusing the pretrained model to encode bounded observation phrases, subtracting field-specific unknown references and then learning interactions retained much of the semantic structure under rewording. The dense projection made a distinct adaptation possible within a short training run. The selector learned a large reduction in reliance on lexical matches as wording changed. Yet the most accurate expert in the two wording comparisons was the separate-fields branch itself. The observed numbers favor running that simpler decision route as a serious comparator in any future study.

The earlier portable table exposed a precise boundary between a conditional question and the variable distribution over questions. It reduced repeated large-model work but only covered a finite list of previously scored scenarios. Version 2 evaluates the conditional questions again on every call. This permits direct inspection of the entire decision pipeline and the same classifier for user-entered scenes. A new scenario design would still need validation.

There is also a result about the value of distance. Global attention on a two-frame raster helped when the older location existed elsewhere in the input. It had no such advantage when the older frame was missing. Long edges in the destination graph produced visibly different spatial weights with only small changes to final band shares. In the field sample every categorical comparison with the adjacent graph was tied. The three findings are consistent with a simple principle. An additional computational path is useful when there is relevant information at the other end and the downstream calculation is sensitive to that information.

### Which claims remain unsupported?

A dense update can change a larger set of matrix directions than a particular low-rank update. This fact does not decide which method performs better on a finite training set. A controlled comparison would match the base, input access, data partitions, optimizer budget, evaluation suite and selected resource constraint. A comparison at equal trainable parameter count asks a different question from one at equal wall time. This release contains no matched comparison against LoRA and no head-to-head test against the external decision systems listed below.

The seed experiment measures variation under an explicit generator and a particular fitting strategy. The near equality of fixed and mixed seeds offers no evidence that additional local timing variation improves remote observation. The simulator receives a place, a clock, public geographic data, fixed model parameters and optionally weather information. It never observes a person's current location. A person can remain at home, take a ferry or travel along a different road without changing any of those inputs. A physically meaningful claim about a private journey would need a measurement that distinguishes those cases.

A statement about a hidden future also needs a proposed mechanism and a test that could contradict it. The fictional branches in the project make the extra assumption visible. They cannot validate it. The prospective study tests a narrower proposition about prediction from available features. Its negative result should remain attached to this release even if a later system performs better. Preserving failures allows future researchers to check whether a reported improvement comes from new observations, a different prior, a change in the outcome definition or the removal of inconvenient examples.

### A stronger evaluation for another version

A next study could first specify an observable target such as whether a designated pavement sensor reports frost, snow or ice within a fixed future window. The prediction time, maximum measurement age, allowed information sources, treatment of sensor faults and geographical assignment rule should be fixed before examining held-out outcomes. Each station and time would then have one reference with a narrow interpretation. A separate study would be required for congestion, road closures, pedestrian conflict or a journey-level incident.

The most useful baseline would likely depend on the available history. With no recent observation, compare seasonal frequencies by region and time with a simple constant prediction. With a recent reading, include persistence of the last valid value and a small weather regression. Evaluate every method under the same data availability rules. Report how many stations lack a usable observation at decision time. A method that requires a nearby airport should be compared on the exact covered subset and charged for its lack of coverage elsewhere.

To avoid exploiting shared weather systems, split locations by region and times by substantial contiguous periods. Hold out full seasons or storm events where possible. Predefine a score for High misses and a cost for excess alerts. Measure calibration by location, season and report age. Report how often the service abstains, the reasons for abstention and what happens to the rate of severe misses as coverage changes. Include uncertainty intervals based on geographic and temporal blocks aligned with the expected dependence structure.

The destination-only interface could remain simple even if the internal evidence improves. A user would still enter a destination and the software could, with explicit configuration, consult current public observations. It would need to show the time, distance, coverage and reliability of those observations and identify which conditions remain unknown. A real route-specific estimate would also require a defined path and travel time. Collecting such information can introduce privacy obligations. An offline simulator should remain available for people who prefer to supply no additional information.

### A stopping rule for this release

This report preserves the Seattle version without changing the thresholds in response to the winter observations. Choosing a new threshold that improved the 411 outcomes would turn those observations into development data. A claim of improvement would then require another untouched evaluation. The frozen files, compatibility checks, public prediction record, negative results and reproducible desktop together provide a reference for that future work.

The practical conclusion is that the application is a workbench for structured decisions and simulation. It can show what a model does with stated observations, compare alternative assumptions and illustrate the effect of removing information. It cannot tell a driver which unobserved road is safe. A useful experiment ends with that distinction intact.

<a id="ledger"></a>

## Reproduction ledger and references

### A reading path for checking the claims

Begin with the saved outputs if the question is whether a number in the report is accurate. Begin with the implementation if the question is whether the number answers the intended research question. For example, the queue experiment's risk comparison is straightforward to reproduce from conditional simulator targets, but interpreting that score as a forecast from a destination would change the task. Each row below pairs a result with the method used to obtain it.

| Claim or artifact | Implementation | Evidence |
|---|---|---|
| Simulation screening and partitions | [Generator](simulate.py), [screen](screen.py), [packaging](pack_data.py) | [Manifest](results/manifest.json), [YES and NO ledger](results/votes.md), [approved rows](results/approved.zip) |
| Dense projection and context features | [Llama reader](llama.py), [training](road.py) | [H200 report](h200/report.json), [sample outputs](h200/predictions.txt) |
| Experts and routing | [Selector and heads](selector.py), [vocabulary policy](scene_policy.py) | [Earlier run](results/first-run.json), [CPU report](cpu/report.json), [comparisons](RESULTS.md) |
| Traffic model and seed control | [Generator and fit](train_flow.py), [NumPy inference](flow_model.py) | [Traffic report](flow/report.json), [traffic notes](flow/README.md) |
| Destination calculation | [Spatial model](lattice.py), [place matching](places.py), [integration](destination.py) | [Seattle table](results/seattle.json), [sensitivity](results/sensitivity.json) |
| Two-frame motion | [Raster networks](vision.py), [counterfactual](counterfactual.py) | [Vision results](h200/vision.json), [hidden branch](results/fork.json) |
| Prospective comparison | [Analysis plan](results/FIELD_PROTOCOL.md), [field evaluator](field_test.py) | [Forecasts](results/field-forecasts.json.gz), [observations](results/field-observations.json.gz), [scores](results/field-scores.json) |
| Independent field replay | [Replay script](replay_field.py), [weather reader](metar.py) | [Pre-lock aviation file](results/field-airports.csv.gz), [replay check](results/field-replay.json) |
| Offline fidelity and resources | [Numerical comparison](check_parity.py), [Linux profiler](scripts/measure_linux.py) | [Parity report](results/parity.json), [resource measurements](REQUIREMENTS.md) |
| Scanner service | [Server](inference_service.py), [client](live_client.py), [integration test](check_integrations.py) | [H200 run](results/live-h200.json), [portable service](results/portable-smoke.json) |
| Preservation | [Inventory](backup/h200-inventory.json), [restore](scripts/restore_h200.py) | [Verification](backup/verification.json), [archive guide](backup/README.md) |

### Reproduce with the smallest necessary environment

In v2 the executable’s `self-test` runs all four example scenes through the full Llama model. A separate `package-test` verifies the packaged resources without running Llama. To repeat the CPU comparison, use the [source environment](LOCAL_SETUP.md) with the inference weights installed. The comparison script reads the H200 record only after it has finished three new batches. The field analysis commands below use the retained historical observations and forecasts.

```bash
python weights.py release --check
python app.py self-test
python scripts/check_local.py --device cpu
python scripts/index_places.py
python field_test.py score results/field-forecasts.json.gz results/field-observations.json.gz
python replay_field.py
python audit_destination.py
```

The field scoring command reads the original forecasts and measurements and reapplies all eligibility rules. It never fetches fresh outcomes. The independent replay rebuilds the station predictions from the original table, station coordinates, clock and archived weather file. On the recorded CPU run it matched all 2,788 three-band distributions across 529 sites, including the secondary branches where coverage was available. The complete score file also reproduced. Comparing a future live feed to these historical forecasts would describe a different experiment.

With the PyTorch environment in place, the following checks access the saved project checkpoints. They require neither the full Llama base nor an accelerator. The parity script runs thousands of individual predictions and can take appreciably longer than the small startup check.

```bash
python verify.py cpu h200
python check_parity.py
python counterfactual.py h200
python -m unittest -q
```

For an independent training experiment, choose unused output directories. These commands are optional and should remain separate from restoration or ordinary inference. The queue replay uses the five saved model seeds and regenerates the fixed control and queue contexts. The last command requires an existing compatible CUDA machine and the separately licensed Llama base. It does not create any cloud infrastructure.

```bash
python road.py train runs/lexical-reproduction --epochs 12
python train_flow.py runs/traffic-reproduction --replay flow/report.json
bash train_h200.sh runs/scene-reproduction
```

The exact deployed and training source trees from the original run are in the [H200 archive](backup/README.md). That archive is the appropriate starting point for historical reconstruction. The current source tree includes later desktop, scanner, evaluation and distribution changes. Record a new environment, device, software versions, seed stream, output hashes and measurement plan for any repeat experiment.

### Checkpoint identifiers

Use the manifests for automated checks. These long identifiers are included for readers comparing independent copies. The digest of the export container covers the CPU and vision arrays plus the held-out motion examples. Its digest naturally differs from the original PyTorch file digests.

| File | Bytes | SHA-256 |
|---|---:|---|
| `llama.bin` | 7,160,799,872 | `3bfdde943555c78294626a6ccd40184162d066d39774bd2c98dae24943d32cc3` |
| `h200/model.pt` | 75,367,623 | `814bcef3e5cd26a6b3ced7c123f53dec4255ef120fd3c6d262eaefb423b7ced7` |
| `cpu/model.pt` | 1,655,116 | `35004743025c7505b7b437969c71c41c65f7438baae5b139b3f74c6380b22ccc` |
| `h200/vision.pt` | 115,077 | `d478b69e24deb1bd074711c0baa8c7e9649359ef35e43b3e96a0691a2304be7c` |
| `flow/weights.npz` | 42,402 | `72c80cb9522ed82ed1a7e973640ae8ee9eefdac1d17af2807db18d616fcc444d` |
| `portable/weights.npz` | 1,770,960 | `f4ed0f9b67851d2e74403512bc38c81c67efe0eb397b54638d13ad37aecd8b98` |
| `results/seattle.json` | 6,838 | `174b32db28ee7e4a7ba21f765a75c29d15a471892099953ba48b97e1954b8523` |

The [release file checks](SHA256SUMS) also cover the reports, city files and approved archive. The [base manifest](SHA256SUMS.base) covers the large original binary. A digest only identifies a byte sequence relative to a trusted reference. It cannot establish accuracy, licensing rights, the physical validity of an observation or the absence of bias. Obtain the reference from a source whose identity you can verify.

### Research context

1. Touvron and colleagues, 2023, [Llama 2 — Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288). The underlying pretrained model family. The released project trains a specialized decision component using a particular quantized distribution.
2. Vaswani and colleagues, 2017, [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Background for the attention operations used by the pretrained backbone and smaller readers.
3. Hu and colleagues, 2021, [LoRA — Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). The low-rank approach discussed in the architectural comparison. The present release does not include a matched LoRA experiment.
4. Guo, Pleiss, Sun and Weinberger, 2017, [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599). Background for post-training temperature scaling and the interpretation of calibration error.
5. Lakshminarayanan, Pritzel and Blundell, 2017, [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474). Background for studying variation across multiple fitted networks.
6. Rubin, 1981, [The Bayesian Bootstrap](https://doi.org/10.1214/aos/1176345338). Background for normalized random weights over training observations.
7. Farhi and Gutmann, 1998, [Quantum Computation and Decision Trees](https://arxiv.org/abs/quant-ph/9706062). Background for continuous-time unitary evolution on graphs. The road topology, potential and feature mapping here are independent design choices.
8. Brier, 1950, [Verification of Forecasts Expressed in Terms of Probability](https://doi.org/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2). Background for scoring a probability vector against a realized category.

### Software, data and licensing

The local model workflow takes inspiration from [Humoid GUI](https://github.com/graylan0/humoid-gui). The source interfaces are the pinned [NAZA application](https://github.com/ornab74/NAZA/blob/65914e1a5f950f8a6b43811bfd54c792ce8c4cd1/main.py) and [Roadscanner client](https://github.com/ornab74/roadscanner/blob/5a56c1748801ff83032a2de86e46fae31469d80d/main.py). Related structured-decision designs include [NAZA JEB](https://github.com/ornab74/naza-jev-research/blob/99e4fec58c064797eec356a7d1d6d70d1b01d5a0/naza_jev/local.py), [TypeSafe Jev](https://docs.typesafe.ai/introduction.md) and [Cloudflare Clef](https://huggingface.co/Cloudflare/clef-flash). These references describe design context. None endorses the reported results.

The base is [TheBloke's Llama 2 7B Chat GGML distribution](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML), specifically the [GGMLv3 Q8_0 binary](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/resolve/main/llama-2-7b-chat.ggmlv3.q8_0.bin). Llama 2 is licensed under the LLAMA 2 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved. Read the [license](h200/LICENSE), [notice](h200/Notice) and [acceptable use policy](h200/USE_POLICY.md) before using the Llama materials, including the derived H200 checkpoint. The project's own source is covered by [GPLv3](LICENSE). Third-party packages have their own notices in the application bundle.

Location data comes from [GeoNames](https://www.geonames.org/) through [geonamescache 3.0.1](https://pypi.org/project/geonamescache/3.0.1/). The [modified city extract](assets/README.md) retains the fields needed for local matching. The station registry, sensor definitions and observation values come from [Fintraffic's Digitraffic road traffic service](https://www.digitraffic.fi/en/road-traffic/). These data are used under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The extraction, matching, grouping into three reference bands and interpretation are the work of this project. The optional aviation reports come from the [NOAA Aviation Weather Center METAR cache](https://aviationweather.gov/data/cache/metars.cache.csv.gz). The retained snapshot serves only to reproduce the historical experiment.

[Return to the downloads](#road-review) · [Research contents](#paper) · [Hardware requirements](REQUIREMENTS.md) · [Local setup](LOCAL_SETUP.md)
