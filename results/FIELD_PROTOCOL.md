# Destination prediction test

## What is being tested

Can a destination-only prediction, a five-member vote, or the long-range links in the simulation tell us which public road sensors will soon report a worse surface? This is a **proxy** study. The released destination band combines traffic and pavement. A sensor measures pavement on a particular lane. No sensor here observes a driver's position, complete route, collision probability or every hazard.

Predictions must be recorded before obtaining the bulk sensor values. This file is the analysis plan for the first snapshot. Only the public station registry and the sensor definitions are consulted to define the reference. No surface readings or ground-truth traffic enter the classifier. No new training is performed for this test.

## Population and timing

Include every Finnish weather station marked `GATHERING` when the registry is read. One prediction per station. Use six-decimal latitude and longitude as the only destination input, with the same UTC query time for all stations. The coordinate path uses the released approximate solar clock and the default population prior. Send the 28 common hypothetical scenes to one verified model instance. The per-station mixtures reuse those answers exactly. The model has no information about the station IDs.

Freeze the table and its SHA-256 before requesting readings. Use the first valid bulk response fetched approximately 10 to 20 minutes after locking the table, before 25 minutes elapse. Do not select among snapshots by score. Include only `KELI_1`, sensor 27, with a valid observation strictly after the lock and no later than the earlier of the download time and the 25-minute cutoff. Exclude missing, invalid, ambiguous, stale, future and fault readings and report counts. No imputation or outcome-based filtering.

| Derived surface band | Digitraffic codes |
|---|---|
| Low | 1 dry |
| Medium | 2 moist, 3 wet, 4 wet and salty, 8 probably moist and salty, 9 slushy |
| High | 5 frost, 6 snow, 7 ice |

These bins are a research choice. Fintraffic supplies the codes and does not endorse these bands. More ice should make a surface more concerning. Slush is assigned Medium to align with the simulator's partly slushy template.

## Comparisons

Use the released upper median for all ordinal predictions. The primary comparison is mean absolute error in bands for **destination minus local-only**, with negative differences favouring the long-range model. Show a paired 95% percentile interval from 2,000 bootstrap replicates resampling 1° latitude by 2° longitude blocks, seed 214365. The claim of improvement needs the upper endpoint below zero. Treat fewer than 10 blocks as descriptive. This one study cannot establish transfer to other times or countries.

Report accuracy, recall by observed band, predicted counts, confusion matrix, ordinal error and multiclass Brier score. Compare always Medium and a forecast made by pooling prediction probabilities over the registered sites before outcomes. Compare mean accuracy and error among unanimous and split votes. If either group is empty, the difference is unknown. Report the share of unanimous misses. A unanimous vote is a statement about correlated models, never five independent road measurements.

Secondary analyses use the separate conditions head, local-only conditions, and optionally a recent pre-lock airport weather snapshot for stations within its coverage. Compare the same eligible rows for weather, with no weather information entering the primary branch. These are exploratory comparisons. The impossible oracle is the counterfactual that reads the true code without a signal. It would achieve perfect agreement by definition and is excluded from empirical comparisons.

## Sources and provenance

[Fintraffic / Digitraffic](https://www.digitraffic.fi/en/road-traffic/) road weather registry, sensor definitions and observations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files here are modified extracts, regrouped and matched by station ID. [NOAA Aviation Weather Center](https://aviationweather.gov/data/cache/metars.cache.csv.gz) supplies optional global airport data. Source records are IMPORTED, model scenes are SIMULATED and all bands and comparisons are DERIVED. No authentication of physical sensor quality is implied by HTTPS or file checksums. No driver data is collected.
