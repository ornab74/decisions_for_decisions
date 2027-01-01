# Destination traffic ensemble

The five 6 → 48 → 32 → 4 neural networks in `weights.npz` are additional **CPU-trained** weights for the destination simulator. They estimate a distribution over ordinary urban flow, congestion, a free highway approach and an obstruction. The six inputs are simulated urban density, peak timing, night phase, radial distance, weather severity and approach occupancy. These features do not identify a person or measure a vehicle. The H200 checkpoint is unchanged.

Each of 16,384 training contexts contains 48 rollouts of a six-step queue with stochastic arrivals, discharge, road type and blockage. Development, test and shifted test contexts use disjoint seeds. Every generated context is screened for finite inputs, bounds, valid outcome shares and duplicates. The code rejects a run with a failed check. The report names the distributions and seeds. These are simulation assumptions.

On the 4,096 held-out contexts with 192 rollouts each, the ensemble estimated the simulator's flow class correctly in 58.51% of rollouts. The previous heuristic scored 53.91%. Mapping flow to the simulator's risk rules with the weather archetype given yielded 87.25% and 84.76% respectively. On the stress split that risk comparison was 85.67% and 85.10%. The stress simulator raises arrival rates by 14%, reduces discharge capacity by 10% and increases obstruction incidence by 70%. None of these tests assesses live driving accuracy or location sensing.

The five fits use different initializations, minibatch orders and exponential bootstrap weights. A local training run mixes OS random bytes, CPU loop and memory-copy timings and simulated circuit samples. Only seeds and summary counts are recorded. Hardware timing variability does not enter inference. The fixed-seed control performed essentially as well. Shannon entropy of simulated draws is a distribution property and gives no estimate of hardware entropy.

See [report.json](report.json) for all comparisons. The model is trained with [train_flow.py](../train_flow.py), consumed with [flow_model.py](../flow_model.py) and released under the repository license.
