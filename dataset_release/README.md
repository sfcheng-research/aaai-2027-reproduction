# Synthetic instances

No carrier records, contract rates or booking data are needed. Each simulated forwarder owns a dictionary of shipment volumes and a dictionary of container services by lane. Every service has a price and a quantity. Container capacity is 30 cubic metres. Agent IDs and the order arrays use zero-based indices. [Canonical settings](cases.json) · [Complete Fragmented instance, seed 42](fragmented_seed42.json)

| Study | Instance construction |
|---|---|
| Market structure and capped Shapley | Concentrated, Fragmented and Homogeneous, 30 forwarders and seeds 42–51 per market |
| Matched Table 1 | First ten qualifying cases per structure. The manifest includes screened ranges, observed failed seeds and the ten retained seeds in each structure |
| Arrival order | One realistic seed-42 market. The manifest contains the actual large-first, small-first and 20 random permutations |
| Sparse and wide scaling | Scenario family, size, lane cap, seeds and order IDs in the manifest. A random scaling order uses the scenario seed |
| Exact packing and allocation certification | The older packing-gap study has its own sampling plan. The later allocation certificates cover ten Concentrated and ten Fragmented cases at 30 agents, over all arrivals |

Generate all requests and services for a specific case:

~~~bash
python -m src.instances B_fragmented --n 30 --seed 42
python -m src.instances realistic --n 30 --seed 42 --order random_01
python -m src.instances sparse --n 300 --seed 42 --lane-cap 28 --order random
~~~

The files go under `generated/instances/` unless `--out` is supplied. Exporting an instance does not allocate the exponential packing tables. The six-agent illustration in Figure 1 has its own explicit, fixed graph. [Generators](../src/scenarios/) · [Figure 1](../src/plots/schematic.py)
