# Tehran Metro Emergency Logistics

An optimization and simulation framework for emergency medical supply distribution through Tehran's metro network under earthquake-induced disruptions.

How could Tehran's metro support hospital supply deliveries after an earthquake? This research project examines two linked decisions: which hospitals to serve under a simulated earthquake, and how to route supplies through metro hubs when one hub becomes unavailable.

**Explore the project** · [Earthquake notebook](simulator/Earthquake.ipynb) · [Scenario results](simulator/outputs/summary.csv) · [Hub outage results](results/L3_replacements.csv) · [راهنمای فارسی شبیه‌ساز](simulator/README.md) · [راهنمای مدل](model/README_MODEL.md)

> Academic scenarios only. The data and assumptions do not establish the safety or availability of hospitals, stations, tunnels or roads. The project is unsuitable for live emergency dispatch or patient transfer.

## Run the interactive maps

Download the repository using **Code → Download ZIP**, extract it and open one of these files locally in a modern browser. GitHub's file viewer displays HTML source. The interfaces are in Persian.

| File | Purpose |
| --- | --- |
| [simulator/index.html](simulator/index.html) | Start here. Change earthquake magnitude, depth and location, then inspect selected hospitals, routes and unmet demand over 12 hours. |
| [maps/metro/index.html](maps/metro/index.html) | Standalone offline metro map |
| [maps/tehran_metro_with_north_fault.html](maps/tehran_metro_with_north_fault.html) | Earlier map with the North Tehran Fault overlay |

## 1. Earthquake scenarios

The simulator evaluates nine presets under two demand layouts. In the first tab, selected destinations must be at least 10 km apart. The two older tabs retain their original assumptions.

In scenario S1 (magnitude 6.5, depth 12 km), changing the spatial distribution of 294 kits of demand increases the share of the fault trace covered while increasing the remaining shortage.

| Demand layout | Destinations | Fault length covered | Unmet kits after 12 h |
| --- | ---: | ---: | ---: |
| Seven demand points | 3 | 67.4% | 26 |
| Fourteen fault segments | 4 | 79.2% | 63 |

Coverage measures length along the fault, not people served. Compare [summary](simulator/outputs/summary.csv), [allocations](simulator/outputs/allocations.csv) and [time steps](simulator/outputs/timeline.csv) using both scenario and layout.

To rebuild the simulator and regenerate its CSVs, use Python 3.10+ and Node.js 18+ from the repository root. This rewrites the generated files.

```bash
cd simulator
python src/build.py --outputs
```

## 2. Metro hub and fleet optimization

The Python model evaluates candidate hub configurations across four crisis levels, schedules station openings and coordinates rail and last-mile deliveries. The [saved study](results/study_scope.json) includes 23 primary hubs and six auxiliary hubs. The L3 experiments remove one primary hub at a time from handling supplies while allowing trains to pass. Direct shipments remain fixed. This is a separate experiment from the earthquake presets above.

Of 23 [outage cases](results/L3_replacements.csv), 16 activate standby hub S020 and six reallocate deliveries without opening a replacement. S020 itself was already on standby, so its case uses the baseline. This explains the 22 separate [outage folders](results/L3_primary_outages). Solver certificates apply to the individual programs tested. The search does not establish a global optimum across every possible hub configuration.

- [Baseline comparison](results/base_selected.csv) and [opening order](results/base_opening_order.csv)
- [Shared fleet](results/base_shared_fleet) and [dispatch schedule](results/base_shared_fleet/dispatch_plan.csv)
- [Hospital reallocation](results/L3_named_hospital_reallocation.csv) and [alternative plans](results/L3_all_replacement_options.csv)

Start in the repository root with Python 3.10+ in a virtual environment. The full run can take substantial time. The smoke test uses a smaller candidate set and two outages.

```bash
python -m pip install -r requirements.txt
cd model
python run_tehran_model.py --smoke --output ../smoke_results
python run_tehran_model.py --output ../model_results
```

Keep **model/output/** in place. It contains reference inputs. **results/** holds the supplied full run. Regenerated results may vary with solver versions and time limits.

## Data and verification

Run `python verify.py` from the repository root to verify the original project files against the supplied snapshot. This checks file integrity, not model validity.

The [simulator notes](simulator/README.md) document data sources and assumptions, including [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), the [GEM Global Active Faults Database](https://github.com/GEMScienceTools/gem-global-active-faults) and the Akkar, Sandıkkaya & Bommer (2014) ground-motion model. Historical bed counts serve as capacity proxies. See the [model notes](model/README_MODEL.md) for dispatch constraints and solver limits. Third-party materials retain their respective terms.
