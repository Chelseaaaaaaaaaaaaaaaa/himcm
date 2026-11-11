# HiMCM Problem B: revised cooling models

These scripts implement the modelling requirements in the supplied 2026 Problem B PDF. They use one maintained Q2 model and one shared Q3/Q4 physical model. The results are scenario estimates; local weather files and named venues do not establish measured venue performance.

## Run

From the `himcm/versions/2026-11-11` directory, with Python 3.9–3.12:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r model/requirements-revision.txt
.venv/bin/python model/run_revision.py --stage all --refresh-model-csv
.venv/bin/python -m unittest discover -s tests -v
```

The requirements pin the versions used to validate this revision. The full run writes `results/revision/`, regenerates figures in `figures/revision/`, and refreshes the four CSV result aliases in this directory. No network access is needed after installing dependencies. The original four CSVs are preserved in `model/archive/pre_revision/`; they are historical comparisons, not expected answers.

Run a smaller section without refreshing the aliases:

```bash
python model/run_revision.py --stage q1
python model/set_question2a.py
python model/set_2b.py
python model/run_revision.py --stage q3
python model/run_revision.py --stage q4
```

The runner accepts `--out PATH` and `--figures PATH`. The two legacy Q2 scripts accept the same output options and call the maintained Q2 implementation without running on import. `Q4_fixed.ipynb` calls the maintained Q4 implementation; select a kernel with the requirements installed. Package invocation also works: `python -m model.run_revision --stage all` from `himcm/versions/2026-11-11`.

## What the PDF supplies, and what is assumed

The problem supplies A/B/C electrical entries of 0.25/1.2/2.5 and maximum effects of 3/5/8°C. Its `kW/hr` label is dimensionally ambiguous. We interpret those entries as rated **power in kW**, so one hour consumes 0.25/1.2/2.5 kWh per unit. The model never treats them as power ramp rates.

A fan changes perceived comfort; it does not lower dry-bulb air temperature. Its assessed incremental SET relief is capped at 3°C. Both evaporative coolers are limited by the smaller of their stated dry-bulb drop and the available wet-bulb approach at the assumed 75% effectiveness. Humidity rises along an approximately constant-enthalpy supply process; no physically impossible 5/8°C drop is forced in humid weather.

All footprints, local air speeds, supply flows, geometry, openings, shade, crowd profiles, dwell times, interzone exchange, prices, budgets, and planning gates are assumptions. They are not equipment specifications or venue measurements. The 26°C SET comfort target, 0.5°C meaningful-relief threshold and Q4 feasibility/preference settings are illustrative choices, not heat-health limits. See `q2a_assumptions.json`, `q2b_summary.json`, `q3_venue_inputs.csv`, `q4_assumptions.csv`, and `run_manifest.json` in the results directory.

## Requirement-to-code map

| PDF requirement | Implementation | Main outputs in `results/revision/` |
| --- | --- | --- |
| Q1: useful freezer service, beyond electricity | `q1_revision.py` | `q1_freezers.csv`, `q1_metrics.csv`, `q1_evidence.csv` |
| Q2a: compare bus shelter A/B/C across area, climate, beneficiaries | `q2_revision.py`; entrypoint `set_question2a.py` | `q2a_devices.csv`, `q2a_queue_sensitivity.csv` |
| Q2b: revise for a semi-open station | `q2_revision.py`; entrypoint `set_2b.py` | `q2b_summary.csv`, `q2b_zones.csv`, `q2b_convergence.csv`, `q2b_sensitivity.csv`, `q2b_decision_comparison.csv` |
| Q3: two specific venues, climate differences and scaling | `q3.py`, `run_revision.py` | `q3_venues.csv`, `q3_zone_ledger.csv`, `q3_weather_swap.csv`, `q3_scale.csv`, `q3_scale_exchange.csv`, `q3_venue_inputs.csv` |
| Q4: performance, visitor experience, energy and cost | `q4_revision.py`, `Q4_fixed.ipynb` | `q4_policies.csv`, Pareto/energy-cap/coverage/preference/cost comparisons and hot-period replays |
| Q5: evidence for operating guidelines and public communication | runner and Q4 evidence exports | `q5_evidence.csv`, `q4_hot_replay.csv`, matched-schedule requirements and zone gaps |

The code produces evidence for the memorandum, blog and solution; it does not automatically produce the PDF's final 25-page submission or a completed memorandum/blog.

## Accounting and physical interpretation

**Q1.** `safe_product_service(...)` measures verified product mass-hours at or below an explicitly supplied product-temperature target, divided by matched, whole-system metered kWh. Missing service observations receive no lower-bound credit; missing electricity or observation gaps make the ratio unavailable. Interval maxima above the target do not identify the duration of an excursion. The supplied food studies, loading trials and equipment ratings are independent datasets and are never joined into fictitious product performance. The two matched freezer ratings support only a display-area electricity-intensity proxy. No product-service efficiency or refrigeration COP is inferred from those ratings.

**Useful human cooling.** For each group, useful relief is

```text
max(0, min(SET_without - SET_with, SET_without - target_SET))
G = sum(people * duration_hours * useful_relief)
E = sum(units_on * rated_power_kW * duration_hours)
```

The numerator is in person·°C·h. It counts visitors, exposure duration, delivered comfort and remaining need, without rewarding cooling below the selected target. Covered and uncovered groups are evaluated separately. Experienced SET, residual discomfort and target attainment use the same capped fan effect; raw comfort-model predictions are retained as diagnostics. Harmful changes are not subtracted from useful G, so actual residual discomfort and the fraction of visitor time made worse are reported separately and constrain Q4 decisions.

**Q2a.** A 30 m² open shelter uses local treatment footprints and three temperature/occupancy periods. Relative humidity of 35/55/75% and concentrated/uniform/deviated queues expose climate and beneficiary assumptions. Nominal treatment area cannot create additional people or exceed the shelter area.

**Q2b.** Three connected station zones add thermal and moisture storage, continuous carryover, outdoor and interzone exchange, passenger sensible/moisture loads, and device supply/exhaust. Dynamic runs include the state after shutoff separately from benefits while running; full active electricity is counted once. A 10/5/2.5-second refinement study checks convergence, and steady-state results show why a static shelter approximation can miss persistence and uneven delivery. Q2 supply assumptions are in kg/s, while Q3 supply assumptions are in m³/s; the scenarios are not calibrated equivalents. Modeled evaporated water is distinct from unknown purchased makeup water, which can include bleed and drift.

**Q3.** The case studies are Umm Al Emarat Amphitheatre in Abu Dhabi and Government Center Station in Miami. Geometry, shading, occupancy and device deployments are illustrative representations of those venues. `data/nasa_power_clean_hourly.csv` supplies regional hourly weather proxies; collection coordinates/query metadata and venue-level validation are unavailable. Weather swaps retain the donor's local solar clock while holding venue geometry and demand fixed. Scaling distinguishes demand growth alone, larger venues with fixed equipment, and equipment growing with area; both linear and perimeter-like opening growth are tested.

Q3/Q4 solve coupled linear heat and humidity-ratio balances by matrix exponential with exact interval means. Tests verify sensible/moisture conservation and interval splitting. Passenger moisture defaults to 0.00002 kg/s/person and is configurable per venue. Outdoor supply displaces equal mixed-zone exhaust. Device electrical power is a resource input, not a cooling-capacity heat sink. Shortwave exposure changes an assumed radiant environment; no separately calibrated solar heat deposited into the zone air is included. Fan motor heat, condensation, local jets, detailed radiation and pedestrian movement are not resolved. Supersaturated states are flagged rather than silently clipped into valid comfort.

The transport solution is exact for piecewise-constant forcing, but SET evaluated at interval-mean air/humidity/occupancy is an **hourly approximation**. It does not resolve short exposure peaks or prove equivalent transient comfort.

**Comparison support and missing comfort.** SET validity is checked against the installed comfort model's applicability limits. Comparisons use identical ordered venue/time/zone rows where all compared alternatives are valid. Unknown visitor time is exported and never relabelled comfortable. Two energy ratios have different purposes:

- `efficiency_person_c_h_per_kwh`: useful service divided by electricity on the common evaluable rows; compare like conditions.
- `full_period_energy_efficiency_person_c_h_per_kwh`: the known useful-service numerator divided by **all** scheduled electricity, including excluded comfort hours. With unknown service, this is a lower bound on positive useful service per scheduled kWh, not a complete full-season comfort estimate.

Off/no-power cases have undefined efficiency, represented by an empty CSV field, rather than infinity. Person·°C·h/kWh is a service-efficiency measure; it is not a thermodynamic COP or a measured fraction of energy lost outdoors.

**Q4.** Discrete deployments and control schedules are compared under explicit budget, seasonal energy and visitor-experience assumptions. Pareto comparison includes useful service, visitor target attainment, relief coverage, energy and cost. A normalized balanced score selects a candidate from feasible alternatives; preference and cost sensitivities show how that choice changes. Unachievable planning constraints remain infeasible instead of being replaced by a hidden fallback. Costs include capital, seasonal maintenance, electricity and modeled evaporated water, without claiming lifecycle cost or complete water procurement cost.

The busy schedule is learned from June–July occupancy and frozen before August replay. Hot-window comparisons include changed arrival timing/dwell and a +2°C fixed-humidity-ratio stress scenario. These are scenario checks, not independent predictive validation; whole-season policy selection can use August. A modeled comfort target is not a safety threshold. Q5 evidence records the need for operator-approved protection criteria, local readings and an operating procedure; the code does not certify any policy as safe in extreme heat.

## Generated CSV aliases

`--stage all --refresh-model-csv` refreshes:

| File in `model/` | Contents |
| --- | --- |
| `all_candidates.csv` | Current `q4_policies.csv`, with feasibility, Pareto and recommendation flags |
| `pareto_policies.csv` | Feasible nondominated policies from that same run |
| `epsilon_energy_sweep.csv` | Current energy-cap sweep, retaining the `epsilon_energy_kwh` alias |
| `sensitivity_results.csv` | Economic, preference, hot-weather and station-physics sensitivities, identified by `analysis_type` and `source_table` |

The sensitivity schemas differ by experiment; blank fields mean a metric does not apply to that experiment. They do not imply every perturbation reoptimizes every deployment. `baseline_reconciliation.csv` describes differences from the archived CSV; differences are expected after correcting the model. `q3_q4_reconciliation.csv` checks that the same original deployments give identical shared-model zone ledgers in both analyses. `run_manifest.json` records runtime versions and input/code/result hashes for reproduction.

## Verification

The unittest suite checks analytical closed-zone heat/moisture accumulation, interzone conservation, consistent interval splitting, wet-bulb/enthalpy limits, fan benefit/residual accounting, unknown-domain handling, matched resource ledgers, Q1 interval/meter gaps, and Q4 feasibility/Pareto/preferences. The complete runner also checks Q2 time-step convergence, Q3/Q4 row-level reconciliation and monotone energy-cap service. Generated plots are visually inspected after the complete run. These are numerical and internal consistency checks, not field validation.

## Competition figure exports

All plotting entrypoints use `figure_style.py` for consistent typography, colours, panel letters and line/marker conventions. Each canonical chart has a 450-dpi PNG and a vector SVG. Four additional sensitivity charts and current copies of the older filenames are included in a full run.

To redraw all 12 charts from existing results without changing numerical tables:

```bash
python model/refresh_figures.py
```

See `figures/README.md` for the figure catalogue, older filename mapping and paper-placement guidance. `figures/revision/figure_manifest.json` links exports to source tables and verifies unchanged numerical CSVs during a figure-only refresh.
