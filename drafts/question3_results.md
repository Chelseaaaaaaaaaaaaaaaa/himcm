# Question 3: contrasting venue scenarios

These are proposed deployments in explicitly assumed study areas at real named venues. Weather is a regional NASA proxy; dimensions, arrivals, dwell and device placement are not field measurements.

| Contrast | Umm Al Emarat Park Amphitheatre, Abu Dhabi | Government Center Metrorail Station, Miami |
|---|---|---|
| Climate inputs | Abu Dhabi hourly temperature/humidity/wind/solar | Miami hourly temperature/humidity/wind/solar |
| Mean regional weather during local schedule | 34.62°C, RH 59.40% | 29.37°C, RH 75.92% |
| Space type | Open-air event audience/queue/perimeter | Assumed semi-open roofed waiting area |
| Study area / zones | 600 m² / 3 | 360 m² / 4 |
| Zone layout | audience: 360 m²; queue: 140 m²; perimeter: 100 m² | central_waiting: 160 m²; boarding_edge: 80 m²; entrance: 80 m²; exit_concourse: 40 m² |
| Effective opening area | 340 m² | 66 m² |
| Mean dwell | 60 minutes | 8 minutes |
| Assumed arrivals/day | 620 | 11250 |
| Peak arrival rate | 180 people/hour | 1500 people/hour |
| Mean / maximum simultaneous occupants during evaluation | 85.23 / 143.91 | 88.08 / 191.11 |
| Evaluated local hours | 16:00-23:00 | 06:00-23:00 |
| Spatial crowd distribution | audience 40%–80%; queue 10%–45%; perimeter 10%–15% | central_waiting 45%–55%; boarding_edge 20%–25%; entrance 12%–20%; exit_concourse 8%–15% |
| Cooling alternatives | A: 12 units; B: 7 units; C: 4 units | A: 10 units; B: 5 units; C: 3 units |

Weather summaries come from the regional proxy data; concurrent occupants are model outputs. Geometry, schedules, crowd inputs and deployments are scenario assumptions. Outdoor mixing height is a control volume; effective opening area is not a measured facade-opening ratio. Roof fraction also represents hypothetical shade cover in the outdoor study area.

## How every difference enters the calculation

Arrivals and dwell determine transient occupancy through dN/dt = lambda - N/tau. Exact hourly mean occupancy drives heat gains and passenger-hour service. Time-varying zone shares determine crowd concentration. Roof fraction and solar forcing prescribe an equivalent radiant field. Effective openings and wind determine outdoor exchange; interzone flows couple temperature and humidity. Device type/count/placement set electrical draw, treated supply and local jet coverage. SET is then evaluated for jet and nonjet groups in every zone.

Temperature and humidity histories run through all 24 hours, including closed periods. Piecewise-constant heat/moisture states use exact matrix-exponential means; nonlinear SET and crowd/temperature correlation are approximated at hourly mean conditions.

## Main numerical results

| Venue | System | Valid / scheduled h | Service (person·°C·h) | Comparable kWh | Full-schedule kWh | Efficiency | Mean actual SET |
|---|---|---:|---:|---:|---:|---:|---:|
| abu_dhabi_amphitheatre | A | 564/644 | 17574.32 | 1692.00 | 1932.00 | 10.39 | 32.57 |
| abu_dhabi_amphitheatre | B | 564/644 | 12640.65 | 4737.60 | 5409.60 | 2.67 | 32.67 |
| abu_dhabi_amphitheatre | C | 564/644 | 13982.96 | 5640.00 | 6440.00 | 2.48 | 32.64 |
| miami_station | A | 1564/1564 | 117932.77 | 3910.00 | 3910.00 | 30.16 | 28.77 |
| miami_station | B | 1564/1564 | 98814.40 | 9384.00 | 9384.00 | 10.53 | 28.99 |
| miami_station | C | 1564/1564 | 129660.88 | 11730.00 | 11730.00 | 11.05 | 28.76 |

Efficiency units are person·°C·h/kWh. High efficiency is not proof of adequate comfort. SET target attainment and residual discomfort are included in the CSV. The target is an accounting choice, not a safety threshold.

Main results use shared valid hours for baseline and all three systems in every zone. Restricted service is paired with restricted electricity; full-schedule electricity remains separate. Nonphysical humidity states are excluded from both main and exploratory service. Out-of-domain SET extrapolations are kept separately.

- abu_dhabi_amphitheatre: efficiency order A > B > C.
- miami_station: efficiency order A > C > B.

## Controlled contrasts and scaling

Raw differences between complete venues combine climate, crowds, schedules, geometry and deployments. The controlled_contrasts.csv changes one factor at a time, including a weather swap aligned on local date/hour. Each changed case is compared with a re-restricted baseline on their shared valid hours. This is model sensitivity, not a causal field experiment or a probability estimate.

Scaling expands area and arrivals by 1, 2 and 4; opening and interzone exchange scale with sqrt(area factor). Fixed-equipment and scaled-equipment cases are both calculated. Ventilation per volume, crowd heat and coverage therefore change, so efficiency is not forced to remain constant. These growth rules are explicit assumptions, not a forecast of a real station expansion.

Maximum heat-budget residual: 6.77e-09 W.
Maximum moisture-budget residual: 3.7e-15 kg/s.

Limitations: assumed geometry/flow parameters and crowd schedules; hourly-mean comfort; no default passenger latent moisture, condensation, train piston flow, solar heat deposited in zone air, surface thermal storage, motor heat, costs, or heat-health assessment. Numerical closure and sensitivity do not replace field calibration.

See SOURCE_NOTES.md for official venue sources and input provenance.
