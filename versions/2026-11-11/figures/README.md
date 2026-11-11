# Competition model figures

All model charts use the same typography, restrained blue/teal/gold palette, white background, panel lettering, clear units and consistent device colours. Footnotes retain model assumptions and unknown exposure without overwhelming the plotted results.

Use the **SVG files for the paper**: their text outlines and geometry remain sharp when scaled and do not depend on installed fonts. PNG companions are exported at **450 dpi**. Preserve the aspect ratio; complex Q2a and hot-schedule figures are intended for a full-width or full-page placement, rather than a narrow column.

## Regenerate figures without rerunning the models

From `himcm/versions/2026-11-11/`, using the same environment as the models:

```bash
python model/refresh_figures.py
```

This reads saved tables in `results/revision/` and writes charts in `figures/revision/`. It checks that all numerical CSVs remain byte-for-byte unchanged. It also updates the older figure filenames in this directory. `--out`, `--figures` and `--legacy` can redirect inputs and exports. The full `run_revision.py --stage all` command also preserves the design and produces all charts.

`revision/figure_manifest.json` records each export's source tables, file hash and dimensions. SVG exports have deterministic IDs and no creation timestamps.

## Canonical figure set

Every entry has `.png` and `.svg` versions under `revision/`.

| Figure | Purpose |
| --- | --- |
| `q2a_devices` | Six views of shelter performance, humidity, queue position, the fan credit cap and effective spatial coverage |
| `q2b_station` | Temperature, humidity, experienced SET and service carryover during the station pulse |
| `q3_compare` | Native versus exchanged climate with unchanged demand and deployment |
| `q3_scale` | Useful service, mean relief, energy efficiency and coverage as venue/demand/equipment scale |
| `q4_tradeoff` | Feasible and Pareto policies, selected policies, seasonal energy limits and matched requirements |
| `q4_pareto_curve` | Maximum useful service attainable as the energy cap changes |
| `q4_schedule` | Frozen control schedule by local hour, zone, venue and heat/occupancy scenario |
| `q5_per_kwh` | Model-derived service efficiency alongside above-target and unevaluable visitor exposure |
| `q2b_sensitivity` | Separate 50% reductions in outdoor exchange and interzone mixing |
| `q4_cost_sensitivity` | Selected first-season cost under ±25% economic assumptions |
| `q4_preference_sensitivity` | Policy choices under four priorities; service and electricity relative to balanced choice |
| `q4_heat_sensitivity` | Same selected policy under baseline and +2°C weather, with comfort evidence shown separately |

The shaded bands in `q3_scale` bracket two opening-growth scenarios; they are not confidence intervals. The Q4 charts display planning assumptions, not certified safety limits. Cooling service per energy is a person·°C·h/kWh measure, not refrigeration COP or a measured fraction of energy wasted.

## Older filenames

These names are updated copies of the current figures, so existing paper links keep working. Both PNG and SVG are provided for each.

| Older name | Canonical figure |
| --- | --- |
| `comparison` | `q3_compare` |
| `pareto_frontier` | `q4_tradeoff` |
| `epsilon_tradeoff` | `q4_pareto_curve` |
| `sensitivity` | `q2b_sensitivity` |
| `cost_sensitivity` | `q4_cost_sensitivity` |
| `sensitivity1` | `q4_preference_sensitivity` |
| `sensitivity2` | `q4_heat_sensitivity` |

The earlier generic sensitivity graphics used experiment labels that no longer matched the revised model. Their replacements show the actual saved perturbations and retain zero effects and undefined baselines honestly.
