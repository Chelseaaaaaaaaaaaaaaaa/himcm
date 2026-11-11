"""Q1: distinguish refrigeration service from equipment electricity ratings.

The service numerator is product mass held at its stated temperature requirement
over time, in kg h. Cabinet air temperature, a certification rating, display area,
and a one-time product-temperature reading cannot establish that service.

The supplied equipment and food-study records are independent. This module
therefore exports equipment intensity *proxies* and an evidence inventory, but
never assigns those studies' food masses or temperatures to a certified model.
``safe_product_service`` accepts future matched inventory, temperature and meter
intervals. Its credit is deliberately a lower bound: an interval maximum below
the target certifies the whole interval; a maximum above it does not reveal the
duration of any excursion. This is a storage-performance metric, not a medical
or legal food-safety determination or a thermodynamic COP.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = (
    "interval_start", "interval_end", "product_mass_kg",
    "maximum_product_temperature_c", "temperature_coverage_complete", "energy_kwh",
)


def _time(value, name):
    try:
        result = pd.to_datetime(value, utc=True, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain valid timestamps.") from exc
    missing = pd.isna(result)
    has_missing = bool(missing.any()) if isinstance(result, pd.Series) else bool(missing)
    if has_missing:
        raise ValueError(f"{name} contains missing timestamps.")
    return result


def safe_product_service(intervals, target_temperature_c, *,
                         observation_start=None, observation_end=None):
    """Measure conservatively verified product service against matched electricity.

    ``intervals`` is one non-overlapping case-inventory record per interval:

    * interval_start / interval_end: timestamps; naive values are interpreted UTC.
    * product_mass_kg: nonnegative mass represented throughout the interval. For
      variable inventory, use a verified minimum mass or split the interval.
    * maximum_product_temperature_c: the warmest product-core temperature over
      the whole represented mass and interval, not mean cabinet air temperature.
    * temperature_coverage_complete: an explicit Boolean confirming complete
      temporal and product coverage. Missing/False coverage earns no credit.
    * energy_kwh: nonnegative *total case-system* electricity for that same
      interval, including the agreed compressor, fans, defrost and auxiliaries.
      Count it once, even when several products are present in the case.

    Pass a product-specific target explicitly. For orientation, the supplied
    workbook reports -18 C quick-frozen-food guidance excluding edible ices,
    ice cream and milk; its -12 C brief-excursion ceiling is not a routine target.
    Different products should be evaluated separately with independent meters,
    or use one explicitly justified conservative common target and mass coverage.

    Missing mass, temperature, coverage or electricity is allowed and reported;
    infinities, negative mass/energy, malformed intervals, and overlaps are errors.
    Optional observation bounds expose leading/trailing gaps. Internal gaps are
    always counted. An energy gap makes the efficiency unavailable, since dividing
    partial electricity into full-period service would overstate performance.
    Where the entire meter denominator is known, missing service evidence earns
    zero numerator credit and the reported ratio remains a valid lower bound.

    The result does not treat every hour with an above-target interval maximum
    as an unsafe hour: excursion durations need finer matched observations.
    """
    if not isinstance(intervals, pd.DataFrame) or intervals.empty:
        raise ValueError("intervals must be a nonempty pandas DataFrame.")
    missing = sorted(set(REQUIRED_COLUMNS) - set(intervals.columns))
    if missing:
        raise ValueError(f"Missing interval columns: {', '.join(missing)}")
    try:
        target = float(target_temperature_c)
    except (ValueError, TypeError) as exc:
        raise ValueError("A finite product-specific target temperature is required.") from exc
    if not np.isfinite(target) or target <= -273.15:
        raise ValueError("Target temperature must be finite and exceed absolute zero.")

    table = intervals.loc[:, list(REQUIRED_COLUMNS)].copy()
    table["interval_start"] = _time(table.interval_start, "interval_start")
    table["interval_end"] = _time(table.interval_end, "interval_end")
    table = table.sort_values("interval_start").reset_index(drop=True)
    duration = (table.interval_end - table.interval_start).dt.total_seconds().to_numpy() / 3600.
    if (duration <= 0).any():
        raise ValueError("Every interval must have positive duration.")
    if (table.interval_start.iloc[1:].to_numpy() < table.interval_end.iloc[:-1].to_numpy()).any():
        raise ValueError("Intervals overlap; product service and electricity would be double-counted.")

    start = (_time(observation_start, "observation_start") if observation_start is not None
             else table.interval_start.iloc[0])
    end = (_time(observation_end, "observation_end") if observation_end is not None
           else table.interval_end.iloc[-1])
    if start >= end or start > table.interval_start.iloc[0] or end < table.interval_end.iloc[-1]:
        raise ValueError("Observation bounds must have positive duration and enclose every interval.")
    observation_h = (end - start).total_seconds() / 3600.
    gap_h = max(0., observation_h - float(duration.sum()))

    numeric = {}
    for name in ("product_mass_kg", "maximum_product_temperature_c", "energy_kwh"):
        try:
            values = pd.to_numeric(table[name], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric or missing.") from exc
        if np.isinf(values).any():
            raise ValueError(f"{name} cannot contain infinity.")
        if name != "maximum_product_temperature_c" and (values < 0).any():
            raise ValueError(f"{name} must be nonnegative.")
        if name == "maximum_product_temperature_c" and (values <= -273.15).any():
            raise ValueError("Product temperature must exceed absolute zero.")
        numeric[name] = values
    for value in table.temperature_coverage_complete:
        if not pd.isna(value) and not isinstance(value, (bool, np.bool_)):
            raise ValueError("temperature_coverage_complete must contain explicit Booleans or missing values.")

    mass, temperature, energy = (numeric[name] for name in
                                ("product_mass_kg", "maximum_product_temperature_c", "energy_kwh"))
    coverage = np.array([False if pd.isna(value) else value
                         for value in table.temperature_coverage_complete], dtype=bool)
    known_mass = np.isfinite(mass)
    known_temperature = np.isfinite(temperature) & coverage
    certified = known_mass & known_temperature & (temperature <= target)
    empty = known_mass & (mass == 0.)
    mass_hours = np.where(known_mass, mass * duration, 0.)
    service = float(mass_hours[certified].sum())
    unverified = float(mass_hours[~certified].sum())
    energy_complete = gap_h < 1e-10 and np.isfinite(energy).all()
    known_energy = float(np.nansum(energy))
    metered_energy = known_energy if energy_complete else np.nan
    efficiency = service / metered_energy if energy_complete and metered_energy > 0 else np.nan
    return {
        "target_temperature_c": target,
        "observation_start_utc": start.isoformat(),
        "observation_end_utc": end.isoformat(),
        "observation_duration_h": observation_h,
        "covered_interval_h": float(duration.sum()),
        "gap_duration_h": gap_h,
        "safe_product_mass_hours_lower_bound": service,
        "represented_product_mass_hours": float(mass_hours.sum()),
        "unverified_product_mass_hours": unverified,
        "mass_unknown_duration_h": float(duration[~known_mass].sum()),
        "temperature_unknown_duration_h": float(duration[~known_temperature & ~empty].sum()),
        "above_target_interval_duration_h": float(duration[known_temperature & (temperature > target) & ~empty].sum()),
        "known_metered_energy_kwh": known_energy,
        "metered_energy_kwh": metered_energy,
        "energy_evidence_complete": bool(energy_complete),
        "all_represented_service_certified": bool(gap_h < 1e-10 and (certified | empty).all()),
        "efficiency_lower_bound_kg_h_per_kwh": efficiency,
    }


def freezer_proxies(path=ROOT / "data/open_freezers_cleaned.csv"):
    """Return rating-context proxies; do not infer matched product performance."""
    source = pd.read_csv(path)
    selected = source.loc[source.basic_model.isin(["FW-E", "QWSTE-3.5UN(L)"])].copy()
    matched = ["case_family", "condensing_unit", "rating_temperature_f", "display_area_ft2"]
    if len(selected) != 2 or len(selected[matched].drop_duplicates()) != 1:
        raise ValueError("Expected two freezer cases sharing the specified rating-service proxy.")
    area = selected.display_area_ft2 * .09290304
    if (area <= 0).any() or (selected.daily_energy_kwh_per_day <= 0).any():
        raise ValueError("Freezer display areas and daily electricity must be positive.")
    selected["display_area_m2"] = area
    selected["rating_temperature_c"] = (selected.rating_temperature_f - 32.) * 5. / 9.
    selected["energy_intensity_kwh_per_m2_day"] = selected.daily_energy_kwh_per_day / area
    selected["display_area_hours_per_kwh_proxy"] = area * 24. / selected.daily_energy_kwh_per_day
    selected["matched_service_proxy"] = "Same case class, nominal rating, display area, and condenser class"
    selected["unknown_test_details"] = "Ambient condition, product load, temperature trajectory, and metering scope"
    for field in (
        "food_type", "food_load_kg", "initial_product_temperature_c", "target_product_temperature_c",
        "target_maintained_hours", "ambient_temperature_c", "ambient_relative_humidity_pct", "metering_scope",
        "safe_product_mass_hours_lower_bound", "efficiency_lower_bound_kg_h_per_kwh",
    ):
        selected[field] = pd.NA
    selected["service_comparison_status"] = "Product service unmeasured; display-area intensity is a proxy only"
    return selected


def model_metrics():
    """Explain Q1 quantities and the consistent transfer to human cooling service."""
    return pd.DataFrame([
        ("product_storage_service", "kg h", "Integral of represented product mass verified at or below its product-specific target",
         "Primary freezer service; require matched inventory and product-core temperature evidence"),
        ("electricity", "kWh", "Meter the same period and total agreed refrigeration-system boundary",
         "Resource denominator; low electricity alone can mean the freezer failed to preserve products"),
        ("service_efficiency", "kg h / kWh", "Verified product mass-hours divided by matched electricity; interval maxima give a lower bound",
         "Do not compare different targets, food types, loading schedules or meter boundaries as equal service"),
        ("temperature_reliability", "h and kg h", "Report gaps, unknown inventory and unverified service separately",
         "An interval maximum above target establishes an excursion, but not its duration"),
        ("equipment_context", "m2, deg C, category", "Compare display size, case class, rating, ambient conditions and enclosure",
         "Display-area electricity intensity is a planning proxy, not delivered product cooling or COP"),
        ("thermal_load_and_waste", "kg, deg C, kWh", "Record loading mass and entry temperature, infiltration, defrost and auxiliaries",
         "Distinguish useful product preservation and pull-down from heat leakage and parasitic electricity"),
        ("human_cooling_analogy", "person deg C h / kWh", "Useful target-limited thermal-comfort improvement weighted by visitors and duration",
         "Q2-Q4 replace product mass by people and temperature compliance by measured comfort relief; report unmet need and unknown exposure"),
    ], columns=["quantity", "unit", "definition", "reason_or_limitation"])


def evidence_inventory():
    """Static inventory of supplied files; no external sources are fetched here.

    Entries summarize the workbook's own Data guide and named sheets. Its cited
    studies are historical evidence with separate populations and experiments.
    These descriptions do not claim those source articles were independently
    reverified during model execution.
    """
    workbook = "data/q1_food_temperature_and_loading.xlsx"
    return pd.DataFrame([
        ("certification_equipment", "data/open_freezers_cleaned.csv", "280 open-freezer equipment records",
         "Daily rating electricity, case class, display area and rating temperature",
         "No matched inventory, product temperatures, operating trajectory or meter-boundary observations"),
        ("product_target", workbook + " :: Temperature targets", "QF_NORMAL: -18 C; QF_EXCURSION: -12 C",
         "Workbook summarizes quick-frozen-food guidance, excluding ice cream, edible ices and milk",
         "-12 C is a brief-excursion ceiling, not the normal target; target is product-specific guidance, not a universal law"),
        ("actual_food_temperatures", workbook + " :: Actual food temps; Food temperature bins", "6 aggregate records; 65 bins",
         "Historical actual-food survey summaries from 2007, reported 2008",
         "No raw matched electricity/mass series; overlapping categories and rounded percentages cannot be reconstructed as independent readings"),
        ("product_simulants", workbook + " :: Freezer simulant temps", "156 position/week/overall summaries",
         "Food-simulant core means; B-D open-well observations marked at bottom-left/front and bottom-right/front",
         "Weekly and overall aggregates overlap; mixed cabinet means are not wholly open-case results; no interval compliance inferred from a mean"),
        ("stored_loads", workbook + " :: Stored food loads", "5.85 kg commercial chest; 60 kg pork chiller; 1920 kg industrial cheese pallets",
         "Independent laboratory, open-chiller and industrial-room study inventories",
         "Not daily retail replenishment, not matched observations for certified freezers, no common electricity denominator"),
        ("loading_trials", workbook + " :: Loading trials", "Four household closed-freezer trials; 9 kg existing + 3 kg added",
         "Food-simulant core 28 C to -15 C; interpreted elapsed 10.6, 17.5, 13.2, 16.1 h",
         "Closed household comparator only; original time notation uncertain; no energy paired with the same endpoint"),
    ], columns=["evidence_id", "supplied_source", "scope_or_count", "available_evidence", "prohibited_inference_or_gap"])


def run(out):
    """Export Q1 proxies, metric definitions and supplied-evidence limitations."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"q1_freezers.csv": freezer_proxies(), "q1_metrics.csv": model_metrics(),
              "q1_evidence.csv": evidence_inventory()}
    for name, table in tables.items():
        table.to_csv(out / name, index=False, float_format="%.10g", lineterminator="\n")
    return tables["q1_freezers.csv"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/revision")
    run(parser.parse_args().out)
