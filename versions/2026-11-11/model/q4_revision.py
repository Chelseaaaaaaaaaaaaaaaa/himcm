"""Q4 effectiveness decisions and Q5 operating evidence on the shared Q3 model.

All prices, budgets, design coverage, preference weights and comfort gates below
are illustrative planning assumptions, not observed visitor ratings or medical
safety limits. SET is a comfort proxy; a recommendation here is conditional on
local heat procedures, measured conditions and operator-approved safety limits.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from . import q3
    from .figure_style import apply_style, COLORS, panel_label, save_figure, finish_figure, style_axes
except ImportError:  # Allow ``python model/q4_revision.py`` from the repo root.
    import q3
    from figure_style import apply_style, COLORS, panel_label, save_figure, finish_figure, style_axes


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
    "capital_usd": (150.0, 700.0, 1200.0),
    "electricity_usd_kwh": 0.20,
    "water_usd_l": 0.004,
    "maintenance_fraction": 0.03,
    "coverage_designs": (0.15, 0.35, 0.65, 1.0),
    "minimum_coverage": 0.25,
    "minimum_mean_drop_c": 0.4,
    "maximum_worsened_fraction": 0.005,
    "maximum_daily_runtime_h": 17,
    "hot_controller_set_c": 30.0,
    "minimum_evaluable_person_fraction": 0.80,
}
LIMITS = {
    "abu_dhabi_amphitheatre": {"budget_usd": 10000.0, "energy_cap_kwh": 2200.0},
    "miami_station": {"budget_usd": 8500.0, "energy_cap_kwh": 4500.0},
}
SCHEDULES = ("full", "busy50", "hot30")
EPS = 1e-9
# Four competing objectives. Experience is a transparent modeled proxy, never
# a fabricated survey score. Show alternative priorities instead of implying a
# unique universally optimal policy.
PREFERENCE_WEIGHTS = {
    "balanced": (0.25, 0.25, 0.25, 0.25),
    "comfort_priority": (0.40, 0.40, 0.10, 0.10),
    "electricity_priority": (0.20, 0.20, 0.45, 0.15),
    "cost_priority": (0.20, 0.20, 0.15, 0.45),
}
PROTECTION_NOTE = (
    "No operator-approved heat safety threshold or vulnerable-visitor model supplied; "
    "SET targets and planning gates cannot certify safety."
)


def _local_dates(ctx):
    return pd.to_datetime(ctx["weather"].local_time).dt.date.to_numpy()


def _busy50_hours(ctx):
    """Freeze the original 50%-of-peak hourly occupancy rule using June–July."""
    local_time = pd.to_datetime(ctx["weather"].local_time)
    train = local_time.dt.month.isin((6, 7)).to_numpy() & ctx["active"]
    if not train.any():
        raise ValueError("busy50 calibration requires active June or July observations.")
    typical = np.zeros((24, ctx["n"].shape[1]), dtype=float)
    for hour in range(24):
        selected = train & (ctx["hour"] == hour)
        if selected.any():
            typical[hour] = ctx["n"][selected].mean(axis=0)
    peak = typical.max(axis=0)
    return (typical >= 0.5 * peak[None, :]) & (peak[None, :] > 0)


def _policy_schedule(ctx, policy, busy50_hours):
    """Return the frozen on/off schedule and hot-trigger unknown flag by zone."""
    active = ctx["active"][:, None]
    units = np.asarray(policy["units"], dtype=int)
    enabled = units[None, :] > 0
    schedule = policy["schedule"]
    trigger_unknown = np.zeros_like(ctx["n"], dtype=bool)
    if schedule == "full":
        planned = np.broadcast_to(active, ctx["n"].shape).copy()
    elif schedule == "busy50":
        planned = busy50_hours[ctx["hour"]]
    elif schedule == "occupied":
        planned = ctx["n_start"] >= 1.0
    elif schedule == "hot30":
        valid = ctx["valid0"]
        trigger_unknown = (~valid) & active & enabled
        occupied_fallback = ctx["n_start"] >= 1.0
        planned = np.where(valid, ctx["set0"] >= SETTINGS["hot_controller_set_c"], occupied_fallback)
    else:
        raise ValueError(f"Unknown Q4 schedule: {schedule}")
    on = planned & active & enabled
    return on, trigger_unknown


def _add_policy(policies, seen, label, technology, systems, units, schedule, deployment_key):
    key = (tuple(systems), tuple(units), schedule)
    if key in seen:
        return
    seen.add(key)
    policies.append({
        "policy_id": f"P{len(policies):03d}",
        "label": label,
        "technology": technology,
        "systems": list(map(int, systems)),
        "units": list(map(int, units)),
        "schedule": schedule,
        "deployment_key": deployment_key,
    })


def policy_catalogue(ctx):
    """Reuse the notebook's order and finite designs, then add its occupied rule."""
    venue, area = ctx["venue"], np.asarray(ctx["area"], dtype=float)
    nz = len(area)
    busy_zone = int(np.argmax(ctx["n"][ctx["active"]].sum(axis=0) / area))
    patterns = [(system, [i] * nz) for i, system in enumerate("ABC")]
    patterns += [("A" + system, [i if j == busy_zone else 0 for j in range(nz)])
                 for i, system in ((1, "B"), (2, "C"))]
    policies, seen = [], set()
    _add_policy(policies, seen, "No equipment", "off", [0] * nz, [0] * nz, "full", "off")
    for system, name in enumerate("ABC"):
        _add_policy(policies, seen, f"Q3 original {name}", name, [system] * nz,
                    venue["units"][system], "full", f"original_{name}")
    for name, systems in patterns:
        for fraction in SETTINGS["coverage_designs"]:
            units = [int(np.ceil(a * fraction / q3.footprint_m2[system]))
                     for a, system in zip(area, systems)]
            deployment_key = f"{name}:{fraction:.0%}"
            for schedule in SCHEDULES:
                _add_policy(policies, seen, f"{name} | {fraction:.0%} design | {schedule}",
                            name, systems, units, schedule, deployment_key)
    occupied_units = [int(np.ceil(a * 0.65 / q3.footprint_m2[0])) for a in area]
    _add_policy(policies, seen, "A | 65% design | occupied", "A", [0] * nz,
                occupied_units, "occupied", "A:65%")
    return policies


def _runtime_hours(ctx, on):
    dates = _local_dates(ctx)
    runtime = 0
    for day in np.unique(dates[ctx["active"]]):
        rows = (dates == day) & ctx["active"]
        if rows.any():
            runtime = max(runtime, int(on[rows].sum(axis=0).max()))
    return runtime


def _capital_usd(policy):
    return float(sum(int(units) * SETTINGS["capital_usd"][int(system)]
                     for system, units in zip(policy["systems"], policy["units"])))


def _cost_lines(policy, energy_kwh, water_l):
    capital = _capital_usd(policy)
    maintenance = capital * SETTINGS["maintenance_fraction"]
    electricity = float(energy_kwh) * SETTINGS["electricity_usd_kwh"]
    water = float(water_l) * SETTINGS["water_usd_l"]
    return {
        "capital_usd": capital,
        "maintenance_usd": maintenance,
        "electricity_cost_usd": electricity,
        "water_cost_usd": water,
        "operating_cost_usd": electricity + water,
        "season_cost_usd": capital + maintenance + electricity + water,
        "cost_basis": "first modeled season; full purchase capital plus assumed seasonal maintenance and consumption",
    }


def _evaluate_policy(ctx, policy, busy50_hours):
    on, trigger_unknown = _policy_schedule(ctx, policy, busy50_hours)
    frame = q3.evaluate(ctx, policy["systems"], policy["units"], on)
    frame["hot_trigger_unknown_person_hours"] = np.where(
        trigger_unknown.ravel(), frame.person_hours.to_numpy(), 0.0)
    frame["policy_id"] = policy["policy_id"]
    return frame, on


def _feasible_mask(table, limits, *, energy_cap=None, minimum_coverage=None):
    energy_cap = limits["energy_cap_kwh"] if energy_cap is None else float(energy_cap)
    minimum_coverage = (SETTINGS["minimum_coverage"] if minimum_coverage is None
                        else max(SETTINGS["minimum_coverage"], float(minimum_coverage)))
    return (
        table.season_cost_usd.le(limits["budget_usd"] + EPS)
        & table.energy_kwh.le(energy_cap + EPS)
        & table.effective_coverage.ge(minimum_coverage - EPS)
        & table.mean_useful_drop_c.ge(SETTINGS["minimum_mean_drop_c"] - EPS)
        & table.worsened_fraction.le(SETTINGS["maximum_worsened_fraction"] + EPS)
        & table.max_daily_runtime_h.le(SETTINGS["maximum_daily_runtime_h"])
        & table.evaluable_person_fraction.ge(SETTINGS["minimum_evaluable_person_fraction"] - EPS)
        & table.service_person_c_h.notna()
        & table.target_attainment_fraction.notna()
        & table.effective_coverage.notna()
        & table.worsened_fraction.notna()
    )


def _pareto_mask(table):
    """Maximize service, relief coverage and target attainment; minimize resources."""
    columns = ["service_person_c_h", "effective_coverage", "target_attainment_fraction",
               "energy_kwh", "season_cost_usd"]
    values = table[columns].to_numpy(dtype=float)
    directions = np.array([-1., -1., -1., 1., 1.])
    objective = values * directions
    finite = np.isfinite(objective).all(axis=1)
    result = finite.copy()
    for i, point in enumerate(objective):
        if not finite[i]:
            continue
        dominates = (finite & np.all(objective <= point + EPS, axis=1)
                     & np.any(objective < point - EPS, axis=1))
        if dominates.any():
            result[i] = False
    return result


def _score_table(ctx, policies, frames, support, q3_support):
    rows = []
    for policy in policies:
        frame = frames[policy["policy_id"]]
        metrics = q3.summarize(frame, support)
        q3_metrics = q3.summarize(frame, q3_support) if policy["policy_id"] in {"P000", "P001", "P002", "P003"} else {}
        cost = _cost_lines(policy, metrics["energy_kwh"], metrics["water_l"])
        row = {
            "venue_id": ctx["venue"]["id"],
            "policy_id": policy["policy_id"],
            "label": policy["label"],
            "technology": policy["technology"],
            "deployment_key": policy["deployment_key"],
            "schedule": policy["schedule"],
            "systems": "/".join("ABC"[int(i)] for i in policy["systems"]),
            "zone_units": "/".join(map(str, policy["units"])),
            "units_total": int(sum(policy["units"])),
            **metrics,
            "evaluable_person_fraction": (metrics["person_hours"] / metrics["total_person_hours"]
                                          if metrics["total_person_hours"] > 0 else 0.),
            "visitor_experience_proxy": 0.5 * (metrics["effective_coverage"]
                                               + metrics["target_attainment_fraction"]),
            "experience_proxy_definition": "0.5 * relief_coverage + 0.5 * target_attainment",
            "protection_status": "threshold_unconfirmed",
            "protection_status_note": PROTECTION_NOTE,
            "assumption_status": "illustrative_costs_budgets_preferences_and_comfort_gates",
            "max_daily_runtime_h": metrics["max_daily_runtime_h"] if "max_daily_runtime_h" in metrics
            else _runtime_hours(ctx, np.asarray(frame.on).reshape(ctx["n"].shape)),
            **cost,
            "cost_usd": cost["season_cost_usd"],
            "full_period_energy_kwh": metrics["energy_kwh"],
            "full_period_energy_efficiency_person_c_h_per_kwh": (
                metrics["service_person_c_h"] / metrics["energy_kwh"]
                if metrics["energy_kwh"] > 0 and pd.notna(metrics["service_person_c_h"]) else np.nan
            ),
            "individual_unevaluable_person_hours": float(
                frame.loc[frame.active & ~frame.set_domain_valid, "person_hours"].sum()
            ),
            "hot_trigger_unknown_person_hours": float(frame.hot_trigger_unknown_person_hours.sum()),
        }
        if q3_metrics:
            row.update({
                "q3_support_person_hours": q3_metrics["person_hours"],
                "q3_support_service_person_c_h": q3_metrics["service_person_c_h"],
                "q3_support_energy_kwh": q3_metrics["comparison_energy_kwh"],
                "q3_support_comparison_zone_hours": q3_metrics["comparison_zone_hours"],
            })
        rows.append(row)
    table = pd.DataFrame(rows)
    return table


def _add_feasibility(table, limits):
    table["eligible"] = _feasible_mask(table, limits)
    reasons = []
    for row in table.itertuples(index=False):
        failed = []
        if row.season_cost_usd > limits["budget_usd"] + EPS:
            failed.append("budget")
        if row.energy_kwh > limits["energy_cap_kwh"] + EPS:
            failed.append("energy_cap")
        if not pd.notna(row.effective_coverage) or row.effective_coverage < SETTINGS["minimum_coverage"] - EPS:
            failed.append("minimum_effective_coverage")
        if not pd.notna(row.mean_useful_drop_c) or row.mean_useful_drop_c < SETTINGS["minimum_mean_drop_c"] - EPS:
            failed.append("minimum_mean_useful_drop")
        if not pd.notna(row.worsened_fraction) or row.worsened_fraction > SETTINGS["maximum_worsened_fraction"] + EPS:
            failed.append("maximum_worsened_fraction")
        if row.max_daily_runtime_h > SETTINGS["maximum_daily_runtime_h"]:
            failed.append("maximum_daily_runtime")
        if (not pd.notna(row.evaluable_person_fraction)
                or row.evaluable_person_fraction < SETTINGS["minimum_evaluable_person_fraction"] - EPS):
            failed.append("minimum_evaluable_person_fraction")
        if not pd.notna(row.service_person_c_h) or not pd.notna(row.target_attainment_fraction):
            failed.append("missing_comfort_objective")
        reasons.append(";".join(failed))
    table["infeasibility_reasons"] = reasons
    table["pareto"] = False
    eligible = table.loc[table.eligible]
    if not eligible.empty:
        table.loc[eligible.index, "pareto"] = _pareto_mask(eligible)
    # Scale each of the four decision objectives over the feasible catalogue.
    # A constant objective has no decision power and contributes zero. This is a
    # catalogue-dependent preference model; the Pareto set remains available.
    objectives = (("service_person_c_h", True), ("visitor_experience_proxy", True),
                  ("energy_kwh", False), ("season_cost_usd", False))
    for column, larger_is_better in objectives:
        table[f"utility_{column}"] = np.nan
        if not eligible.empty:
            low, high = eligible[column].min(), eligible[column].max()
            utility = ((eligible[column] - low) / (high - low)
                       if high - low > EPS else pd.Series(0., index=eligible.index))
            if not larger_is_better and high - low > EPS:
                utility = 1. - utility
            table.loc[eligible.index, f"utility_{column}"] = utility
    utility_columns = [f"utility_{column}" for column, _ in objectives]
    for name, weights in PREFERENCE_WEIGHTS.items():
        table[f"score_{name}"] = (table[utility_columns].to_numpy() * weights).sum(axis=1)
    table["recommended"] = False
    table["recommendation_basis"] = "balanced_four_objective_illustrative_preferences"
    frontier = table.loc[table.pareto]
    if not frontier.empty:
        winner = frontier.sort_values(
            ["score_balanced", "service_person_c_h", "effective_coverage", "energy_kwh", "season_cost_usd", "policy_id"],
            ascending=[False, False, False, True, True, True], kind="stable").index[0]
        table.loc[winner, "recommended"] = True
    return table



def _preference_sensitivity(policy_table):
    """Expose how explicitly chosen priorities alter the conditional decision."""
    rows = []
    for venue_id, group in policy_table.groupby("venue_id", sort=False):
        frontier = group.loc[group.pareto]
        for name, weights in PREFERENCE_WEIGHTS.items():
            winner = frontier.sort_values(
                [f"score_{name}", "service_person_c_h", "effective_coverage", "energy_kwh", "season_cost_usd", "policy_id"],
                ascending=[False, False, False, True, True, True], kind="stable").head(1)
            rows.append({
                "venue_id": venue_id, "preference_profile": name,
                **dict(zip(("weight_cooling", "weight_visitor_experience", "weight_energy", "weight_cost"), weights)),
                "feasible": not winner.empty,
                "winner_policy_id": winner.policy_id.iloc[0] if not winner.empty else "",
                **{key: winner[key].iloc[0] if not winner.empty else np.nan for key in
                   ("service_person_c_h", "effective_coverage", "target_attainment_fraction",
                    "visitor_experience_proxy", "energy_kwh", "season_cost_usd")},
                "interpretation": "Illustrative stakeholder preferences; utilities scaled over feasible catalogue",
                "protection_status": "threshold_unconfirmed",
            })
    return pd.DataFrame(rows)


def _cost_sensitivity(policy_table):
    """One-at-a-time economic scenarios; no field-data or probability claim."""
    scenarios = [("base", 1., 1., 1., 1.)]
    for parameter in ("electricity_price", "water_price", "capital", "budget"):
        for factor in (0.75, 1.25):
            values = [1., 1., 1., 1.]
            values[("electricity_price", "water_price", "capital", "budget").index(parameter)] = factor
            scenarios.append((f"{parameter}_{factor:g}x", *values))
    rows = []
    for venue_id, group in policy_table.groupby("venue_id", sort=False):
        for name, electricity, water, capital, budget in scenarios:
            changed = group.copy()
            changed["capital_usd"] *= capital
            changed["maintenance_usd"] *= capital
            changed["electricity_cost_usd"] *= electricity
            changed["water_cost_usd"] *= water
            changed["operating_cost_usd"] = changed.electricity_cost_usd + changed.water_cost_usd
            changed["season_cost_usd"] = changed.capital_usd + changed.maintenance_usd + changed.operating_cost_usd
            limits = dict(LIMITS[venue_id], budget_usd=LIMITS[venue_id]["budget_usd"] * budget)
            changed = _add_feasibility(changed, limits)
            winner = changed.loc[changed.recommended]
            rows.append({
                "venue_id": venue_id, "scenario_id": name,
                "electricity_price_usd_kwh": SETTINGS["electricity_usd_kwh"] * electricity,
                "water_price_usd_l": SETTINGS["water_usd_l"] * water,
                "capital_multiplier": capital, "budget_usd": limits["budget_usd"],
                "feasible_policy_count": int(changed.eligible.sum()),
                "feasible": not winner.empty,
                "winner_policy_id": winner.policy_id.iloc[0] if not winner.empty else "",
                "service_person_c_h": winner.service_person_c_h.iloc[0] if not winner.empty else np.nan,
                "energy_kwh": winner.energy_kwh.iloc[0] if not winner.empty else np.nan,
                "season_cost_usd": winner.season_cost_usd.iloc[0] if not winner.empty else np.nan,
                "assumption_status": "one_at_a_time_illustrative_scenarios_not_probabilistic",
            })
    return pd.DataFrame(rows)


def _planning_assumptions():
    rows = []
    descriptions = {
        "capital_usd": "Assumed purchase price per A/B/C unit; full capital charged in first season",
        "maintenance_fraction": "Assumed first-season maintenance as fraction of capital",
        "minimum_evaluable_person_fraction": "Illustrative minimum comparison support; unknown time is not safe time",
        "minimum_coverage": "Illustrative relief coverage planning gate; not a safety limit",
        "minimum_mean_drop_c": "Illustrative mean useful SET improvement gate; not a safety limit",
        "maximum_worsened_fraction": "Illustrative non-worsening planning gate; not a safety limit",
        "maximum_daily_runtime_h": "Illustrative equipment operating gate; confirm equipment rating",
        "hot_controller_set_c": "Illustrative baseline SET controller trigger; not a health threshold",
    }
    for key, value in SETTINGS.items():
        rows.append({"parameter": key, "value": str(value), "status": "planning_assumption",
                     "interpretation": descriptions.get(key, "Explicit scenario assumption; operator calibration pending")})
    for venue_id, limits in LIMITS.items():
        for key, value in limits.items():
            rows.append({"parameter": f"{venue_id}.{key}", "value": str(value),
                         "status": "planning_assumption", "interpretation": "Illustrative venue resource envelope"})
    rows.append({"parameter": "heat_stress_test", "value": "+2 C at fixed outdoor humidity ratio",
                 "status": "scenario_not_forecast", "interpretation": "Sensitivity perturbation, not a climate projection or return-period event"})
    rows.append({"parameter": "heat_safety_limit", "value": "not supplied",
                 "status": "unconfirmed", "interpretation": PROTECTION_NOTE})
    return pd.DataFrame(rows)

def _hottest_consecutive_dates(timestamps, dry_bulb_c, active, *, month=8, n_days=3):
    times = pd.to_datetime(pd.Series(timestamps))
    dates = times.dt.date.to_numpy()
    temps = np.asarray(dry_bulb_c, dtype=float)
    active = np.asarray(active, dtype=bool)
    august = sorted(set(d for d in dates if d.month == month))
    candidates = []
    for start in august:
        period = [start + timedelta(days=i) for i in range(n_days)]
        if all(day in august for day in period):
            mask = np.isin(dates, period) & active
            if mask.any():
                candidates.append((float(temps[mask].mean()), start, period))
    if not candidates:
        raise ValueError(f"No {n_days}-day consecutive window found in month {month}.")
    hottest = max(score for score, _, _ in candidates)
    _, _, dates_out = min((item for item in candidates if math.isclose(item[0], hottest, rel_tol=0., abs_tol=1e-12)),
                          key=lambda item: item[1])
    return dates_out


def _peak_shifted_venue(venue, delta):
    changed = dict(venue)
    arrivals = np.asarray(venue["arrivals_per_hour"], dtype=float)
    shifted = np.zeros_like(arrivals)
    opens, closes = venue["hours"]
    for hour, value in enumerate(arrivals):
        new_hour = hour + delta
        if opens <= new_hour < closes:
            shifted[new_hour] += value
    # Preserve attendance and published opening hours. Boundary arrivals are
    # redistributed proportionally over the retained profile rather than lost.
    if shifted.sum() > 0:
        shifted *= arrivals.sum() / shifted.sum()
    changed["arrivals_per_hour"] = shifted.tolist()
    changed["special_people_shares"] = [
        (sorted(set(int(np.clip(hour + delta, opens, closes - 1)) for hour in hours)), shares)
        for hours, shares in venue["special_people_shares"]
    ]
    return changed


def _replay_scenarios(venue):
    heat_case = ("heat_plus2", "+2 C outdoor dry bulb at fixed humidity ratio; sensitivity, not forecast",
                 dict(venue, weather_temperature_delta_c=2.0))
    if venue["id"] == "abu_dhabi_amphitheatre":
        return [
            ("base", "Baseline occupancy timing", dict(venue)),
            ("peak_17", "Arrival profile shifted one hour earlier; peak at 17:00",
             _peak_shifted_venue(venue, -1)),
            ("peak_19", "Arrival profile shifted one hour later; peak at 19:00",
             _peak_shifted_venue(venue, 1)),
            heat_case,
        ]
    changed = dict(venue, dwell_minutes=12.0)
    return [
        ("base", "Baseline 8-minute dwell assumption", dict(venue)),
        ("dwell_12min", "Dwell assumption increased from 8 to 12 minutes", changed),
        heat_case,
    ]


def _policy_selection(table):
    selected = table.loc[table.recommended]
    return None if selected.empty else selected.iloc[0]["policy_id"]


def _policy_rows_for_replay(policies, recommended_id=None):
    chosen = []
    include = {"P000", "P001", "P002", "P003", recommended_id}
    for policy in policies:
        if policy["deployment_key"] == "A:65%":
            include.add(policy["policy_id"])
    for policy in policies:
        if policy["policy_id"] in include:
            chosen.append(policy)
    return chosen


def _summary_row(ctx, policy, frame, support, *, scenario_id, scenario_label,
                 hot_dates, season_energy, season_water):
    window_dates = pd.to_datetime(frame.timestamp_local).dt.date.isin(hot_dates).to_numpy()
    window_mask = frame.active.to_numpy() & window_dates
    window = frame.loc[window_mask].reset_index(drop=True)
    support_window = support[window_mask]
    metrics = q3.summarize(window, support_window)
    costs = _cost_lines(policy, season_energy, season_water)
    window_energy = float(window.energy_kwh.sum())
    window_water = float(window.water_l.sum())
    known_fraction = (metrics["person_hours"] / metrics["total_person_hours"]
                      if metrics["total_person_hours"] > 0 else 0.)
    known_gate = known_fraction >= SETTINGS["minimum_evaluable_person_fraction"] - EPS
    comfort_gate = (pd.notna(metrics["mean_useful_drop_c"])
                    and metrics["mean_useful_drop_c"] >= SETTINGS["minimum_mean_drop_c"] - EPS
                    and metrics["effective_coverage"] >= SETTINGS["minimum_coverage"] - EPS
                    and metrics["worsened_fraction"] <= SETTINGS["maximum_worsened_fraction"] + EPS)
    return {
        "venue_id": ctx["venue"]["id"],
        "scenario_id": scenario_id,
        "scenario": scenario_label,
        "hot_window_start": min(hot_dates).isoformat(),
        "hot_window_end": max(hot_dates).isoformat(),
        "policy_id": policy["policy_id"],
        "label": policy["label"],
        "schedule": policy["schedule"],
        **{f"window_{key}": value for key, value in metrics.items()},
        "window_energy_kwh": window_energy,
        "window_water_l": window_water,
        "window_evaluable_person_fraction": known_fraction,
        "window_planning_comfort_gates_pass": bool(comfort_gate and known_gate),
        "window_unmet_or_unknown_person_hours": metrics["unmet_target_person_hours"] + metrics["unknown_person_hours"],
        "protection_status": "threshold_unconfirmed",
        "protection_status_note": PROTECTION_NOTE,
        "operating_action": ("Obtain valid local measurements and apply the approved heat procedure"
                             if not known_gate else "Provide partial relief; monitor conditions and apply the approved heat procedure"),
        "test_interpretation": "retrospective extreme-window and assumption stress test; not an independent climate forecast",
        "window_electricity_cost_usd": window_energy * SETTINGS["electricity_usd_kwh"],
        "window_water_cost_usd": window_water * SETTINGS["water_usd_l"],
        "window_operating_cost_usd": (window_energy * SETTINGS["electricity_usd_kwh"]
                                       + window_water * SETTINGS["water_usd_l"]),
        "season_energy_kwh": season_energy,
        "season_water_l": season_water,
        **costs,
        "season_energy_cap_kwh": LIMITS[ctx["venue"]["id"]]["energy_cap_kwh"],
        "season_budget_usd": LIMITS[ctx["venue"]["id"]]["budget_usd"],
        "season_energy_cap_ok": season_energy <= LIMITS[ctx["venue"]["id"]]["energy_cap_kwh"] + EPS,
        "season_budget_ok": costs["season_cost_usd"] <= LIMITS[ctx["venue"]["id"]]["budget_usd"] + EPS,
    }


MATCHED_SERVICE_FLOORS_PCT = (50, 75, 90, 100)
MATCHED_ATTAINMENT_FLOORS_PCT = (0, 5, 10)


def _matched_policies(policies):
    """Return the off control and the three schedules on one A:65% deployment."""
    chosen = {"off": next(p for p in policies if p["deployment_key"] == "off")}
    for role, schedule in (("full", "full"), ("occupied", "occupied"), ("busy50", "busy50")):
        matches = [p for p in policies
                   if p["deployment_key"] == "A:65%" and p["schedule"] == schedule]
        if len(matches) != 1:
            raise ValueError(f"Expected one A:65% {schedule} policy, found {len(matches)}.")
        chosen[role] = matches[0]
    reference = chosen["full"]
    for role in ("occupied", "busy50"):
        candidate = chosen[role]
        if candidate["systems"] != reference["systems"] or candidate["units"] != reference["units"]:
            raise AssertionError(f"Matched {role} policy does not share the full-on deployment.")
    return chosen


def _window_runtime_h(frame, active_mask):
    rows = frame.loc[active_mask, ["timestamp_local", "zone_id", "on"]].copy()
    if rows.empty:
        return 0
    rows["local_date"] = pd.to_datetime(rows.timestamp_local).dt.date
    return int(rows.groupby(["local_date", "zone_id"], sort=False).on.sum().max())


def _matched_metrics_row(ctx, policy, role, frame, metrics, *, window_type,
                         scenario_id, scenario_label, start, end, support_basis,
                         active_mask, reference_service):
    selected = frame.loc[active_mask].reset_index(drop=True)
    window_energy = float(selected.energy_kwh.sum())
    window_water = float(selected.water_l.sum())
    costs = _cost_lines(policy, window_energy, window_water) if window_type == "season" else {}
    limits = LIMITS[ctx["venue"]["id"]]
    runtime = _window_runtime_h(selected, selected.active.to_numpy())
    energy_pass = (window_energy <= limits["energy_cap_kwh"] + EPS
                   if window_type == "season" else None)
    budget_pass = (costs["season_cost_usd"] <= limits["budget_usd"] + EPS
                   if window_type == "season" else None)
    experience = {
        "coverage_gate_pass": (pd.notna(metrics["effective_coverage"])
                               and metrics["effective_coverage"] >= SETTINGS["minimum_coverage"] - EPS),
        "evaluable_support_gate_pass": (metrics["total_person_hours"] > 0 and
                                       metrics["person_hours"] / metrics["total_person_hours"] >=
                                       SETTINGS["minimum_evaluable_person_fraction"] - EPS),
        "mean_drop_gate_pass": (pd.notna(metrics["mean_useful_drop_c"])
                                and metrics["mean_useful_drop_c"] >= SETTINGS["minimum_mean_drop_c"] - EPS),
        "worsened_gate_pass": (pd.notna(metrics["worsened_fraction"])
                               and metrics["worsened_fraction"] <= SETTINGS["maximum_worsened_fraction"] + EPS),
        "runtime_gate_pass": runtime <= SETTINGS["maximum_daily_runtime_h"],
        "service_measure_pass": (pd.notna(metrics["service_person_c_h"])
                                 and pd.notna(metrics["target_attainment_fraction"])),
    }
    experience_pass = all(experience.values())
    model_eligible = (experience_pass and bool(energy_pass) and bool(budget_pass)
                      if window_type == "season" else None)
    retention = (metrics["service_person_c_h"] / reference_service
                 if pd.notna(reference_service) and reference_service > EPS
                 and pd.notna(metrics["service_person_c_h"]) else np.nan)
    current_failures = [name for name, passed in experience.items() if not passed]
    if window_type == "season":
        if not energy_pass:
            current_failures.append("season_energy_cap")
        if not budget_pass:
            current_failures.append("season_budget")
    row = {
        "venue_id": ctx["venue"]["id"], "window_type": window_type,
        "scenario_id": scenario_id, "scenario_label": scenario_label,
        "window_start": start, "window_end": end, "support_basis": support_basis,
        "matched_role": role, "policy_id": policy["policy_id"], "policy_label": policy["label"],
        "schedule": policy["schedule"], "deployment_key": policy["deployment_key"],
        "systems": "/".join("ABC"[int(i)] for i in policy["systems"]),
        "zone_units": "/".join(map(str, policy["units"])),
        "units_total": int(sum(policy["units"])),
        "service_reference_policy_id": "P010", "service_reference_person_c_h": reference_service,
        "service_person_c_h": metrics["service_person_c_h"],
        "service_retention_vs_full": retention,
        "comparison_zone_hours": metrics["comparison_zone_hours"],
        "comparison_hours": metrics["comparison_hours"],
        "comparison_person_hours": metrics["person_hours"],
        "comparison_energy_kwh": metrics["comparison_energy_kwh"],
        "efficiency_person_c_h_per_kwh": metrics["efficiency_person_c_h_per_kwh"],
        "total_person_hours": metrics["total_person_hours"],
        "unknown_person_hours": metrics["unknown_person_hours"],
        "individual_unevaluable_person_hours": metrics["unevaluable_person_hours"],
        "eligible_hot_person_hours": metrics["eligible_hot_person_hours"],
        "effective_person_hours": metrics["effective_person_hours"],
        "target_met_person_hours": metrics["target_met_person_hours"],
        "unmet_target_person_hours": metrics["unmet_target_person_hours"],
        "target_attainment_fraction": metrics["target_attainment_fraction"],
        "effective_coverage": metrics["effective_coverage"],
        "mean_useful_drop_c": metrics["mean_useful_drop_c"],
        "worsened_fraction": metrics["worsened_fraction"],
        "max_daily_runtime_h": runtime,
        **experience,
        "current_experience_gates_pass": experience_pass,
        "energy_kwh": window_energy, "water_l": window_water,
        "electricity_cost_usd": window_energy * SETTINGS["electricity_usd_kwh"],
        "water_cost_usd": window_water * SETTINGS["water_usd_l"],
        "operating_cost_usd": (window_energy * SETTINGS["electricity_usd_kwh"]
                                + window_water * SETTINGS["water_usd_l"]),
        "resource_gates_applicable": window_type == "season",
        "energy_cap_pass": energy_pass, "budget_pass": budget_pass,
        "energy_cap_kwh": limits["energy_cap_kwh"] if window_type == "season" else np.nan,
        "budget_usd": limits["budget_usd"] if window_type == "season" else np.nan,
        "energy_cap_margin_kwh": (limits["energy_cap_kwh"] - window_energy
                                  if window_type == "season" else np.nan),
        "budget_margin_usd": (limits["budget_usd"] - costs["season_cost_usd"]
                              if window_type == "season" else np.nan),
        "capital_usd": costs.get("capital_usd", np.nan),
        "maintenance_usd": costs.get("maintenance_usd", np.nan),
        "season_cost_usd": costs.get("season_cost_usd", np.nan),
        "model_eligible": model_eligible,
        "protection_status": "threshold_unconfirmed",
        "protection_status_note": PROTECTION_NOTE,
        "current_gate_failures": ";".join(current_failures),
    }
    return row


def _matched_comparison_tables(venues, policies_by_venue, frames_by_venue,
                               base_contexts, hot_data):
    requirement_rows, gap_parts = [], []
    role_order = ("off", "full", "occupied", "busy50")
    for venue in venues:
        venue_id = venue["id"]
        chosen = _matched_policies(policies_by_venue[venue_id])
        policies = {role: chosen[role] for role in role_order}
        frames = {role: frames_by_venue[venue_id][policy["policy_id"]]
                  for role, policy in policies.items()}
        support = q3.common_support(list(frames.values()))
        if not support.any():
            raise ValueError(f"No common support for matched Q4 policies at {venue_id}.")
        full = frames["full"]
        season_active = full.active.to_numpy()
        season_times = pd.to_datetime(full.loc[season_active, "timestamp_local"])
        season_dates = season_times.dt.date
        season_start, season_end = min(season_dates).isoformat(), max(season_dates).isoformat()
        season_metrics = {role: q3.summarize(frame, support) for role, frame in frames.items()}
        reference = season_metrics["full"]["service_person_c_h"]
        season_masks = {role: season_active.copy() for role in role_order}
        requirement_rows.extend(_matched_requirement_rows(
            venue_id, policies, frames, season_metrics, season_masks,
            window_type="season", scenario_id="season", scenario_label="Full active season",
            start=season_start, end=season_end, support_basis="matched_four_policy_common",
            reference=reference, ctx=base_contexts[venue_id]))
        gap_parts.extend(_matched_zone_gap_rows(
            venue_id, policies, frames, support, season_masks, window_type="season",
            scenario_id="season", scenario_label="Full active season", start=season_start,
            end=season_end, support_basis="matched_four_policy_common"))

        for scenario_id, item in hot_data[venue_id].items():
            hot_policies = {
                "off": next(p for p in policies_by_venue[venue_id] if p["policy_id"] == "P000"),
                "full": next(p for p in policies_by_venue[venue_id]
                             if p["deployment_key"] == "A:65%" and p["schedule"] == "full"),
                "occupied": next(p for p in policies_by_venue[venue_id]
                                 if p["deployment_key"] == "A:65%" and p["schedule"] == "occupied"),
                "busy50": next(p for p in policies_by_venue[venue_id]
                               if p["deployment_key"] == "A:65%" and p["schedule"] == "busy50"),
            }
            hot_frames = {role: item["frames"][policy["policy_id"]]
                          for role, policy in hot_policies.items()}
            if (hot_policies["full"]["systems"] != hot_policies["occupied"]["systems"]
                    or hot_policies["full"]["units"] != hot_policies["occupied"]["units"]
                    or hot_policies["full"]["units"] != hot_policies["busy50"]["units"]):
                raise AssertionError(f"Hot replay matched deployment changed at {venue_id}/{scenario_id}.")
            hot_dates = item["hot_dates"]
            hot_start, hot_end = min(hot_dates).isoformat(), max(hot_dates).isoformat()
            hot_masks = {}
            for role, frame in hot_frames.items():
                dates = pd.to_datetime(frame.timestamp_local).dt.date.to_numpy()
                hot_masks[role] = frame.active.to_numpy() & np.isin(dates, hot_dates)
            hot_support = item["support"]
            hot_metrics = {}
            for role, frame in hot_frames.items():
                window = frame.loc[hot_masks[role]].reset_index(drop=True)
                hot_metrics[role] = q3.summarize(window, hot_support[hot_masks[role]])
            requirement_rows.extend(_matched_requirement_rows(
                venue_id, hot_policies, hot_frames, hot_metrics, hot_masks,
                window_type="hot_window", scenario_id=scenario_id,
                scenario_label=item["scenario_label"], start=hot_start, end=hot_end,
                support_basis="all_replay_scenarios_common", reference=hot_metrics["full"]["service_person_c_h"],
                ctx=item["ctx"]))
            gap_parts.extend(_matched_zone_gap_rows(
                venue_id, hot_policies, hot_frames, hot_support, hot_masks,
                window_type="hot_window", scenario_id=scenario_id,
                scenario_label=item["scenario_label"], start=hot_start, end=hot_end,
                support_basis="all_replay_scenarios_common"))
    return pd.DataFrame(requirement_rows), pd.concat(gap_parts, ignore_index=True)


def _matched_requirement_rows(venue_id, policies, frames, metrics, masks, *,
                              window_type, scenario_id, scenario_label, start, end,
                              support_basis, reference, ctx):
    rows = []
    for role, policy in policies.items():
        frame, metric = frames[role], metrics[role]
        mask = masks[role]
        base = _matched_metrics_row(
            ctx, policy, role, frame, metric, window_type=window_type,
            scenario_id=scenario_id, scenario_label=scenario_label, start=start, end=end,
            support_basis=support_basis, active_mask=mask, reference_service=reference)
        # Reuse the already-calculated window metrics; the helper also owns the shared cost/gate schema.
        for service_pct in MATCHED_SERVICE_FLOORS_PCT:
            service_floor = reference * service_pct / 100. if pd.notna(reference) else np.nan
            service = metric["service_person_c_h"]
            service_pass = pd.notna(service) and pd.notna(service_floor) and service + EPS >= service_floor
            for attainment_pct in MATCHED_ATTAINMENT_FLOORS_PCT:
                attainment_floor = attainment_pct / 100.
                attainment = metric["target_attainment_fraction"]
                attainment_pass = pd.notna(attainment) and attainment + EPS >= attainment_floor
                failures = [item for item in base["current_gate_failures"].split(";") if item]
                if not service_pass:
                    failures.append("service_retention_floor")
                if not attainment_pass:
                    failures.append("target_attainment_floor")
                current_pass = bool(base["current_experience_gates_pass"])
                resource_pass = (base["energy_cap_pass"] and base["budget_pass"]
                                 if window_type == "season" else True)
                diagnostic_pass = bool(current_pass and service_pass and attainment_pass and resource_pass)
                row = dict(base)
                row.update({
                    "service_floor_pct": service_pct,
                    "service_floor_person_c_h": service_floor,
                    "service_floor_pass": bool(service_pass),
                    "service_floor_gap_person_c_h": (service - service_floor
                                                      if pd.notna(service) and pd.notna(service_floor) else np.nan),
                    "attainment_floor_pct": attainment_pct,
                    "attainment_floor_fraction": attainment_floor,
                    "attainment_floor": attainment_floor,
                    "attainment_floor_pass": bool(attainment_pass),
                    "attainment_floor_gap_fraction": (attainment - attainment_floor
                                                      if pd.notna(attainment) else np.nan),
                    "diagnostic_pass": diagnostic_pass,
                    "failed_gates": ";".join(failures),
                    "coverage_gate_gap_fraction": (metric["effective_coverage"] - SETTINGS["minimum_coverage"]
                                                    if pd.notna(metric["effective_coverage"]) else np.nan),
                    "mean_drop_gate_gap_c": (metric["mean_useful_drop_c"] - SETTINGS["minimum_mean_drop_c"]
                                             if pd.notna(metric["mean_useful_drop_c"]) else np.nan),
                    "worsened_gate_margin_fraction": (SETTINGS["maximum_worsened_fraction"] - metric["worsened_fraction"]
                                                      if pd.notna(metric["worsened_fraction"]) else np.nan),
                    "runtime_gate_margin_h": SETTINGS["maximum_daily_runtime_h"] - base["max_daily_runtime_h"],
                    "energy_cap_shortfall_kwh": (max(0., -base["energy_cap_margin_kwh"])
                                                 if pd.notna(base["energy_cap_margin_kwh"]) else np.nan),
                    "budget_shortfall_usd": (max(0., -base["budget_margin_usd"])
                                            if pd.notna(base["budget_margin_usd"]) else np.nan),
                })
                rows.append(row)
    return rows


def _matched_zone_gap_rows(venue_id, policies, frames, support, masks, *, window_type,
                           scenario_id, scenario_label, start, end, support_basis):
    full = frames["full"]
    full_mask = masks["full"]
    full_rows = full.loc[full_mask].copy().reset_index(drop=True)
    full_rows["matched_common_support"] = support[full_mask]
    keys = ["timestamp_local", "zone_id"]
    full_fields = full_rows[keys + ["matched_common_support", "person_hours", "service_person_c_h",
                                   "target_met_person_hours", "set_domain_valid"]].rename(columns={
        "person_hours": "full_person_hours",
        "service_person_c_h": "full_service_person_c_h",
        "target_met_person_hours": "full_target_met_person_hours",
        "set_domain_valid": "full_individually_evaluable",
    })
    parts = []
    for role, policy in policies.items():
        frame, mask = frames[role], masks[role]
        part = frame.loc[mask].copy().reset_index(drop=True)
        part["matched_common_support"] = support[mask]
        fields = part[keys + ["matched_common_support", "person_hours", "service_person_c_h",
                             "target_met_person_hours", "set_domain_valid", "on", "energy_kwh", "water_l"]].rename(columns={
            "person_hours": "policy_person_hours",
            "service_person_c_h": "policy_service_person_c_h",
            "target_met_person_hours": "policy_target_met_person_hours",
            "set_domain_valid": "policy_individually_evaluable",
            "on": "equipment_on",
            "energy_kwh": "policy_energy_kwh",
            "water_l": "policy_water_l",
        })
        joined = fields.merge(full_fields, on=keys + ["matched_common_support"],
                              how="left", validate="one_to_one")
        common = joined.matched_common_support.to_numpy(dtype=bool)
        valid_service = common & joined.full_service_person_c_h.notna().to_numpy() & joined.policy_service_person_c_h.notna().to_numpy()
        joined["service_gap_person_c_h"] = np.where(
            valid_service, joined.full_service_person_c_h - joined.policy_service_person_c_h, np.nan)
        joined["full_unmet_target_person_hours"] = np.where(
            common, joined.full_person_hours - joined.full_target_met_person_hours, np.nan)
        joined["policy_unmet_target_person_hours"] = np.where(
            common, joined.policy_person_hours - joined.policy_target_met_person_hours, np.nan)
        joined["target_met_gap_person_hours_policy_minus_full"] = np.where(
            common, joined.policy_target_met_person_hours - joined.full_target_met_person_hours, np.nan)
        joined["unmet_gap_person_hours_policy_minus_full"] = np.where(
            common, joined.policy_unmet_target_person_hours - joined.full_unmet_target_person_hours, np.nan)
        joined["full_unknown_person_hours"] = np.where(common, 0., joined.full_person_hours)
        joined["policy_unknown_person_hours"] = np.where(common, 0., joined.policy_person_hours)
        joined["policy_individual_unevaluable_person_hours"] = np.where(
            joined.policy_individually_evaluable.to_numpy(dtype=bool), 0., joined.policy_person_hours)
        joined["policy_common_support_excluded_person_hours"] = np.where(
            common | ~joined.policy_individually_evaluable.to_numpy(dtype=bool), 0., joined.policy_person_hours)
        joined.insert(0, "venue_id", venue_id)
        joined.insert(1, "window_type", window_type)
        joined.insert(2, "scenario_id", scenario_id)
        joined.insert(3, "scenario_label", scenario_label)
        joined.insert(4, "window_start", start)
        joined.insert(5, "window_end", end)
        joined.insert(6, "support_basis", support_basis)
        joined.insert(7, "matched_role", role)
        joined.insert(8, "policy_id", policy["policy_id"])
        joined.insert(9, "policy_label", policy["label"])
        parts.append(joined)
    return parts


def _make_figures(policy_table, hot_data, figures_dir, matched_requirements, hot_table):
    """Present policy choice and matched diagnostics on a shared print style."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    venues = list(policy_table.venue_id.drop_duplicates())
    city_names = {"abu_dhabi_amphitheatre": "Abu Dhabi amphitheatre",
                  "miami_station": "Miami station"}
    fig, axes = plt.subplots(2, len(venues), figsize=(12.8, 8.8),
                             gridspec_kw={"height_ratios": [2.75, 1.45]}, squeeze=False)
    fig.subplots_adjust(left=.115, right=.975, top=.845, bottom=.15, wspace=.34, hspace=.73)
    for column, venue_id in enumerate(venues):
        ax = axes[0, column]
        group = policy_table.loc[policy_table.venue_id.eq(venue_id)]
        limits = LIMITS[venue_id]
        infeasible, eligible = group.loc[~group.eligible], group.loc[group.eligible]
        ax.scatter(infeasible.energy_kwh / 1000., infeasible.service_person_c_h / 1000.,
                   s=26, color="#C9D3DA", edgecolor="white", linewidth=.4, zorder=2)
        if not eligible.empty:
            ax.scatter(eligible.energy_kwh / 1000., eligible.service_person_c_h / 1000.,
                       s=44, color=COLORS["B"], edgecolor="white", linewidth=.65, zorder=3)
            front = eligible.loc[eligible.pareto]
            ax.scatter(front.energy_kwh / 1000., front.service_person_c_h / 1000.,
                       marker="D", s=76, facecolors="none", edgecolors=COLORS["warning"],
                       linewidth=1.15, zorder=4)
            selected = eligible.loc[eligible.recommended]
            if not selected.empty:
                ax.scatter(selected.energy_kwh / 1000., selected.service_person_c_h / 1000.,
                           marker="*", s=220, c=COLORS["C"], edgecolor=COLORS["ink"],
                           linewidth=.6, zorder=6)
                chosen = selected.iloc[0]
                ax.annotate(f"{chosen.policy_id} · {chosen.effective_coverage:.0%} coverage",
                            xy=(chosen.energy_kwh / 1000., chosen.service_person_c_h / 1000.),
                            xytext=(25, 18), textcoords="offset points", fontsize=8.2,
                            color=COLORS["ink"], va="bottom",
                            arrowprops={"arrowstyle": "-", "color": COLORS["muted"], "lw": .65},
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=7)
        cap = limits["energy_cap_kwh"] / 1000.
        ax.axvline(cap, color=COLORS["warning"], linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
        ax.text(cap, .985, f"  {cap:g} MWh cap", transform=ax.get_xaxis_transform(),
                color=COLORS["warning"], fontsize=8, va="top", ha="left")
        panel_label(ax, chr(97 + column), city_names.get(venue_id, venue_id.replace("_", " ").title()))
        ax.set(xlabel="Full-season electricity (MWh)",
               ylabel="Useful service (10³ person·°C·h)", ylim=(0, None))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=.06, y=.16)
        style_axes(ax, grid="both")
        if eligible.empty:
            ax.text(.97, .08, "No default-feasible policy", transform=ax.transAxes,
                    ha="right", va="bottom", color=COLORS["warning"], fontsize=8.5)

        panel = axes[1, column]
        req = matched_requirements.loc[
            matched_requirements.venue_id.eq(venue_id)
            & matched_requirements.window_type.eq("season")
            & matched_requirements.scenario_id.eq("season")]
        roles = ["off", "full", "occupied", "busy50"]
        role_names = {"off": "Off", "full": "Full-on", "occupied": "Occupied", "busy50": "Busy50"}
        combos = [(service_pct, attainment_pct)
                  for service_pct in MATCHED_SERVICE_FLOORS_PCT
                  for attainment_pct in MATCHED_ATTAINMENT_FLOORS_PCT]
        matrix = np.zeros((len(roles), len(combos)))
        role_labels = []
        for i, role in enumerate(roles):
            role_rows = req.loc[req.matched_role.eq(role)]
            role_labels.append(role_names[role] if role_rows.empty else
                               f"{role_names[role]} · {role_rows.iloc[0].energy_kwh:,.0f} kWh")
            for j, (service_pct, attainment_pct) in enumerate(combos):
                match = role_rows.loc[role_rows.service_floor_pct.eq(service_pct)
                                      & role_rows.attainment_floor_pct.eq(attainment_pct)]
                if not match.empty:
                    matrix[i, j] = float(bool(match.iloc[0].diagnostic_pass))
        panel.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=1,
                     cmap=matplotlib.colors.ListedColormap(["#EEF2F5", COLORS["B"]]))
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                panel.text(j, i, "✓" if matrix[i, j] else "×", ha="center", va="center",
                           color="white" if matrix[i, j] else "#90A0AC", fontsize=9, weight="semibold")
        panel.set(yticks=np.arange(len(roles)), yticklabels=role_labels,
                  xticks=np.arange(len(combos)),
                  xticklabels=[str(attainment) for _, attainment in combos],
                  xlabel="Target-attainment floor (%)")
        panel.tick_params(axis="both", which="both", length=0, labelsize=8)
        panel.set_xticks(np.arange(-.5, len(combos), 1), minor=True)
        panel.set_yticks(np.arange(-.5, len(roles), 1), minor=True)
        panel.grid(which="minor", color="white", linewidth=1.25)
        for edge in np.arange(2.5, len(combos) - .5, 3):
            panel.axvline(edge, color="white", linewidth=4)
        for index, service in enumerate(MATCHED_SERVICE_FLOORS_PCT):
            panel.text(1 + 3 * index, 1.045, f"≥{service}% service", ha="center", va="bottom",
                       transform=panel.get_xaxis_transform(), fontsize=8, color=COLORS["muted"])
        for spine in panel.spines.values():
            spine.set_visible(False)
        panel.set_title(f"({chr(97 + len(venues) + column)})  Matched-policy requirement diagnostics",
                        loc="left", fontsize=9.5, pad=32)

    handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor="#C9D3DA", markeredgecolor="white",
               markersize=6, label="Fails default constraints"),
        Line2D([], [], marker="o", color="none", markerfacecolor=COLORS["B"], markeredgecolor="white",
               markersize=6, label="Default-feasible"),
        Line2D([], [], marker="D", color="none", markerfacecolor="none", markeredgecolor=COLORS["warning"],
               markersize=6, label="Feasible Pareto set"),
        Line2D([], [], marker="*", color="none", markerfacecolor=COLORS["C"], markeredgecolor=COLORS["ink"],
               markersize=10, label="Selected policy"),
        Patch(facecolor=COLORS["B"], label="Diagnostic pass"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.54, .057), ncol=5, fontsize=8)
    finish_figure(fig, "Policy choice under resource constraints",
                  "Full-season policy comparison and matched service requirements")
    fig.text(.06, .028, "Diagnostic thresholds are planning assumptions. SET targets do not establish heat safety.",
             fontsize=8, color=COLORS["muted"])
    save_figure(fig, figures_dir / "q4_tradeoff.png")
    plt.close(fig)
    _plot_schedule(hot_data, figures_dir)
    _plot_public_efficiency(hot_table, figures_dir)


def plot_energy_service_frontier(epsilon_table, figures_dir):
    """Plot the best service at each electricity cap with other limits held fixed."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    apply_style()
    panels = list(epsilon_table.groupby("venue_id", sort=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(12.2, 4.8), squeeze=False)
    fig.subplots_adjust(left=.08, right=.975, top=.80, bottom=.22, wspace=.29)
    city_names = {"abu_dhabi_amphitheatre": "Abu Dhabi amphitheatre", "miami_station": "Miami station"}
    for index, (ax, (venue_id, rows)) in enumerate(zip(axes[0], panels)):
        default = rows.default_cap_kwh.iloc[0]
        feasible = rows.loc[rows.feasible].sort_values("energy_cap_kwh")
        before = feasible.loc[feasible.energy_cap_kwh.le(default)]
        after = feasible.loc[feasible.energy_cap_kwh.ge(default)]
        ax.step(before.energy_cap_kwh / 1000., before.service_person_c_h / 1000., where="post",
                color=COLORS["B"], lw=2.1, zorder=3)
        ax.step(after.energy_cap_kwh / 1000., after.service_person_c_h / 1000., where="post",
                color=COLORS["muted"], linestyle=(0, (4, 3)), lw=1.6, zorder=2)
        ax.axvline(default / 1000., color=COLORS["warning"], lw=1.1, ls=(0, (2, 3)))
        ax.text(default / 1000., .98, f"  {default / 1000.:g} MWh", fontsize=8,
                transform=ax.get_xaxis_transform(), va="top", color=COLORS["warning"])
        if not feasible.empty:
            jumps = feasible.loc[feasible.service_person_c_h.diff().fillna(1).gt(EPS)]
            jump_colors = np.where(jumps.energy_cap_kwh.le(default), COLORS["B"], COLORS["muted"])
            ax.scatter(jumps.energy_cap_kwh / 1000., jumps.service_person_c_h / 1000.,
                       color=jump_colors, edgecolor="white", linewidth=.55, s=29, zorder=4)
            first = feasible.energy_cap_kwh.iloc[0] / 1000.
            ax.axvspan(0, first, color="#F0F3F5", zorder=0)
            ax.text(first / 2., .48, "No feasible\npolicy", ha="center", va="center",
                    fontsize=8.2, color=COLORS["muted"], transform=ax.get_xaxis_transform())
            ax.set_xlim(0, 1.08 * max(default / 1000., jumps.energy_cap_kwh.max() / 1000.))
        else:
            ax.text(.5, .45, "No feasible policy at tested caps", ha="center", fontsize=9,
                    color=COLORS["muted"], transform=ax.transAxes)
        current = feasible.loc[feasible.energy_cap_kwh.eq(default)]
        if not current.empty:
            ax.scatter(current.energy_cap_kwh / 1000., current.service_person_c_h / 1000., marker="*",
                       s=190, color=COLORS["C"], edgecolor=COLORS["ink"], linewidth=.6, zorder=5)
        ax.set(xlabel="Full-season electricity cap (MWh)", ylabel="Best useful service (10³ person·°C·h)",
               ylim=(0, None))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.margins(y=.15)
        panel_label(ax, chr(97 + index), city_names.get(venue_id, venue_id.replace("_", " ").title()))
        style_axes(ax, grid="both")
    handles = [Line2D([], [], color=COLORS["B"], lw=2, label="Within default cap"),
               Line2D([], [], color=COLORS["muted"], ls=(0, (4, 3)), label="Relaxed energy cap"),
               Line2D([], [], color=COLORS["warning"], ls=(0, (2, 3)), label="Default cap"),
               Line2D([], [], marker="*", color="none", markerfacecolor=COLORS["C"],
                      markeredgecolor=COLORS["ink"], markersize=10, label="Best at default cap")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .045), ncol=4)
    finish_figure(fig, "Energy–service frontier", "Maximum useful service as the energy limit changes; all other constraints fixed")
    save_figure(fig, Path(figures_dir) / "q4_pareto_curve.png")
    plt.close(fig)


def _plot_schedule(hot_data, figures_dir):
    """Use venue columns and common visual encodings for the seven replays."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    apply_style()
    names = {"base": "Baseline arrivals", "peak_17": "Arrival peak at 17:00",
             "peak_19": "Arrival peak at 19:00", "dwell_12min": "12-minute dwell",
             "heat_plus2": "+2°C at fixed humidity ratio"}
    venues = list(hot_data)
    n_rows = max(len(cases) for cases in hot_data.values())
    fig, axes = plt.subplots(n_rows, len(venues), figsize=(12.8, 2.0 * n_rows + 1.55), squeeze=False)
    fig.subplots_adjust(left=.12, right=.98, top=.81, bottom=.075, hspace=.96, wspace=.39)
    fig.text(.12, .89, "ABU DHABI AMPHITHEATRE", fontsize=10, color=COLORS["A"], weight="semibold")
    if len(venues) > 1:
        fig.text(.62, .89, "MIAMI STATION", fontsize=10, color=COLORS["A"], weight="semibold")
    panel_index = 0
    for column, venue_id in enumerate(venues):
        for row, (case_id, item) in enumerate(hot_data[venue_id].items()):
            ax = axes[row, column]
            dates, ctx = item["hot_dates"], item["ctx"]
            policy = item["schedule_policy"]
            frame = item["frames"][policy["policy_id"]]
            full = item["frames"][item["full_policy"]["policy_id"]]
            in_window = pd.to_datetime(frame.timestamp_local).dt.date.isin(dates) & frame.active
            subset = frame.loc[in_window].copy()
            subset["matched_common_support"] = item["support"][in_window.to_numpy()]
            full_part = full.loc[in_window.to_numpy(), ["timestamp_local", "zone_id", "service_person_c_h"]].rename(
                columns={"service_person_c_h": "full_service_person_c_h"})
            subset = subset.merge(full_part, on=["timestamp_local", "zone_id"], how="left", validate="one_to_one")
            support = subset.matched_common_support.to_numpy(dtype=bool)
            subset["relative_full_service_gap_person_c_h"] = np.where(
                support, subset.full_service_person_c_h - subset.service_person_c_h, np.nan)
            subset["unknown"] = (~support) & subset.person_hours.gt(0)
            subset["unmet"] = support & (subset.person_hours - subset.target_met_person_hours).gt(1e-8)
            times = pd.DatetimeIndex(subset.timestamp_local.drop_duplicates())
            zones = ctx["venue"]["zones"]

            def matrix(field):
                return subset.pivot(index="zone_id", columns="timestamp_local", values=field).loc[zones, times]

            ax.imshow(matrix("on").to_numpy(dtype=int), aspect="auto", interpolation="nearest",
                      cmap=matplotlib.colors.ListedColormap(["#EDF2F5", COLORS["A"]]), vmin=0, vmax=1)
            for field, marker, color, size in [("unmet", ".", COLORS["C"], 17),
                                                ("unknown", "x", COLORS["unknown"], 17)]:
                iy, ix = np.where(matrix(field).to_numpy())
                ax.scatter(ix, iy, marker=marker, s=size, color=color, linewidths=.85, zorder=3)
            gap_matrix = matrix("relative_full_service_gap_person_c_h").to_numpy(dtype=float)
            iy, ix = np.where(gap_matrix > EPS)
            if len(ix):
                ax.scatter(ix, iy, marker="o", s=np.clip(14 + 3 * np.sqrt(gap_matrix[iy, ix]), 14, 70),
                           facecolors="none", edgecolors=COLORS["warning"], linewidths=.9, zorder=4)
            starts = [0] + [i for i in range(1, len(times)) if times[i].date() != times[i - 1].date()]
            ends = starts[1:] + [len(times)]
            middle = [(i + j - 1) / 2 for i, j in zip(starts, ends)]
            # Three date groups retain the actual local-hour span without 51 tiny tick labels.
            date_labels = [f"{times[i]:%b %d}\n{times[i]:%H}–{times[j - 1]:%H} h" for i, j in zip(starts, ends)]
            ax.set_xticks(middle, date_labels, fontsize=8)
            ax.set_yticks(np.arange(len(zones)), [zone.capitalize() for zone in zones], fontsize=8)
            ax.tick_params(axis="both", which="both", length=0, pad=5)
            for i in starts[1:]:
                ax.axvline(i - .5, color="white", linewidth=2.3)
            for edge in np.arange(.5, len(zones) - .5):
                ax.axhline(edge, color="white", linewidth=.7)
            for spine in ax.spines.values():
                spine.set_visible(False)
            gap_total = subset.loc[support, "relative_full_service_gap_person_c_h"].sum()
            panel_label(ax, chr(97 + panel_index), names.get(case_id, case_id))
            ax.set_title(f"({chr(97 + panel_index)})  {names.get(case_id, case_id)}", loc="left", fontsize=9.5, pad=24)
            ax.text(0, 1.04, f"Service gap vs full-on: {gap_total:,.0f} person·°C·h", fontsize=8,
                    color=COLORS["muted"], transform=ax.transAxes, va="bottom")
            panel_index += 1
        for unused_row in range(len(hot_data[venue_id]), n_rows):
            axes[unused_row, column].axis("off")
    handles = [Patch(facecolor=COLORS["A"], label="Equipment on"),
               Patch(facecolor="#EDF2F5", edgecolor="#CAD5DC", label="Equipment off"),
               Line2D([], [], color=COLORS["C"], marker=".", linestyle="None", markersize=7,
                      label="Visitor time above target"),
               Line2D([], [], color=COLORS["unknown"], marker="x", linestyle="None", markersize=5,
                      label="Occupied time unevaluable"),
               Line2D([], [], color=COLORS["warning"], marker="o", markerfacecolor="none", linestyle="None",
                      markersize=7, label="Service loss vs full-on")]
    unused = [axes[row, col] for col, vid in enumerate(venues)
              for row in range(len(hot_data[vid]), n_rows)]
    if unused:
        key = unused[-1]
        key.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=8.5, labelspacing=.7)
        key.text(0, -.30, "Circle area increases with the service gap.\nEach cell represents one local hour and one zone.",
                 transform=key.transAxes, fontsize=8, color=COLORS["muted"], va="bottom", linespacing=1.6)
    else:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .0), ncol=3)
    finish_figure(fig, "Hot-period operating schedule",
                  "Frozen Busy50 control replayed across occupancy and heat scenarios")
    fig.text(.06, .015, "Unevaluable exposure remains unknown; these replays do not establish heat safety.",
             fontsize=8, color=COLORS["muted"])
    save_figure(fig, Path(figures_dir) / "q4_schedule.png")
    plt.close(fig)


def _plot_public_efficiency(hot_table, figures_dir):
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    apply_style()
    venue_id = "abu_dhabi_amphitheatre"
    group = hot_table.loc[hot_table.venue_id.eq(venue_id)
                          & hot_table.scenario_id.eq("base")
                          & hot_table.policy_id.isin(["P000", "P010", "P011"])]
    group = group.set_index("policy_id").loc[["P000", "P010", "P011"]]
    labels = ["Off\nP000", "Full-on\nP010", "Busy50\nP011"]
    colors = [COLORS["Off"], COLORS["A"], COLORS["B"]]
    x = np.arange(len(labels))
    efficiency = group.window_efficiency_person_c_h_per_kwh.to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.4))
    fig.subplots_adjust(left=.085, right=.98, top=.79, bottom=.25, wspace=.32)
    ax = axes[0]
    valid = np.isfinite(efficiency)
    bars = ax.bar(x[valid], efficiency[valid], color=np.asarray(colors)[valid], width=.55,
                  edgecolor="white", linewidth=.8, zorder=3)
    ax.bar_label(bars, fmt="%.1f", padding=5, fontsize=10, fontweight="semibold", color=COLORS["ink"])
    ax.text(x[0], .15, "Undefined", ha="center", va="bottom", color=COLORS["muted"], fontsize=8)
    ax.set(xlim=(-.6, 2.6), xticks=x, xticklabels=labels,
           ylabel="Useful service per comparable kWh\n(person·°C·h / kWh)", ylim=(0, max(efficiency[valid]) * 1.25))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    panel_label(ax, "a", "Energy efficiency")
    style_axes(ax)
    ax = axes[1]
    met = group.window_target_met_person_hours.to_numpy(dtype=float)
    unmet = group.window_unmet_target_person_hours.to_numpy(dtype=float)
    unknown = group.window_unknown_person_hours.to_numpy(dtype=float)
    ax.bar(x, met, color=COLORS["B"], width=.55, edgecolor="white", linewidth=.6, zorder=3)
    ax.bar(x, unmet, bottom=met, color=COLORS["C"], width=.55, edgecolor="white", linewidth=.6, zorder=3)
    ax.bar(x, unknown, bottom=met + unmet, color=COLORS["unknown"], width=.55,
           edgecolor="white", linewidth=.6, hatch="///", zorder=3)
    max_total = float(np.max(met + unmet + unknown))
    ax.set_ylim(0, max_total * 1.22 if max_total > 0 else 1)
    for index, row in enumerate(group.itertuples()):
        total = met[index] + unmet[index] + unknown[index]
        ax.text(x[index], total + max_total * .035, f"{row.window_energy_kwh:.1f} kWh",
                ha="center", va="bottom", fontsize=8.5, weight="semibold", color=COLORS["ink"])
    ax.set(xticks=x, xticklabels=labels, ylabel="Visitor exposure (person-hours)")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    panel_label(ax, "b", "Comfort and unknown exposure")
    style_axes(ax)
    handles = [Patch(facecolor=COLORS["B"], label="Meets modeled 26°C target"),
               Patch(facecolor=COLORS["C"], label="Above modeled target"),
               Patch(facecolor=COLORS["unknown"], edgecolor="white", hatch="///", label="Unknown / outside common support")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .10), ncol=3, fontsize=8)
    start, end = group.hot_window_start.iloc[0], group.hot_window_end.iloc[0]
    finish_figure(fig, "Cooling efficiency and visitor exposure",
                  f"Abu Dhabi · {start} to {end} · matched Off, Full-on and Busy50 alternatives")
    fig.text(.06, .04, "Above-bar labels show full-window electricity. Efficiency uses comparable-hour electricity; Off has a zero denominator.",
             fontsize=7.8, color=COLORS["muted"])
    save_figure(fig, Path(figures_dir) / "q5_per_kwh.png")
    plt.close(fig)


def _heated_weather(weather, venue, delta_c):
    """Perturb dry bulb at fixed absolute moisture; recompute psychrometrics."""
    changed = weather.copy(deep=True)
    rows = changed.site_id.eq(venue["weather_site"])
    selected = changed.loc[rows]
    temperatures = selected.air_temperature_C.to_numpy(dtype=float)
    rh = selected.relative_humidity_pct.to_numpy(dtype=float)
    pressure = selected.surface_pressure_Pa.to_numpy(dtype=float)
    humidity = [q3.humidity_ratio(t, r, p) for t, r, p in zip(temperatures, rh, pressure)]
    warmer = temperatures + float(delta_c)
    changed.loc[rows, "air_temperature_C"] = warmer
    changed.loc[rows, "relative_humidity_pct"] = q3.rh_from_t_w(warmer, humidity, pressure)
    changed.loc[rows, "wet_bulb_temperature_C"] = [
        float(q3.psychrolib.GetTWetBulbFromHumRatio(float(t), float(w), float(p)))
        for t, w, p in zip(warmer, humidity, pressure)]
    return changed


def _hot_window_replay(venues, weather, base_contexts, policies_by_venue, busy_by_venue,
                       policy_tables, base_frames):
    rows, zone_rows, hot_data = [], [], {}
    case_data = {}
    for venue in venues:
        venue_id = venue["id"]
        base_ctx = base_contexts[venue_id]
        hot_dates = _hottest_consecutive_dates(base_ctx["weather"].local_time, base_ctx["t"],
                                               base_ctx["active"], month=8, n_days=3)
        selected_id = _policy_selection(policy_tables[venue_id])
        replay_policies = _policy_rows_for_replay(policies_by_venue[venue_id], selected_id)
        hot_data[venue_id] = {}
        for scenario_id, scenario_label, scenario_venue in _replay_scenarios(venue):
            scenario_weather = (_heated_weather(weather, scenario_venue, scenario_venue["weather_temperature_delta_c"])
                                if "weather_temperature_delta_c" in scenario_venue else weather)
            ctx = base_ctx if scenario_id == "base" else q3.build_context(scenario_venue, weather=scenario_weather)
            frames, schedules = {}, {}
            for policy in replay_policies:
                if scenario_id == "base":
                    frame = base_frames[venue_id][policy["policy_id"]]
                    on = frame.on.to_numpy().reshape(ctx["n"].shape)
                else:
                    frame, on = _evaluate_policy(ctx, policy, busy_by_venue[venue_id])
                frames[policy["policy_id"]] = frame
                schedules[policy["policy_id"]] = on
            case_data[(venue_id, scenario_id)] = {
                "ctx": ctx, "frames": frames, "schedules": schedules,
                "policies": replay_policies, "hot_dates": hot_dates,
                "scenario_label": scenario_label,
            }
    hot_dates_by_venue = {vid: item["hot_dates"] for (vid, _), item in case_data.items()}
    common_by_venue = {}
    for venue_id in hot_dates_by_venue:
        frames = [frame for (vid, _), case in case_data.items() if vid == venue_id
                  for frame in case["frames"].values()]
        common = q3.common_support(frames)
        dates = hot_dates_by_venue[venue_id]
        sample = frames[0]
        in_window = pd.to_datetime(sample.timestamp_local).dt.date.isin(dates).to_numpy()
        common_by_venue[venue_id] = common & in_window
        if not common_by_venue[venue_id].any():
            raise ValueError(f"No common valid zone-hours in hot window at {venue_id}.")

    for (venue_id, scenario_id), case in case_data.items():
        ctx, dates = case["ctx"], case["hot_dates"]
        hot_data[venue_id][scenario_id] = {
            "ctx": ctx, "frames": case["frames"], "hot_dates": dates,
            "scenario_label": case["scenario_label"],
            "support": common_by_venue[venue_id],
            # Only the busy-hour rule is frozen using June–July. Seasonal policy
            # selection uses the full weather period, so this is retrospective.
            "schedule_policy": next(p for p in case["policies"]
                                    if p["deployment_key"] == "A:65%" and p["schedule"] == "busy50"),
            "full_policy": next(p for p in case["policies"]
                                if p["deployment_key"] == "A:65%" and p["schedule"] == "full"),
        }
        support = common_by_venue[venue_id]
        for policy in case["policies"]:
            frame = case["frames"][policy["policy_id"]]
            active = frame.loc[frame.active]
            season_energy = float(active.energy_kwh.sum())
            season_water = float(active.water_l.sum())
            row = _summary_row(ctx, policy, frame, support,
                               scenario_id=scenario_id, scenario_label=case["scenario_label"],
                               hot_dates=dates, season_energy=season_energy, season_water=season_water)
            row["season_recommended"] = policy["policy_id"] == _policy_selection(policy_tables[venue_id])
            rows.append(row)
            in_window = pd.to_datetime(frame.timestamp_local).dt.date.isin(dates).to_numpy() & frame.active.to_numpy()
            zone_part = frame.loc[in_window].copy()
            zone_part["scenario_id"] = scenario_id
            zone_part["scenario"] = case["scenario_label"]
            zone_part["policy_label"] = policy["label"]
            zone_part["hot_common_support"] = support[in_window]
            zone_rows.append(zone_part)
    return pd.DataFrame(rows), pd.concat(zone_rows, ignore_index=True), hot_data


def _sweep_tables(policy_table):
    epsilon_rows, coverage_rows = [], []
    for venue_id, group in policy_table.groupby("venue_id", sort=False):
        limits = LIMITS[venue_id]
        max_energy = max(float(group.energy_kwh.max()), limits["energy_cap_kwh"])
        caps = np.unique(np.r_[np.linspace(0., max_energy, 121), limits["energy_cap_kwh"], group.energy_kwh])
        pre_energy = group.loc[_feasible_mask(group, limits, energy_cap=max_energy)]
        for cap in caps:
            eligible = pre_energy.loc[pre_energy.energy_kwh.le(cap + EPS)]
            winner = eligible.sort_values(
                ["service_person_c_h", "effective_coverage", "energy_kwh", "season_cost_usd", "policy_id"],
                ascending=[False, False, True, True, True], kind="stable").head(1)
            epsilon_rows.append({
                "venue_id": venue_id, "energy_cap_kwh": float(cap),
                "default_cap_kwh": limits["energy_cap_kwh"],
                "default_compliant_cap": cap <= limits["energy_cap_kwh"] + EPS,
                "feasible": not winner.empty,
                "winner_policy_id": winner.policy_id.iloc[0] if not winner.empty else "",
                "service_person_c_h": winner.service_person_c_h.iloc[0] if not winner.empty else np.nan,
                "winner_default_eligible": bool(not winner.empty and winner.eligible.iloc[0]),
                "is_default_winner": bool(not winner.empty and winner.recommended.iloc[0]),
            })
        # Scan one explicit experience threshold while holding all other default constraints.
        for threshold in (0.25, 0.35, 0.50, 0.65, 0.75, 0.90, 1.0):
            eligible = group.loc[_feasible_mask(group, limits, minimum_coverage=threshold)]
            winner = eligible.sort_values(
                ["service_person_c_h", "effective_coverage", "energy_kwh", "season_cost_usd", "policy_id"],
                ascending=[False, False, True, True, True], kind="stable").head(1)
            coverage_rows.append({
                "venue_id": venue_id, "minimum_effective_coverage": threshold,
                "feasible": not winner.empty,
                "winner_policy_id": winner.policy_id.iloc[0] if not winner.empty else "",
                "service_person_c_h": winner.service_person_c_h.iloc[0] if not winner.empty else np.nan,
            })
        services = [row["service_person_c_h"] for row in epsilon_rows if row["venue_id"] == venue_id and row["feasible"]]
        assert all(b + EPS >= a for a, b in zip(services, services[1:])), "Energy-cap sweep must be nondecreasing."
    return pd.DataFrame(epsilon_rows), pd.DataFrame(coverage_rows)


def _self_checks(policy_table, policies_by_venue, frames_by_venue, busy_by_venue, base_contexts):
    """Small regression and edge checks for support, triggers, and feasibility."""
    for venue_id, group in policy_table.groupby("venue_id", sort=False):
        assert not group.loc[~group.eligible, "pareto"].any()
        limits = LIMITS[venue_id]
        assert group.loc[group.eligible, "energy_kwh"].le(limits["energy_cap_kwh"] + EPS).all()
        assert group.loc[group.recommended, "eligible"].all()
        ids = group.set_index("policy_id")
        assert ids.loc["P010", "deployment_key"] == "A:65%" and ids.loc["P010", "schedule"] == "full"
        assert ids.loc["P011", "deployment_key"] == "A:65%" and ids.loc["P011", "schedule"] == "busy50"
        assert ids.loc["P012", "deployment_key"] == "A:65%" and ids.loc["P012", "schedule"] == "hot30"
        base_rows = ids.reindex(["P000", "P001", "P002", "P003"])
        if not base_rows.q3_support_person_hours.isna().any():
            assert np.allclose(base_rows.q3_support_person_hours, base_rows.q3_support_person_hours.iloc[0])
        for policy in policies_by_venue[venue_id]:
            if policy["schedule"] != "occupied":
                continue
            ctx = base_contexts[venue_id]
            on = frames_by_venue[venue_id][policy["policy_id"]].on.to_numpy().reshape(ctx["n"].shape)
            expected = ctx["active"][:, None] & (ctx["n_start"] >= 1.0) & (np.asarray(policy["units"])[None, :] > 0)
            assert np.array_equal(on, expected), "Occupied rule must use zone N_start >= 1."
        base_venue = base_contexts[venue_id]["venue"]
        if venue_id == "abu_dhabi_amphitheatre":
            assert int(np.argmax(_peak_shifted_venue(base_venue, -1)["arrivals_per_hour"])) == 17
            assert int(np.argmax(_peak_shifted_venue(base_venue, 1)["arrivals_per_hour"])) == 19
        else:
            assert _replay_scenarios(base_venue)[1][2]["dwell_minutes"] == 12.0

    test_ctx = {
        "active": np.ones(4, dtype=bool), "hour": np.arange(4),
        "n": np.ones((4, 1)), "n_start": np.array([[0.], [1.], [0.], [1.]]),
        "set0": np.array([[29.], [29.], [31.], [31.]]),
        "valid0": np.array([[False], [False], [True], [False]]),
    }
    hot_on, unknown = _policy_schedule(test_ctx, {"schedule": "hot30", "units": [1]}, np.zeros((24, 1), bool))
    assert np.array_equal(hot_on[:, 0], [False, True, True, True])
    assert np.array_equal(unknown[:, 0], [True, True, False, True])
    assert not _feasible_mask(pd.DataFrame([{
        "season_cost_usd": 1., "energy_kwh": 2201., "effective_coverage": .5,
        "mean_useful_drop_c": .5, "worsened_fraction": 0., "max_daily_runtime_h": 1,
        "service_person_c_h": 1., "target_attainment_fraction": 0.1,
        "evaluable_person_fraction": 1.,
    }]), LIMITS["abu_dhabi_amphitheatre"]).iloc[0]

    sample_times = pd.date_range("2025-08-01", periods=7 * 24, freq="h")
    sample_active = np.asarray(sample_times.hour.isin([10, 11]), dtype=bool)
    sample_t = np.full(len(sample_times), 30.)
    dates = _hottest_consecutive_dates(sample_times, sample_t, sample_active, month=8, n_days=3)
    assert dates == [date(2025, 8, 1), date(2025, 8, 2), date(2025, 8, 3)], "Ties choose earliest window."


def run(out, figures):
    """Run Q4 policy comparison and hot replay, writing only into supplied paths."""
    out, figures = Path(out), Path(figures)
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    weather = q3.load_weather()
    policy_tables, policies_by_venue, frames_by_venue = {}, {}, {}
    base_contexts, busy_by_venue = {}, {}
    policy_tables_all = []
    zone_ledgers = []

    for venue in q3.venues:
        venue_id = venue["id"]
        ctx = q3.build_context(venue, weather=weather)
        base_contexts[venue_id] = ctx
        busy_hours = _busy50_hours(ctx)
        busy_by_venue[venue_id] = busy_hours
        policies = policy_catalogue(ctx)
        policies_by_venue[venue_id] = policies
        frames, schedules = {}, {}
        for policy in policies:
            frame, on = _evaluate_policy(ctx, policy, busy_hours)
            frames[policy["policy_id"]] = frame
            schedules[policy["policy_id"]] = on
        frames_by_venue[venue_id] = frames
        all_support = q3.common_support(list(frames.values()))
        if not all_support.any():
            raise ValueError(f"No all-candidate valid comparison zone-hours at {venue_id}.")
        q3_policies = [frames[policy_id] for policy_id in ("P000", "P001", "P002", "P003")]
        q3_support = q3.common_support(q3_policies)
        table = _score_table(ctx, policies, frames, all_support, q3_support)
        table = _add_feasibility(table, LIMITS[venue_id])
        policy_tables[venue_id] = table
        policy_tables_all.append(table)

        ledger_ids = {"P000", "P001", "P002", "P003"}
        ledger_ids.update(p["policy_id"] for p in policies if p["deployment_key"] == "A:65%")
        selected = _policy_selection(table)
        if selected:
            ledger_ids.add(selected)
        for policy in policies:
            if policy["policy_id"] not in ledger_ids:
                continue
            frame = frames[policy["policy_id"]].copy()
            frame["policy_label"] = policy["label"]
            frame["common_policy_support"] = all_support
            frame["q3_original_support"] = q3_support
            frame["hot_trigger_unknown"] = frame.hot_trigger_unknown_person_hours.gt(0)
            zone_ledgers.append(frame)

    policy_table = pd.concat(policy_tables_all, ignore_index=True)
    _self_checks(policy_table, policies_by_venue, frames_by_venue, busy_by_venue, base_contexts)
    epsilon_table, coverage_table = _sweep_tables(policy_table)
    hot_table, hot_zone_ledger, hot_data = _hot_window_replay(
        q3.venues, weather, base_contexts, policies_by_venue, busy_by_venue,
        policy_tables, frames_by_venue)
    matched_requirements, matched_zone_gaps = _matched_comparison_tables(
        q3.venues, policies_by_venue, frames_by_venue, base_contexts, hot_data)

    policy_table.to_csv(out / "q4_policies.csv", index=False)
    _preference_sensitivity(policy_table).to_csv(out / "q4_preference_sensitivity.csv", index=False)
    _cost_sensitivity(policy_table).to_csv(out / "q4_cost_sensitivity.csv", index=False)
    _planning_assumptions().to_csv(out / "q4_assumptions.csv", index=False)
    epsilon_table.to_csv(out / "q4_epsilon_sweep.csv", index=False)
    coverage_table.to_csv(out / "q4_coverage_sweep.csv", index=False)
    pd.concat(zone_ledgers, ignore_index=True).to_csv(out / "q4_zone_ledger.csv", index=False)
    hot_table.to_csv(out / "q4_hot_replay.csv", index=False)
    hot_table.loc[hot_table.scenario_id.eq("heat_plus2")].to_csv(
        out / "q4_heat_sensitivity.csv", index=False)
    hot_zone_ledger.to_csv(out / "q4_hot_replay_zones.csv", index=False)
    matched_requirements.to_csv(out / "q4_matched_requirements.csv", index=False)
    matched_zone_gaps.to_csv(out / "q4_matched_zone_gaps.csv", index=False)
    _make_figures(policy_table, hot_data, figures, matched_requirements, hot_table)
    plot_energy_service_frontier(epsilon_table, figures)
    return policy_table


if __name__ == "__main__":
    run(ROOT / "results" / "revision", ROOT / "figures" / "revision")
