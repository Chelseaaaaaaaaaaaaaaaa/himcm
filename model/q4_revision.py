"""Reproducible Q4 policy comparison and hot-period replay on the shared Q3 model."""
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
except ImportError:  # Allow ``python model/q4_revision.py`` from the repo root.
    import q3


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
    "capital_usd": (150.0, 700.0, 1200.0),
    "electricity_usd_kwh": 0.20,
    "water_usd_l": 0.004,
    "maintenance_fraction": 0.03,
    "coverage_designs": (0.15, 0.35, 0.65, 1.0),
    "cooling_threshold_c": 0.5,
    "minimum_coverage": 0.25,
    "minimum_mean_drop_c": 0.4,
    "maximum_worsened_fraction": 0.005,
    "maximum_daily_runtime_h": 17,
    "hot_controller_set_c": 30.0,
}
LIMITS = {
    "abu_dhabi_amphitheatre": {"budget_usd": 10000.0, "energy_cap_kwh": 2200.0},
    "miami_station": {"budget_usd": 8500.0, "energy_cap_kwh": 4500.0},
}
SCHEDULES = ("full", "busy50", "hot30")
EPS = 1e-9


def _local_dates(ctx):
    return pd.to_datetime(ctx["weather"].local_time).dt.date.to_numpy()


def _busy50_hours(ctx):
    """Freeze the original 50%-of-peak hourly occupancy rule using June–July."""
    local_time = pd.to_datetime(ctx["weather"].local_time)
    train = local_time.dt.month.isin((6, 7)).to_numpy() & ctx["active"]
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
        & table.service_person_c_h.notna()
        & table.effective_coverage.notna()
        & table.worsened_fraction.notna()
    )


def _pareto_mask(table):
    """Discrete nondominance: maximize service/coverage, minimize energy/cost."""
    columns = ["service_person_c_h", "effective_coverage", "energy_kwh", "season_cost_usd"]
    values = table[columns].to_numpy(dtype=float)
    directions = np.array([-1., -1., 1., 1.])
    objective = values * directions
    result = np.ones(len(table), dtype=bool)
    for i, point in enumerate(objective):
        dominates = (np.all(objective <= point + EPS, axis=1)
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
        reasons.append(";".join(failed))
    table["infeasibility_reasons"] = reasons
    table["pareto"] = False
    eligible = table.loc[table.eligible]
    if not eligible.empty:
        table.loc[eligible.index, "pareto"] = _pareto_mask(eligible)
    table["recommended"] = False
    if not eligible.empty:
        winner = eligible.sort_values(
            ["service_person_c_h", "effective_coverage", "energy_kwh", "season_cost_usd", "policy_id"],
            ascending=[False, False, True, True, True], kind="stable").index[0]
        table.loc[winner, "recommended"] = True
    return table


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
    for hour, value in enumerate(arrivals):
        new_hour = hour + delta
        if 0 <= new_hour < len(shifted):
            shifted[new_hour] = value
    changed["arrivals_per_hour"] = shifted.tolist()
    changed["special_people_shares"] = [
        ([hour + delta for hour in hours if 0 <= hour + delta < 24], shares)
        for hours, shares in venue["special_people_shares"]
    ]
    return changed


def _replay_scenarios(venue):
    if venue["id"] == "abu_dhabi_amphitheatre":
        return [
            ("base", "Baseline occupancy timing", dict(venue)),
            ("peak_17", "Arrival profile shifted one hour earlier; peak at 17:00",
             _peak_shifted_venue(venue, -1)),
            ("peak_19", "Arrival profile shifted one hour later; peak at 19:00",
             _peak_shifted_venue(venue, 1)),
        ]
    changed = dict(venue, dwell_minutes=12.0)
    return [
        ("base", "Baseline 8-minute dwell assumption", dict(venue)),
        ("dwell_12min", "Dwell assumption increased from 8 to 12 minutes", changed),
    ]


def _policy_selection(table):
    selected = table.loc[table.recommended]
    return None if selected.empty else selected.iloc[0]["policy_id"]


def _policy_rows_for_replay(policies):
    chosen = []
    include = {"P000", "P001", "P002", "P003"}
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
        "mean_drop_gate_pass": (pd.notna(metrics["mean_useful_drop_c"])
                                and metrics["mean_useful_drop_c"] >= SETTINGS["minimum_mean_drop_c"] - EPS),
        "worsened_gate_pass": (pd.notna(metrics["worsened_fraction"])
                               and metrics["worsened_fraction"] <= SETTINGS["maximum_worsened_fraction"] + EPS),
        "runtime_gate_pass": runtime <= SETTINGS["maximum_daily_runtime_h"],
        "service_measure_pass": pd.notna(metrics["service_person_c_h"]),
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
        "protection_status_note": "No operator-approved protection threshold supplied; metrics are diagnostic only.",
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
    figures_dir.mkdir(parents=True, exist_ok=True)
    venues = list(policy_table.venue_id.drop_duplicates())

    fig, axes = plt.subplots(2, len(venues), figsize=(13, 8.0),
                             gridspec_kw={"height_ratios": [3.0, 1.55]},
                             constrained_layout=True, squeeze=False)
    for column, venue_id in enumerate(venues):
        ax = axes[0, column]
        group = policy_table.loc[policy_table.venue_id.eq(venue_id)]
        limits = LIMITS[venue_id]
        infeasible = group.loc[~group.eligible]
        eligible = group.loc[group.eligible]
        ax.scatter(infeasible.energy_kwh, infeasible.service_person_c_h / 1000.,
                   s=20, color="#d9dee5", edgecolor="none", label="Fails ≥1 default constraint")
        if not eligible.empty:
            cloud = ax.scatter(eligible.energy_kwh, eligible.service_person_c_h / 1000.,
                               c=eligible.effective_coverage, s=28 + 75 * eligible.effective_coverage,
                               cmap="viridis", vmin=0, vmax=1, edgecolor="#243746", linewidth=.35,
                               label="Default-feasible")
            front = eligible.loc[eligible.pareto]
            ax.scatter(front.energy_kwh, front.service_person_c_h / 1000.,
                       marker="D", s=54, facecolors="none", edgecolors="#c84d33",
                       linewidth=1.4, label="Feasible Pareto set", zorder=4)
            selected = eligible.loc[eligible.recommended]
            if not selected.empty:
                ax.scatter(selected.energy_kwh, selected.service_person_c_h / 1000.,
                           marker="*", s=230, c="#ed8b23", edgecolor="black", linewidth=.7,
                           label="Default model choice", zorder=6)
            fig.colorbar(cloud, ax=ax, label="Effective coverage")
        ax.axvline(limits["energy_cap_kwh"], color="#b53a3a", linestyle="--", linewidth=1.3,
                   label=f"Energy cap: {limits['energy_cap_kwh']:,.0f} kWh")
        ax.set(title=venue_id.replace("_", " ").title(), xlabel="Full-season electricity (kWh)",
               ylabel="Useful cooling service (thousand person·°C·h)")
        if eligible.empty:
            ax.text(.5, .52, "No default-feasible policy", transform=ax.transAxes,
                    ha="center", va="center", color="#9b3939", weight="bold")
        ax.grid(alpha=.18)
        ax.legend(fontsize=7, loc="best")
        panel = axes[1, column]
        req = matched_requirements.loc[
            matched_requirements.venue_id.eq(venue_id)
            & matched_requirements.window_type.eq("season")
            & matched_requirements.scenario_id.eq("season")]
        roles = ["off", "full", "occupied", "busy50"]
        role_labels = []
        matrix = np.zeros((len(roles), len(MATCHED_SERVICE_FLOORS_PCT) * len(MATCHED_ATTAINMENT_FLOORS_PCT)))
        xlabels = []
        combos = [(service_pct, attainment_pct)
                  for service_pct in MATCHED_SERVICE_FLOORS_PCT
                  for attainment_pct in MATCHED_ATTAINMENT_FLOORS_PCT]
        for j, (service_pct, attainment_pct) in enumerate(combos):
            xlabels.append(f"{service_pct}/{attainment_pct}")
        for i, role in enumerate(roles):
            role_rows = req.loc[req.matched_role.eq(role)]
            if role_rows.empty:
                role_labels.append(role)
                continue
            first = role_rows.iloc[0]
            role_labels.append(f"{role} · {first.energy_kwh:,.0f} kWh")
            for j, (service_pct, attainment_pct) in enumerate(combos):
                match = role_rows.loc[role_rows.service_floor_pct.eq(service_pct)
                                      & role_rows.attainment_floor_pct.eq(attainment_pct)]
                if not match.empty:
                    matrix[i, j] = float(bool(match.iloc[0].diagnostic_pass))
        panel.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=1,
                     cmap=matplotlib.colors.ListedColormap(["#e5e9ed", "#2b8c7e"]))
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                panel.text(j, i, "✓" if matrix[i, j] else "×", ha="center", va="center",
                           color="white" if matrix[i, j] else "#536879", fontsize=8, weight="bold")
        panel.set(yticks=np.arange(len(roles)), yticklabels=role_labels,
                  xticks=np.arange(len(xlabels)), xticklabels=xlabels,
                  title="Matched policies · diagnostic pass only", xlabel="Full-on service floor % / target-attainment floor %")
        panel.tick_params(axis="x", labelrotation=0, labelsize=6.5)
        panel.tick_params(axis="y", labelsize=7)
        panel.set_xticks(np.arange(-.5, len(xlabels), 1), minor=True)
        panel.set_yticks(np.arange(-.5, len(roles), 1), minor=True)
        panel.grid(which="minor", color="white", linewidth=1.2)
        panel.tick_params(which="minor", bottom=False, left=False)
    fig.suptitle("Q4 policy trade-offs — lower panels use illustrative thresholds; protection status is unconfirmed",
                 fontsize=12)
    fig.savefig(figures_dir / "q4_tradeoff.png", dpi=180)
    plt.close(fig)

    _plot_schedule(hot_data, figures_dir)
    _plot_public_efficiency(hot_table, figures_dir)


def plot_energy_service_frontier(epsilon_table, figures_dir):
    """Plot the best service at each electricity cap with other limits held fixed."""
    panels = list(epsilon_table.groupby("venue_id", sort=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(11.5, 4.25), layout="constrained", squeeze=False)
    for ax, (venue_id, rows) in zip(axes[0], panels):
        default = rows.default_cap_kwh.iloc[0]
        feasible = rows.loc[rows.feasible].sort_values("energy_cap_kwh")
        before = feasible.loc[feasible.energy_cap_kwh.le(default)]
        after = feasible.loc[feasible.energy_cap_kwh.ge(default)]
        ax.step(before.energy_cap_kwh, before.service_person_c_h / 1000, where="post",
                color="#086F70", lw=2.1, label="Within default cap")
        ax.step(after.energy_cap_kwh, after.service_person_c_h / 1000, where="post",
                color="#536879", linestyle="--", lw=1.8, label="Relaxed energy cap")
        ax.axvline(default, color="#AC4E37", lw=1.2, ls=":", label=f"Default cap {default:,.0f} kWh")
        if not feasible.empty:
            jumps = feasible.loc[feasible.service_person_c_h.diff().fillna(1).gt(EPS)]
            ax.scatter(jumps.energy_cap_kwh, jumps.service_person_c_h / 1000,
                       color="#086F70", s=22, zorder=3)
            first = feasible.energy_cap_kwh.iloc[0]
            ax.axvspan(0, first, color="#E8EDF0", zorder=0)
            ax.text(first / 2, .30, "No feasible\npolicy", ha="center", va="center",
                    fontsize=8, color="#536879", transform=ax.get_xaxis_transform())
            ax.set_xlim(0, 1.12 * max(default, jumps.energy_cap_kwh.max()))
        else:
            ax.text(.5, .45, "No feasible policy at any tested cap", ha="center", transform=ax.transAxes)
        current = feasible.loc[feasible.energy_cap_kwh.eq(default)]
        if not current.empty:
            ax.scatter(current.energy_cap_kwh, current.service_person_c_h / 1000, marker="*",
                       s=105, color="#E18B26", edgecolor="#573C21", zorder=4, label="Best at default cap")
        ax.set(title=venue_id.replace("_", " ").title(), xlabel="Full-season electricity cap (kWh)",
               ylabel="Best service (1,000 person·°C·h)")
        ax.grid(alpha=.18)
        ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Q4 energy–service Pareto envelope  |  Other constraints fixed", fontsize=13)
    fig.savefig(figures_dir / "q4_pareto_curve.png", dpi=190)
    plt.close(fig)


def _plot_schedule(hot_data, figures_dir):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    names = {"base": "Baseline arrivals", "peak_17": "Peak at 17:00",
             "peak_19": "Peak at 19:00", "dwell_12min": "12-minute dwell"}
    cases = [(venue_id, case_id) for venue_id, venue_cases in hot_data.items()
             for case_id in venue_cases]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), layout="constrained")
    for ax, (venue_id, case_id) in zip(axes.flat, cases):
        item = hot_data[venue_id][case_id]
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
        times = pd.Index(subset.timestamp_local.drop_duplicates())
        zones = ctx["venue"]["zones"]

        def matrix(column):
            return subset.pivot(index="zone_id", columns="timestamp_local", values=column).loc[zones, times]

        ax.imshow(matrix("on").to_numpy(dtype=int), aspect="auto", interpolation="nearest",
                  cmap=matplotlib.colors.ListedColormap(["#edf0f3", "#287a8a"]), vmin=0, vmax=1)
        for field, marker, color in [("unmet", ".", "#e58a22"), ("unknown", "x", "#78388a")]:
            iy, ix = np.where(matrix(field).to_numpy())
            ax.scatter(ix, iy, marker=marker, s=12, color=color, linewidths=.8)
        gap_matrix = matrix("relative_full_service_gap_person_c_h").to_numpy(dtype=float)
        iy, ix = np.where(gap_matrix > EPS)
        if len(ix):
            ax.scatter(ix, iy, marker="o", s=np.clip(14 + 3 * np.sqrt(gap_matrix[iy, ix]), 14, 76),
                       facecolors="none", edgecolors="#b53a3a", linewidths=.8)
        first_by_day = [0] + [i for i in range(1, len(times)) if times[i].date() != times[i - 1].date()]
        middle_by_day = [(i + j - 1) / 2 for i, j in zip(first_by_day, first_by_day[1:] + [len(times)])]
        ax.set_xticks(middle_by_day, [times[i].strftime("%b %d") for i in first_by_day])
        ax.set_yticks(np.arange(len(zones)), zones, fontsize=8)
        city = "Abu Dhabi" if venue_id.startswith("abu_") else "Miami"
        gap_total = subset.loc[support, "relative_full_service_gap_person_c_h"].sum()
        ax.set_title(f"{city} · {names[case_id]} · P010−P011 service gap {gap_total:,.0f}", fontsize=9)
        for i in first_by_day[1:]:
            ax.axvline(i - .5, color="white", linewidth=1.2)
    key = axes.flat[-1]
    key.axis("off")
    key.legend(handles=[
        Patch(facecolor="#287a8a", label="Equipment on"),
        Patch(facecolor="#edf0f3", label="Equipment off"),
        Line2D([], [], color="#e58a22", marker=".", linestyle="None", label="Some visitor time above target"),
        Line2D([], [], color="#78388a", marker="x", linestyle="None", label="Occupied time unevaluable"),
        Line2D([], [], color="#b53a3a", marker="o", markerfacecolor="none", linestyle="None",
               label="P011 below P010 (larger circle = larger service gap)"),
    ], loc="center", fontsize=9)
    fig.suptitle("Hot-period replay of frozen P011 busy50\n"
                 "Red circles mark same-hour service loss versus full-on P010; size shows person·°C·h gap", fontsize=11)
    fig.savefig(figures_dir / "q4_schedule.png", dpi=180)
    plt.close(fig)


def _plot_public_efficiency(hot_table, figures_dir):
    venue_id = "abu_dhabi_amphitheatre"
    group = hot_table.loc[hot_table.venue_id.eq(venue_id)
                          & hot_table.scenario_id.eq("base")
                          & hot_table.policy_id.isin(["P000", "P010", "P011"])]
    group = group.set_index("policy_id").loc[["P000", "P010", "P011"]]
    labels = ["Off\nP000", "Full\nP010", "busy50\nP011"]
    colors = ["#788b9a", "#287a8a", "#e88b28"]
    x = np.arange(len(labels))
    energy = group.window_energy_kwh.to_numpy(dtype=float)
    efficiency = group.window_efficiency_person_c_h_per_kwh.to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), layout="constrained")
    ax = axes[0]
    valid = np.isfinite(efficiency)
    bars = ax.bar(x[valid], efficiency[valid], color=np.asarray(colors)[valid], width=.62)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.text(x[0], .15, "—", ha="center", va="bottom", color="#536879", fontsize=10)
    ax.set_xlim(-.5, 2.5)
    ax.set(xticks=x, xticklabels=labels,
           ylabel="Useful service / comparable kWh\n(person·°C·h per kWh)", title="Service per kWh")
    ax.grid(axis="y", alpha=.2)

    ax = axes[1]
    met = group.window_target_met_person_hours.to_numpy(dtype=float)
    unmet = group.window_unmet_target_person_hours.to_numpy(dtype=float)
    unknown = group.window_unknown_person_hours.to_numpy(dtype=float)
    ax.bar(x, met, color="#287a8a", width=.62, label="Met modeled 26°C target")
    ax.bar(x, unmet, bottom=met, color="#bd6b2f", width=.62, label="Above modeled target")
    ax.bar(x, unknown, bottom=met + unmet, color="#78388a", width=.62,
           label="Unknown / outside common support")
    max_total = float(np.max(met + unmet + unknown))
    ax.set_ylim(0, max_total * 1.3 if max_total > 0 else 1)
    for index, row in enumerate(group.itertuples()):
        total = met[index] + unmet[index] + unknown[index]
        ax.text(x[index], total + max(total * .025, 5), f"{row.window_energy_kwh:.1f} kWh",
                ha="center", va="bottom", fontsize=8)
    ax.set(xticks=x, xticklabels=labels, ylabel="Visitor time (person-hours)",
           title="Comfort accounting · full-window modeled kWh above bars")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)
    start, end = group.hot_window_start.iloc[0], group.hot_window_end.iloc[0]
    fig.suptitle(f"Abu Dhabi hot-window base · {start} to {end}\n"
                 "Same three dates; unknown exposure is shown separately.", fontsize=11)
    fig.savefig(figures_dir / "q5_per_kwh.png", dpi=180)
    plt.close(fig)

def _hot_window_replay(venues, weather, base_contexts, policies_by_venue, busy_by_venue):
    rows, zone_rows, hot_data = [], [], {}
    replay_frames = []
    case_data = {}
    for venue in venues:
        venue_id = venue["id"]
        base_ctx = base_contexts[venue_id]
        hot_dates = _hottest_consecutive_dates(base_ctx["weather"].local_time, base_ctx["t"],
                                               base_ctx["active"], month=8, n_days=3)
        replay_policies = _policy_rows_for_replay(policies_by_venue[venue_id])
        hot_data[venue_id] = {}
        for scenario_id, scenario_label, scenario_venue in _replay_scenarios(venue):
            ctx = q3.build_context(scenario_venue, weather=weather)
            frames, schedules = {}, {}
            for policy in replay_policies:
                frame, on = _evaluate_policy(ctx, policy, busy_by_venue[venue_id])
                frames[policy["policy_id"]] = frame
                schedules[policy["policy_id"]] = on
                replay_frames.append(frame)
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
            # P011 is pre-registered before the August holdout and its busy50 hours are frozen in June–July.
            "schedule_policy": next(p for p in case["policies"] if p["policy_id"] == "P011"),
            "full_policy": next(p for p in case["policies"]
                                if p["deployment_key"] == "A:65%" and p["schedule"] == "full"),
        }
        support = common_by_venue[venue_id]
        for policy in case["policies"]:
            frame = case["frames"][policy["policy_id"]]
            active = frame.loc[frame.active]
            season_energy = float(active.energy_kwh.sum())
            season_water = float(active.water_l.sum())
            rows.append(_summary_row(ctx, policy, frame, support,
                                     scenario_id=scenario_id, scenario_label=case["scenario_label"],
                                     hot_dates=dates, season_energy=season_energy, season_water=season_water))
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
                "is_default_winner": bool(not winner.empty and winner.eligible.iloc[0]),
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
        if venue_id == "abu_dhabi_amphitheatre" and "P007" in ids.index:
            p007 = ids.loc["P007"]
            assert p007.energy_kwh > limits["energy_cap_kwh"]
            assert not p007.eligible and not p007.pareto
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
        "service_person_c_h": 1.,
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
        q3.venues, weather, base_contexts, policies_by_venue, busy_by_venue)
    matched_requirements, matched_zone_gaps = _matched_comparison_tables(
        q3.venues, policies_by_venue, frames_by_venue, base_contexts, hot_data)

    policy_table.to_csv(out / "q4_policies.csv", index=False)
    epsilon_table.to_csv(out / "q4_epsilon_sweep.csv", index=False)
    coverage_table.to_csv(out / "q4_coverage_sweep.csv", index=False)
    pd.concat(zone_ledgers, ignore_index=True).to_csv(out / "q4_zone_ledger.csv", index=False)
    hot_table.to_csv(out / "q4_hot_replay.csv", index=False)
    hot_zone_ledger.to_csv(out / "q4_hot_replay_zones.csv", index=False)
    matched_requirements.to_csv(out / "q4_matched_requirements.csv", index=False)
    matched_zone_gaps.to_csv(out / "q4_matched_zone_gaps.csv", index=False)
    _make_figures(policy_table, hot_data, figures, matched_requirements, hot_table)
    plot_energy_service_frontier(epsilon_table, figures)
    return policy_table


if __name__ == "__main__":
    run(ROOT / "results" / "revision", ROOT / "figures" / "revision")
