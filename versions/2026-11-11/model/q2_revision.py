"""Run the bounded Q2a device comparison and Q2b station revision scenario.

All non-prompt equipment, coverage, geometry and exchange values below are
scenario assumptions inherited from the local Q2 examples. The runs are
internal model checks, not observations or field validation.

The PDF labels electrical use ``kW/hr``. That is a rate of change of power,
not an energy unit. In these scenarios 0.25/1.2/2.5 are interpreted as rated
electrical powers in kW, so electricity is power times operating hours (kWh).
The prompt alone cannot identify the most efficient system without weather,
occupancy and coverage assumptions. SET is a comparative comfort proxy;
26 degrees C SET is an assumed target, not a medical safety threshold.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import psychrolib

if __package__:
    from .q3 import evaporative_supply, humidity_ratio, rh_from_t_w, set_values
    from .figure_style import COLORS, apply_style, finish_figure, panel_label, save_figure, style_axes
else:  # direct ``python model/q2_revision.py`` execution
    from q3 import evaporative_supply, humidity_ratio, rh_from_t_w, set_values
    from figure_style import COLORS, apply_style, finish_figure, panel_label, save_figure, style_axes


TARGET_SET_C = 26.0
PRESSURE_PA = 101325.0
RADIANT_C = 35.0
MET = 1.2
CLO = 0.5
BASE_SPEED_M_S = 0.2
EVAP_EFFECTIVENESS = 0.75
FAN_MAX_PERCEIVED_DROP_C = 3.0
POWER_UNIT_INTERPRETATION = (
    "PDF table kW/hr interpreted as constant rated electrical kW; "
    "electrical energy = rated kW × operating hours, in kWh"
)

Q2A_T_C = np.array([32.0, 33.0, 34.0])
Q2A_PEOPLE = np.array([20.0, 25.0, 15.0])
Q2A_DURATION_H = np.array([0.25, 0.50, 0.25])
Q2A_RH_LEVELS = (35.0, 55.0, 75.0)
Q2A_QUEUE_PROFILES = {"deviated": 0.5, "uniform": 1.0, "concentrated": 2.0}
Q2A_RING_AREAS_M2 = np.array([12.0, 12.0, 6.0])
Q2A_DIAGNOSTIC_DROP_C = 0.5
Q2A_SYSTEMS = {
    "Off": {"power_kw": 0.0, "footprint_m2": 0.0, "speed_m_s": BASE_SPEED_M_S, "cap_c": 0.0},
    "A": {"power_kw": 0.25, "footprint_m2": 12.0, "speed_m_s": 1.2, "cap_c": 0.0},
    "B": {"power_kw": 1.20, "footprint_m2": 24.0, "speed_m_s": 0.6, "cap_c": 5.0},
    "C": {"power_kw": 2.50, "footprint_m2": 48.0, "speed_m_s": 0.6, "cap_c": 8.0},
}
Q2A_AREA_M2 = 30.0

Q2B_PERIOD_T_C = np.array([32.0, 33.0, 34.0])
Q2B_PERIOD_RH_PCT = np.array([55.0, 55.0, 55.0])
Q2B_PEOPLE = np.array([20.0, 25.0, 15.0])
Q2B_DURATION_H = np.array([0.25, 0.50, 0.25])
Q2B_ZONE_NAMES = ("Entrance", "Central waiting", "Platform edge")
Q2B_ZONE_AREA_M2 = np.array([30.0, 60.0, 30.0])
Q2B_ZONE_VOLUME_M3 = Q2B_ZONE_AREA_M2 * 3.0
Q2B_PEOPLE_FRACTION = np.array([0.25, 0.50, 0.25])
Q2B_OUTDOOR_FLOW_KG_S = np.array([0.8, 0.25, 0.8])
Q2B_UA_W_K = np.array([30.0, 20.0, 30.0])
Q2B_MIX_KG_S = np.array([[0.0, 0.2, 0.0], [0.2, 0.0, 0.2], [0.0, 0.2, 0.0]])
Q2B_LIGHTS_W = np.array([100.0, 150.0, 100.0])
Q2B_AIR_DENSITY_KG_M3 = 1.2
Q2B_CP_J_KG_K = 1006.0
Q2B_SENSIBLE_W_PERSON = 75.0
Q2B_FAN_COVERAGE_CENTRAL = 12.0 / 60.0
Q2B_DIAGNOSTIC_DROP_C = 0.5
Q2B_STEP_S = (10.0, 5.0, 2.5)
Q2B_DEVICES = {
    "Off": {"power_kw": 0.0, "supply_kg_s": 0.0, "cap_c": 0.0},
    "A": {"power_kw": 0.25, "supply_kg_s": 0.0, "cap_c": 0.0},
    "B": {"power_kw": 1.20, "supply_kg_s": 0.5, "cap_c": 5.0},
    "C": {"power_kw": 2.50, "supply_kg_s": 1.0, "cap_c": 8.0},
}


def _comfort(t_c: np.ndarray, rh_pct: np.ndarray, speed_m_s: np.ndarray):
    t_c, rh_pct, speed_m_s = np.broadcast_arrays(
        np.asarray(t_c, dtype=float), np.asarray(rh_pct, dtype=float),
        np.asarray(speed_m_s, dtype=float),
    )
    return set_values(
        t_c, np.full(t_c.shape, RADIANT_C), speed_m_s, rh_pct,
        np.full(t_c.shape, PRESSURE_PA),
        {"target_set_c": TARGET_SET_C, "met": MET, "clo": CLO, "position": "standing"},
    )


def _credited_drop(baseline_set_c, device_set_c, *, fan=False):
    actual = np.maximum(np.asarray(baseline_set_c) - np.asarray(device_set_c), 0.0)
    before_fan_cap = np.minimum(actual, np.maximum(np.asarray(baseline_set_c) - TARGET_SET_C, 0.0))
    credited = before_fan_cap
    if fan:
        credited = np.minimum(credited, FAN_MAX_PERCEIVED_DROP_C)
    return before_fan_cap, credited


def _assessed_set(baseline_set_c, raw_set_c, *, fan=False):
    """Apply the PDF's perceived fan limit to every reported outcome.

    A fan leaves temperature/humidity unchanged. Its unrestricted two-node
    SET prediction is retained as a diagnostic; only up to 3°C improvement is
    used for experienced SET, residual discomfort, hotspots and service.
    """
    raw = np.asarray(raw_set_c, dtype=float)
    if fan:
        return np.maximum(raw, np.asarray(baseline_set_c) - FAN_MAX_PERCEIVED_DROP_C)
    return raw


def _weighted_sum(values, weights, support):
    """Integrate only supported cells, avoiding NaN times zero contamination."""
    values, weights, support = np.broadcast_arrays(
        np.asarray(values, dtype=float), np.asarray(weights, dtype=float),
        np.asarray(support, dtype=bool),
    )
    if not np.isfinite(values[support]).all() or not np.isfinite(weights[support]).all():
        raise ValueError("Non-finite value inside the valid comparison support.")
    return float(np.sum(values[support] * weights[support]))


def _population_set(base_set, device_set, coverage):
    """Mean experienced SET, including passengers beyond a fan footprint."""
    base, device, cover = np.broadcast_arrays(base_set, device_set, coverage)
    return np.where(cover == 0, base, np.where(cover == 1, device,
                    cover * device + (1.0 - cover) * base))


def _hottest_set(base_set, device_set, coverage):
    """Worst subgroup SET rather than averaging away uncovered passengers."""
    base, device, cover = np.broadcast_arrays(base_set, device_set, coverage)
    return np.where(cover == 0, base, np.where(cover == 1, device, np.maximum(base, device)))


def _residual_deficit(base_set, device_set, coverage):
    base, device, cover = np.broadcast_arrays(base_set, device_set, coverage)
    base_deficit = np.maximum(base - TARGET_SET_C, 0.0)
    device_deficit = np.maximum(device - TARGET_SET_C, 0.0)
    return np.where(cover == 0, base_deficit, np.where(cover == 1, device_deficit,
                    cover * device_deficit + (1.0 - cover) * base_deficit))


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else math.nan


def _q2a_queue_coverage(inner_density_weight: float):
    """Return occupant shares and device beneficiary fractions for 12/24/30 m² rings."""
    if not np.isfinite(inner_density_weight) or inner_density_weight <= 0:
        raise ValueError("Queue density weight must be positive and finite.")
    if not np.isclose(Q2A_RING_AREAS_M2.sum(), Q2A_AREA_M2):
        raise ValueError("Q2a ring areas must cover the full shelter.")
    density_weights = np.array([inner_density_weight, 1.0, 1.0])
    ring_population_share = Q2A_RING_AREAS_M2 * density_weights
    ring_population_share /= ring_population_share.sum()
    if not np.isclose(ring_population_share.sum(), 1.0):
        raise AssertionError("Q2a queue-position weights must conserve total occupants.")

    beneficiary_fraction = {}
    effective_area = {}
    for name, config in Q2A_SYSTEMS.items():
        area = min(max(float(config["footprint_m2"]), 0.0), Q2A_AREA_M2)
        ring_covered_area = np.minimum(
            Q2A_RING_AREAS_M2,
            np.maximum(area - np.r_[0.0, np.cumsum(Q2A_RING_AREAS_M2)[:-1]], 0.0),
        )
        beneficiary_fraction[name] = float(
            np.dot(ring_covered_area, density_weights) /
            np.dot(Q2A_RING_AREAS_M2, density_weights)
        )
        effective_area[name] = area
    return ring_population_share, beneficiary_fraction, effective_area


def _run_q2a(position_scenario: str = "uniform"):
    rows = []
    if position_scenario not in Q2A_QUEUE_PROFILES:
        raise ValueError(f"Unknown Q2a queue-position scenario: {position_scenario}")
    inner_density_weight = Q2A_QUEUE_PROFILES[position_scenario]
    ring_population_share, beneficiary_fractions, effective_areas = _q2a_queue_coverage(inner_density_weight)
    period_zone_people = Q2A_PEOPLE[:, None] * ring_population_share[None, :]
    if not np.allclose(period_zone_people.sum(axis=1), Q2A_PEOPLE, rtol=0.0, atol=1e-12):
        raise AssertionError("Q2a queue-position scenarios must conserve occupants in every period.")
    temperature = Q2A_T_C.copy()
    duration = Q2A_DURATION_H.copy()
    people = Q2A_PEOPLE.copy()
    total_person_h = float(np.sum(people * duration))

    for rh_level in Q2A_RH_LEVELS:
        rh0 = np.full(temperature.shape, rh_level)
        base_set, base_valid, base_physical = _comfort(
            temperature, rh0, np.full(temperature.shape, BASE_SPEED_M_S)
        )
        base_ok = base_valid & base_physical
        device_runs = {}
        validity = [base_ok]

        for name, config in Q2A_SYSTEMS.items():
            coverage = beneficiary_fractions[name]
            t_device, rh_device = temperature.copy(), rh0.copy()
            wet_bulb = np.full(temperature.shape, np.nan)
            supply_temperature = np.full(temperature.shape, np.nan)
            speed = np.full(temperature.shape, BASE_SPEED_M_S)
            if name == "A":
                speed[:] = config["speed_m_s"]
            elif name in ("B", "C"):
                wet_bulb = np.array([
                    psychrolib.GetTWetBulbFromRelHum(t, rh / 100.0, PRESSURE_PA)
                    for t, rh in zip(temperature, rh0)
                ])
                supply = np.array([
                    evaporative_supply(t, rh, PRESSURE_PA, config["cap_c"], EVAP_EFFECTIVENESS)
                    for t, rh in zip(temperature, rh0)
                ])
                t_device = supply[:, 0]
                supply_temperature = t_device.copy()
                rh_device = rh_from_t_w(t_device, supply[:, 1], PRESSURE_PA)
                speed[:] = config["speed_m_s"]

            raw_set, device_valid, device_physical = _comfort(t_device, rh_device, speed)
            device_set = _assessed_set(base_set, raw_set, fan=name == "A")
            device_ok = device_valid & device_physical
            effective_ok = base_ok & ((coverage <= 0) | device_ok)
            actual_drop, credited = _credited_drop(base_set, raw_set, fan=name == "A")
            residual = _residual_deficit(base_set, device_set, coverage)
            device_runs[name] = {
                "coverage": coverage,
                "effective_footprint_m2": effective_areas[name],
                "set": device_set,
                "raw_set": raw_set,
                "wet_bulb": wet_bulb,
                "supply_temperature": supply_temperature,
                "valid": effective_ok,
                "actual_drop": actual_drop,
                "credited": credited,
                "residual": residual,
                "mean_change": base_set - raw_set,
            }
            if coverage > 0:
                validity.append(device_ok & base_ok)

        # A common set of weather periods keeps every system's G and kWh comparable.
        shared_valid = np.logical_and.reduce(validity)
        shared_person_h = float(np.sum(people[shared_valid] * duration[shared_valid]))
        shared_hours = float(duration[shared_valid].sum())
        shared_unknown = total_person_h - shared_person_h

        for name, config in Q2A_SYSTEMS.items():
            run = device_runs[name]
            coverage = run["coverage"]
            device_unknown_fraction = np.where(
                ~base_ok, 1.0,
                np.where(~(run["valid"] | ~base_ok), coverage, 0.0),
            )
            # The expression above is intentionally conservative for any SET-invalid covered group.
            unknown_person_h = float(np.sum(people * duration * device_unknown_fraction))
            valid_mask = shared_valid
            covered_person_h = float(np.sum(people[valid_mask] * duration[valid_mask]) * coverage)
            raw_g = float(np.sum(
                people[valid_mask] * duration[valid_mask] * coverage * run["actual_drop"][valid_mask]
            ))
            credited_g = float(np.sum(
                people[valid_mask] * duration[valid_mask] * coverage * run["credited"][valid_mask]
            ))
            residual = float(np.sum(
                people[valid_mask] * duration[valid_mask] * run["residual"][valid_mask]
            ))
            baseline_residual = _weighted_sum(
                np.maximum(base_set - TARGET_SET_C, 0.0), people * duration, valid_mask,
            )
            mean_change = _ratio(
                float(np.sum(people[valid_mask] * duration[valid_mask] * coverage * run["mean_change"][valid_mask])),
                covered_person_h,
            )
            positive_beneficiary_ph = float(np.sum(
                people[valid_mask] * duration[valid_mask] * coverage *
                (run["credited"][valid_mask] > 0.0)
            ))
            diagnostic_beneficiary_ph = float(np.sum(
                people[valid_mask] * duration[valid_mask] * coverage *
                (run["credited"][valid_mask] >= Q2A_DIAGNOSTIC_DROP_C)
            ))
            power = float(config["power_kw"])
            energy = power * shared_hours
            rows.append({
                "relative_humidity_pct": rh_level,
                "position_scenario": position_scenario,
                "inner_density_weight": inner_density_weight,
                "system": name,
                "matched_periods": int(shared_valid.sum()),
                "matched_hours": shared_hours,
                "matched_passenger_h": shared_person_h,
                "full_schedule_passenger_h": total_person_h,
                "coverage_fraction": coverage,
                "nominal_footprint_m2": float(config["footprint_m2"]),
                "effective_footprint_m2": run["effective_footprint_m2"],
                "coverage_passenger_h": covered_person_h,
                "footprint_passenger_h": covered_person_h,
                "effective_beneficiary_person_h": positive_beneficiary_ph,
                "diagnostic_beneficiary_person_h": diagnostic_beneficiary_ph,
                "benefit_diagnostic_threshold_C": Q2A_DIAGNOSTIC_DROP_C,
                "effective_beneficiary_fraction_of_footprint": _ratio(positive_beneficiary_ph, covered_person_h),
                "uncovered_passenger_h": max(shared_person_h - covered_person_h, 0.0),
                "full_schedule_covered_passenger_h": total_person_h * coverage,
                "full_schedule_uncovered_passenger_h": total_person_h * (1.0 - coverage),
                "G_actual_person_C_h": raw_g,
                "G_person_C_h": credited_g,
                "comparison_energy_kWh": energy,
                "full_schedule_energy_kWh": power * float(duration.sum()),
                "mean_wet_bulb_temperature_C": (
                    _ratio(float(np.sum(run["wet_bulb"] * duration)), float(duration.sum()))
                    if name in ("B", "C") else math.nan
                ),
                "mean_supply_temperature_C": (
                    _ratio(float(np.sum(run["supply_temperature"] * duration)), float(duration.sum()))
                    if name in ("B", "C") else math.nan
                ),
                "max_supply_temperature_drop_C": (
                    float(np.max(temperature - run["supply_temperature"]))
                    if name in ("B", "C") else math.nan
                ),
                "device_temperature_drop_cap_C": float(config["cap_c"]),
                "wet_bulb_limit_pass": (
                    bool(np.all(run["supply_temperature"] >= run["wet_bulb"] - 1e-8))
                    if name in ("B", "C") else None
                ),
                "efficiency_person_C_h_per_kWh": _ratio(credited_g, energy),
                "mean_raw_SET_change_covered_C": mean_change,
                "mean_assessed_SET_change_covered_C": _ratio(_weighted_sum(
                    base_set - run["set"], people * duration * coverage, valid_mask,
                ), covered_person_h),
                "baseline_deficit_person_C_h": baseline_residual,
                "residual_deficit_person_C_h": residual,
                "net_deficit_reduction_person_C_h": baseline_residual - residual,
                "deficit_reduction_fraction": _ratio(baseline_residual - residual, baseline_residual),
                "unknown_person_h": unknown_person_h,
                "shared_unknown_person_h": shared_unknown,
                "unknown_periods": int((~run["valid"]).sum()),
                "set_unknown_flag": bool(unknown_person_h > 1e-12),
                "water_use_L": math.nan if name in ("B", "C") else 0.0,
                "water_data_status": (
                    "unknown; evaporation-water rate not supplied" if name in ("B", "C")
                    else "not applicable; no evaporative water use modeled"
                ),
                "field_measurement_status": "unknown; illustrative scenario only",
                "electrical_power_unit_interpretation": POWER_UNIT_INTERPRETATION,
                "scenario_status": "assumed weather, coverage and occupancy; conditional ranking only",
            })

    return pd.DataFrame(rows)


def _q2a_queue_sensitivity():
    return pd.concat(
        [_run_q2a(profile) for profile in Q2A_QUEUE_PROFILES],
        ignore_index=True,
    )


def _device_schedule_on(device: str, period_index: int) -> bool:
    return device != "Off" and period_index == 1


def _outdoor_states():
    w_out = np.array([
        humidity_ratio(t, rh, PRESSURE_PA)
        for t, rh in zip(Q2B_PERIOD_T_C, Q2B_PERIOD_RH_PCT)
    ])
    return w_out


def _period_supply(period_index: int, device: str):
    t_out = float(Q2B_PERIOD_T_C[period_index])
    rh_out = float(Q2B_PERIOD_RH_PCT[period_index])
    w_out = humidity_ratio(t_out, rh_out, PRESSURE_PA)
    if device not in ("B", "C") or not _device_schedule_on(device, period_index):
        return t_out, w_out
    return evaporative_supply(
        t_out, rh_out, PRESSURE_PA, Q2B_DEVICES[device]["cap_c"], EVAP_EFFECTIVENESS,
    )


def _steady_state(period_index: int, device: str, *, zoned: bool):
    """Solve a one-box or three-zone steady balance for one weather period."""
    on = _device_schedule_on(device, period_index)
    t_out = float(Q2B_PERIOD_T_C[period_index])
    w_out = float(_outdoor_states()[period_index])
    t_supply, w_supply = _period_supply(period_index, device)
    mix = Q2B_MIX_KG_S

    if not zoned:
        m_out = float(Q2B_OUTDOOR_FLOW_KG_S.sum())
        ua = float(Q2B_UA_W_K.sum())
        volume = float(Q2B_ZONE_VOLUME_M3.sum())
        flow_supply = Q2B_DEVICES[device]["supply_kg_s"] if on and device in ("B", "C") else 0.0
        q_internal = Q2B_SENSIBLE_W_PERSON * float(Q2B_PEOPLE[period_index]) + float(Q2B_LIGHTS_W.sum())
        denominator_t = (m_out + flow_supply) * Q2B_CP_J_KG_K + ua
        numerator_t = (m_out * Q2B_CP_J_KG_K + ua) * t_out + flow_supply * Q2B_CP_J_KG_K * t_supply + q_internal
        t_box = numerator_t / denominator_t
        w_box = (m_out * w_out + flow_supply * w_supply) / (m_out + flow_supply)
        return np.full(3, t_box), np.full(3, w_box)

    if Q2B_ZONE_AREA_M2.sum() != 120.0:
        raise AssertionError("Q2b zoned geometry must remain 120 m².")
    flow_supply = np.zeros(3)
    if on and device in ("B", "C"):
        flow_supply[1] = Q2B_DEVICES[device]["supply_kg_s"]
    t_supply_zone = np.full(3, t_out)
    w_supply_zone = np.full(3, w_out)
    if flow_supply[1] > 0:
        t_supply_zone[1], w_supply_zone[1] = t_supply, w_supply

    m_out = Q2B_OUTDOOR_FLOW_KG_S
    mix_sum = mix.sum(axis=1)
    people = Q2B_PEOPLE[period_index] * Q2B_PEOPLE_FRACTION
    heat_matrix = np.diag((m_out + flow_supply + mix_sum) * Q2B_CP_J_KG_K + Q2B_UA_W_K)
    heat_matrix -= Q2B_CP_J_KG_K * mix
    heat_rhs = (m_out * Q2B_CP_J_KG_K * t_out +
                flow_supply * Q2B_CP_J_KG_K * t_supply_zone +
                Q2B_UA_W_K * t_out + Q2B_LIGHTS_W + Q2B_SENSIBLE_W_PERSON * people)
    moisture_matrix = np.diag(m_out + flow_supply + mix_sum) - mix
    moisture_rhs = m_out * w_out + flow_supply * w_supply_zone
    return np.linalg.solve(heat_matrix, heat_rhs), np.linalg.solve(moisture_matrix, moisture_rhs)


def _steady_bundle(*, zoned: bool):
    states = {device: [] for device in Q2B_DEVICES}
    raw_states = {device: [] for device in Q2B_DEVICES}
    air_temperature = {device: [] for device in Q2B_DEVICES}
    relative_humidity = {device: [] for device in Q2B_DEVICES}
    validity = {device: [] for device in Q2B_DEVICES}
    raw_drop = {device: [] for device in Q2B_DEVICES}
    credited_drop = {device: [] for device in Q2B_DEVICES}
    residual = {device: [] for device in Q2B_DEVICES}
    covered = {device: [] for device in Q2B_DEVICES}
    people = []
    base_set_rows, base_valid_rows = [], []

    for period in range(3):
        people_row = Q2B_PEOPLE[period] * Q2B_PEOPLE_FRACTION
        people.append(people_row)
        base_t, base_w = _steady_state(period, "Off", zoned=zoned)
        base_rh = rh_from_t_w(base_t, base_w, PRESSURE_PA)
        set0, valid0, physical0 = _comfort(base_t, base_rh, np.full(3, BASE_SPEED_M_S))
        base_ok = valid0 & physical0
        base_set_rows.append(set0)
        base_valid_rows.append(base_ok)

        for device in Q2B_DEVICES:
            t_device, w_device = _steady_state(period, device, zoned=zoned)
            rh_device = rh_from_t_w(t_device, w_device, PRESSURE_PA)
            speed = np.full(3, BASE_SPEED_M_S)
            if _device_schedule_on(device, period):
                if device == "A":
                    speed[1] = 1.2
                elif device in ("B", "C"):
                    speed[1] = 0.6
            set_raw, valid, physical = _comfort(t_device, rh_device, speed)
            set_device = _assessed_set(set0, set_raw, fan=device == "A")
            valid = valid & physical
            actual, credited = _credited_drop(set0, set_raw, fan=device == "A")
            cover = np.zeros(3)
            if device == "A":
                cover[1] = Q2B_FAN_COVERAGE_CENTRAL
            elif device in ("B", "C"):
                cover[:] = 1.0
            resid = _residual_deficit(set0, set_device, cover)
            states[device].append(set_device)
            raw_states[device].append(set_raw)
            air_temperature[device].append(np.asarray(t_device, dtype=float).copy())
            relative_humidity[device].append(np.asarray(rh_device, dtype=float).copy())
            validity[device].append(base_ok & valid)
            raw_drop[device].append(actual)
            credited_drop[device].append(credited)
            residual[device].append(resid)
            covered[device].append(cover)

    base_set = np.asarray(base_set_rows)
    base_valid = np.asarray(base_valid_rows)
    people = np.asarray(people)
    common_valid = base_valid.copy()
    for device in Q2B_DEVICES:
        common_valid &= np.asarray(validity[device])
    duration = Q2B_DURATION_H[:, None]
    total_person_h = float(np.sum(people * duration))
    shared_person_h = float(np.sum(people * duration * common_valid))
    shared_unknown = total_person_h - shared_person_h
    model_name = "zoned_steady" if zoned else "whole_station_steady"
    rows = []

    for device in Q2B_DEVICES:
        is_on = np.array([_device_schedule_on(device, period) for period in range(3)])[:, None]
        cover = np.asarray(covered[device])
        raw = np.asarray(raw_drop[device])
        credited = np.asarray(credited_drop[device])
        valid_device = np.asarray(validity[device])
        unknown_fraction = np.where(~base_valid, 1.0,
                                    np.where(~valid_device, cover, 0.0))
        unknown_person_h = float(np.sum(people * duration * unknown_fraction))
        matched = common_valid
        active_cover_ph = float(np.sum(people * duration * cover * is_on * matched))
        g_actual = _weighted_sum(raw, people * duration * cover * is_on, matched)
        g_credit = _weighted_sum(credited, people * duration * cover * is_on, matched)
        resid = _weighted_sum(residual[device], people * duration, matched)
        baseline_resid = _weighted_sum(np.maximum(base_set - TARGET_SET_C, 0.0), people * duration, matched)
        active_h = float(np.sum(Q2B_DURATION_H * np.array([_device_schedule_on(device, i) for i in range(3)])))
        power = float(Q2B_DEVICES[device]["power_kw"])
        evaporation_l = 0.0
        if device in ("B", "C"):
            evaporation_l = sum(
                Q2B_DEVICES[device]["supply_kg_s"] *
                max(_period_supply(i, device)[1] - _outdoor_states()[i], 0.0) *
                Q2B_DURATION_H[i] * 3600.0
                for i in range(len(Q2B_DURATION_H)) if _device_schedule_on(device, i)
            )
        energy = power * active_h
        rows.append({
            "model": model_name,
            "time_step_s": math.nan,
            "device": device,
            "total_scheduled_passenger_h": total_person_h,
            "matched_passenger_h": shared_person_h,
            "shared_unknown_person_h": shared_unknown,
            "unknown_person_h": unknown_person_h,
            "active_coverage_person_h": active_cover_ph,
            "G_active_actual_person_C_h": g_actual,
            "G_active_person_C_h": g_credit,
            "G_afterglow_person_C_h": 0.0,
            "G_total_person_C_h": g_credit,
            "active_energy_kWh": energy,
            "full_schedule_energy_kWh": energy,
            "modeled_evaporation_L": evaporation_l,
            "efficiency_active_person_C_h_per_kWh": _ratio(g_credit, energy),
            "efficiency_total_person_C_h_per_active_kWh": _ratio(g_credit, energy),
            "residual_deficit_person_C_h": resid,
            "baseline_deficit_person_C_h": baseline_resid,
            "net_deficit_reduction_person_C_h": baseline_resid - resid,
            "mean_zone_set_device_c": _ratio(_weighted_sum(
                _population_set(base_set, states[device], cover), people * duration, matched,
            ), shared_person_h),
            "set_unknown_flag": bool(unknown_person_h > 1e-12),
            "efficiency_support_status": (
                "complete common passenger-hour support" if shared_unknown <= 1e-12
                else "known service per full energy only; unknown exposure prevents complete efficiency estimate"
            ),
        })
    return pd.DataFrame(rows), {
        "base_set": base_set,
        "base_valid": base_valid,
        "common_valid": common_valid,
        "states": states,
        "raw_states": raw_states,
        "air_temperature": air_temperature,
        "relative_humidity": relative_humidity,
        "validity": validity,
        "people": people,
        "coverage": covered,
        "raw_drop": raw_drop,
        "credited_drop": credited_drop,
        "residual": residual,
    }


def _period_grid(step_s: float):
    if not np.isfinite(step_s) or step_s <= 0:
        raise ValueError("Euler step must be positive and finite.")
    counts = np.rint(Q2B_DURATION_H * 3600.0 / step_s).astype(int)
    if not np.allclose(counts * step_s, Q2B_DURATION_H * 3600.0, atol=1e-9, rtol=0):
        raise ValueError("The requested Euler step must divide all 15/30/15 minute periods.")
    period = np.repeat(np.arange(3), counts)
    dt = np.full(period.size, float(step_s))
    time_start = np.arange(period.size) * step_s
    return period, dt, time_start


def _simulate_euler(device: str, step_s: float, *, outdoor_scale=1.0, mixing_scale=1.0):
    if device not in Q2B_DEVICES:
        raise ValueError(f"Unknown Q2b device: {device}")
    if not np.isfinite([outdoor_scale, mixing_scale]).all() or min(outdoor_scale, mixing_scale) < 0:
        raise ValueError("Exchange multipliers must be finite and nonnegative.")
    period, dt, time_start = _period_grid(step_s)
    mix = Q2B_MIX_KG_S * mixing_scale
    mix_sum = mix.sum(axis=1)
    w_out_period = _outdoor_states()
    rho, cp = Q2B_AIR_DENSITY_KG_M3, Q2B_CP_J_KG_K
    air_mass = rho * Q2B_ZONE_VOLUME_M3
    heat_capacity = air_mass * cp
    heat_residual = []
    moisture_residual = []
    interzone_heat_sum = []
    interzone_moisture_sum = []
    stability_heat = []
    stability_moisture = []
    start_t = np.full(3, Q2B_PERIOD_T_C[0], dtype=float)
    start_w = np.full(3, w_out_period[0], dtype=float)
    mean_t, mean_w, end_t, end_w = [], [], [], []
    on_steps = []
    supply_t_steps, supply_w_steps, supply_flow_steps = [], [], []
    people_steps = []

    for k, (i, dt_k, time_s) in enumerate(zip(period, dt, time_start)):
        is_on = _device_schedule_on(device, int(i))
        supply_flow = np.zeros(3)
        supply_t = np.full(3, Q2B_PERIOD_T_C[i], dtype=float)
        supply_w = np.full(3, w_out_period[i], dtype=float)
        if is_on and device in ("B", "C"):
            supply_flow[1] = Q2B_DEVICES[device]["supply_kg_s"]
            supply_t[1], supply_w[1] = _period_supply(int(i), device)
        m_out = Q2B_OUTDOOR_FLOW_KG_S * outdoor_scale
        rate_heat = (cp * (m_out + supply_flow + mix_sum) + Q2B_UA_W_K) / heat_capacity
        rate_moisture = (m_out + supply_flow + mix_sum) / air_mass
        if dt_k * max(rate_heat.max(), rate_moisture.max()) > 0.2 + 1e-12:
            raise ValueError("Euler step exceeds the 0.2 stability/accuracy limit; reduce step_s.")
        t_out = float(Q2B_PERIOD_T_C[i])
        w_out = float(w_out_period[i])
        people = Q2B_PEOPLE[i] * Q2B_PEOPLE_FRACTION
        q_inter_heat = cp * (mix @ start_t - mix_sum * start_t)
        q_heat = ((m_out * cp + Q2B_UA_W_K) * (t_out - start_t) +
                  q_inter_heat + supply_flow * cp * (supply_t - start_t) +
                  Q2B_SENSIBLE_W_PERSON * people + Q2B_LIGHTS_W)
        m_inter = mix @ start_w - mix_sum * start_w
        m_water = (m_out * (w_out - start_w) + m_inter +
                   supply_flow * (supply_w - start_w))
        next_t = start_t + dt_k * q_heat / heat_capacity
        next_w = start_w + dt_k * m_water / air_mass

        heat_residual.append(heat_capacity * (next_t - start_t) / dt_k - q_heat)
        moisture_residual.append(air_mass * (next_w - start_w) / dt_k - m_water)
        interzone_heat_sum.append(float(q_inter_heat.sum()))
        interzone_moisture_sum.append(float(m_inter.sum()))
        stability_heat.append(float(dt_k * rate_heat.max()))
        stability_moisture.append(float(dt_k * rate_moisture.max()))
        mean_t.append((start_t + next_t) / 2.0)
        mean_w.append((start_w + next_w) / 2.0)
        end_t.append(next_t.copy())
        end_w.append(next_w.copy())
        on_steps.append(is_on)
        supply_t_steps.append(supply_t)
        supply_w_steps.append(supply_w)
        supply_flow_steps.append(supply_flow)
        people_steps.append(people)
        start_t, start_w = next_t, next_w

    arrays = {
        "device": device,
        "step_s": float(step_s),
        "period": period,
        "dt_s": dt,
        "time_start_s": time_start,
        "time_mean_s": time_start + dt / 2.0,
        "device_on": np.asarray(on_steps, dtype=bool),
        "mean_t": np.asarray(mean_t),
        "mean_w": np.asarray(mean_w),
        "end_t": np.asarray(end_t),
        "end_w": np.asarray(end_w),
        "supply_t": np.asarray(supply_t_steps),
        "supply_w": np.asarray(supply_w_steps),
        "supply_flow": np.asarray(supply_flow_steps),
        "people": np.asarray(people_steps),
        "heat_residual": np.asarray(heat_residual),
        "moisture_residual": np.asarray(moisture_residual),
        "interzone_heat_sum": np.asarray(interzone_heat_sum),
        "interzone_moisture_sum": np.asarray(interzone_moisture_sum),
        "stability_heat": np.asarray(stability_heat),
        "stability_moisture": np.asarray(stability_moisture),
        "outdoor_scale": float(outdoor_scale),
        "mixing_scale": float(mixing_scale),
    }
    if not all(np.isfinite(arrays[name]).all() for name in ("mean_t", "mean_w", "end_t", "end_w")):
        raise ValueError(f"{device} Q2b state became non-finite at {step_s:g} s.")
    if (arrays["mean_t"] <= -273.15).any() or (arrays["mean_w"] < 0).any():
        raise ValueError(f"{device} Q2b state left the physical temperature/moisture range.")
    return arrays


def _evaluate_dynamic_bundle(step_s: float, *, outdoor_scale=1.0, mixing_scale=1.0):
    simulations = {"Off": _simulate_euler("Off", step_s, outdoor_scale=outdoor_scale, mixing_scale=mixing_scale)}
    base = simulations["Off"]
    base_rh = rh_from_t_w(base["mean_t"], base["mean_w"], PRESSURE_PA)
    base_set, base_valid, base_physical = _comfort(
        base["mean_t"], base_rh, np.full(base["mean_t"].shape, BASE_SPEED_M_S)
    )
    base_valid = base_valid & base_physical
    cases = {"Off": {
        "simulation": base, "rh": base_rh, "set": base_set, "valid": base_valid,
        "raw_set": base_set,
        "coverage": np.zeros((len(base["period"]), 3)),
    }}

    for device in ("A", "B", "C"):
        sim = _simulate_euler(device, step_s, outdoor_scale=outdoor_scale, mixing_scale=mixing_scale)
        simulations[device] = sim
        rh = rh_from_t_w(sim["mean_t"], sim["mean_w"], PRESSURE_PA)
        speed = np.full(sim["mean_t"].shape, BASE_SPEED_M_S)
        if device == "A":
            speed[sim["device_on"], 1] = 1.2
            cover = np.zeros(sim["mean_t"].shape)
            cover[:, 1] = Q2B_FAN_COVERAGE_CENTRAL
        else:
            speed[sim["device_on"], 1] = 0.6
            cover = np.ones(sim["mean_t"].shape)
        raw_set, valid, physical = _comfort(sim["mean_t"], rh, speed)
        set_device = _assessed_set(base_set, raw_set, fan=device == "A")
        cases[device] = {
            "simulation": sim, "rh": rh, "set": set_device,
            "raw_set": raw_set,
            "valid": valid & physical, "coverage": cover,
        }

    common_valid = base_valid.copy()
    for device in ("A", "B", "C"):
        common_valid &= cases[device]["valid"]
    for device in Q2B_DEVICES:
        case = cases[device]
        actual_service, credited = _credited_drop(base_set, case["raw_set"], fan=device == "A")
        case["actual_drop"] = actual_service
        case["credited_drop"] = credited
        case["residual"] = _residual_deficit(base_set, case["set"], case["coverage"])
        case["base_set"] = base_set
        case["base_valid"] = base_valid
        case["common_valid"] = common_valid
    return {
        "step_s": float(step_s), "base_set": base_set, "base_valid": base_valid,
        "common_valid": common_valid, "simulations": simulations, "cases": cases,
    }


def _dynamic_summary(bundle):
    step_s = bundle["step_s"]
    base_sim = bundle["simulations"]["Off"]
    dt_h = base_sim["dt_s"][:, None] / 3600.0
    people = base_sim["people"]
    common = bundle["common_valid"]
    total_person_h = float(np.sum(people * dt_h))
    matched_person_h = float(np.sum(people * dt_h * common))
    shared_unknown = total_person_h - matched_person_h
    rows = []
    for device, spec in Q2B_DEVICES.items():
        case = bundle["cases"][device]
        sim = case["simulation"]
        on = sim["device_on"][:, None]
        cover = case["coverage"]
        actual = case["actual_drop"]
        credited = case["credited_drop"]
        valid = case["base_valid"] & case["valid"]
        unknown_fraction = np.where(~case["base_valid"], 1.0,
                                    np.where(~case["valid"], cover, 0.0))
        unknown_person_h = float(np.sum(people * dt_h * unknown_fraction))
        g_actual_active = _weighted_sum(actual, people * dt_h * cover * on, common)
        g_active = _weighted_sum(credited, people * dt_h * cover * on, common)
        g_afterglow = _weighted_sum(credited, people * dt_h * cover * (~on), common)
        g_total = g_active + g_afterglow
        coverage_ph = float(np.sum(people * dt_h * cover * on * common))
        resid = _weighted_sum(case["residual"], people * dt_h, common)
        baseline_resid = _weighted_sum(np.maximum(bundle["base_set"] - TARGET_SET_C, 0.0), people * dt_h, common)
        active_hours = float(np.sum(sim["dt_s"][sim["device_on"]]) / 3600.0)
        power = float(spec["power_kw"])
        energy = active_hours * power
        w_out = _outdoor_states()[sim["period"], None]
        evaporation_l = float(np.sum(
            sim["supply_flow"] * np.maximum(sim["supply_w"] - w_out, 0.0) * sim["dt_s"][:, None]
        ))
        weighted_set = _ratio(_weighted_sum(
            _population_set(bundle["base_set"], case["set"], cover), people * dt_h, common,
        ), matched_person_h)
        rows.append({
            "model": "zoned_dynamic_euler",
            "time_step_s": step_s,
            "device": device,
            "total_scheduled_passenger_h": total_person_h,
            "matched_passenger_h": matched_person_h,
            "shared_unknown_person_h": shared_unknown,
            "unknown_person_h": unknown_person_h,
            "active_coverage_person_h": coverage_ph,
            "G_active_actual_person_C_h": g_actual_active,
            "G_active_person_C_h": g_active,
            "G_afterglow_person_C_h": g_afterglow,
            "G_total_person_C_h": g_total,
            "active_energy_kWh": energy,
            "full_schedule_energy_kWh": energy,
            "modeled_evaporation_L": evaporation_l,
            "efficiency_active_person_C_h_per_kWh": _ratio(g_active, energy),
            "efficiency_total_person_C_h_per_active_kWh": _ratio(g_total, energy),
            "residual_deficit_person_C_h": resid,
            "baseline_deficit_person_C_h": baseline_resid,
            "net_deficit_reduction_person_C_h": baseline_resid - resid,
            "mean_zone_set_device_c": weighted_set,
            "set_unknown_flag": bool(unknown_person_h > 1e-12),
            "efficiency_support_status": (
                "complete common passenger-hour support" if shared_unknown <= 1e-12
                else "known service per full energy only; unknown exposure prevents complete efficiency estimate"
            ),
        })
    return pd.DataFrame(rows)


def _convergence_rows(bundles):
    rows = []
    ordered = sorted(bundles, reverse=True)
    for coarse_s, fine_s in zip(ordered[:-1], ordered[1:]):
        coarse = bundles[coarse_s]
        fine = bundles[fine_s]
        if not math.isclose(coarse_s / fine_s, round(coarse_s / fine_s)):
            raise AssertionError("Step sizes must be integer multiples for aligned convergence checks.")
        ratio = int(round(coarse_s / fine_s))
        for device in Q2B_DEVICES:
            ccase = coarse["cases"][device]
            fcase = fine["cases"][device]
            tsim_c = ccase["simulation"]
            tsim_f = fcase["simulation"]
            if len(tsim_c["period"]) * ratio != len(tsim_f["period"]):
                raise AssertionError("Euler grids do not align.")
            ft = tsim_f["mean_t"].reshape(len(tsim_c["period"]), ratio, 3).mean(axis=1)
            fw = tsim_f["mean_w"].reshape(len(tsim_c["period"]), ratio, 3).mean(axis=1)
            frh = rh_from_t_w(ft, fw, PRESSURE_PA)
            frh_c = ccase["rh"]
            max_t = float(np.max(np.abs(tsim_c["mean_t"] - ft)))
            max_rh = float(np.max(np.abs(frh_c - frh)))

            # Compare service on intervals and zones valid in both resolutions.
            common_pair = (coarse["base_valid"] & fine["base_valid"].reshape(len(tsim_c["period"]), ratio, 3).all(axis=1) &
                           ccase["valid"] & fcase["valid"].reshape(len(tsim_c["period"]), ratio, 3).all(axis=1))
            people_c = tsim_c["people"]
            dt_c_h = tsim_c["dt_s"][:, None] / 3600.0
            on_c = tsim_c["device_on"][:, None]
            cover_c = ccase["coverage"]
            credit_c = ccase["credited_drop"]
            raw_c = ccase["actual_drop"]
            gc_active = _weighted_sum(credit_c, people_c * dt_c_h * cover_c * on_c, common_pair)
            gc_after = _weighted_sum(credit_c, people_c * dt_c_h * cover_c * (~on_c), common_pair)
            gc_total = gc_active + gc_after

            fine_valid = fine["base_valid"] & fcase["valid"]
            cover_f = fcase["coverage"]
            credit_f = fcase["credited_drop"]
            on_f = tsim_f["device_on"][:, None]
            fine_group_mask = np.repeat(common_pair, ratio, axis=0) & fine_valid
            people_f = tsim_f["people"]
            dt_f_h = tsim_f["dt_s"][:, None] / 3600.0
            gf_active = _weighted_sum(credit_f, people_f * dt_f_h * cover_f * on_f, fine_group_mask)
            gf_after = _weighted_sum(credit_f, people_f * dt_f_h * cover_f * (~on_f), fine_group_mask)
            gf_total = gf_active + gf_after
            service_diff_pct = 100.0 * abs(gf_total - gc_total) / max(abs(gf_total), abs(gc_total), 1e-12)
            max_stab = float(max(tsim_c["stability_heat"].max(), tsim_c["stability_moisture"].max()))
            fine_stab = float(max(tsim_f["stability_heat"].max(), tsim_f["stability_moisture"].max()))
            rows.append({
                "device": device,
                "coarse_step_s": coarse_s,
                "fine_step_s": fine_s,
                "max_abs_mean_temperature_change_c": max_t,
                "max_abs_mean_RH_change_percentage_points": max_rh,
                "G_total_coarse_person_C_h": gc_total,
                "G_total_fine_person_C_h": gf_total,
                "G_total_relative_change_pct": service_diff_pct,
                "max_explicit_stability_number_coarse": max_stab,
                "max_explicit_stability_number_fine": fine_stab,
                "pass_T_0p1C": bool(max_t <= 0.1),
                "pass_RH_1pp": bool(max_rh <= 1.0),
                "pass_G_1pct": bool(service_diff_pct <= 1.0),
                "pass_all_tolerances": bool(max_t <= 0.1 and max_rh <= 1.0 and service_diff_pct <= 1.0),
            })
    return pd.DataFrame(rows)


def _dynamic_zone_rows(bundle):
    rows = []
    dt_s = bundle["step_s"]
    people = bundle["simulations"]["Off"]["people"]
    for device, case in bundle["cases"].items():
        sim = case["simulation"]
        set_dev = case["set"]
        set_base = bundle["base_set"]
        cover = case["coverage"]
        base_valid = case["base_valid"]
        valid = base_valid & case["valid"]
        device_on = sim["device_on"]
        actual = case["actual_drop"]
        credited = case["credited_drop"]
        residual = case["residual"]
        experienced_set = _population_set(set_base, set_dev, cover)
        for k, zone in enumerate(Q2B_ZONE_NAMES):
            for i in range(len(sim["period"])):
                covered_fraction = float(cover[i, k])
                drop = float(credited[i, k]) * covered_fraction
                pch = float(people[i, k] * dt_s / 3600.0)
                supported = bool(case["common_valid"][i, k])
                active_g = drop * pch if device_on[i] and supported else 0.0
                after_g = drop * pch if (device != "Off" and not device_on[i] and supported) else 0.0
                rows.append({
                    "model": "zoned_dynamic_euler",
                    "time_step_s": dt_s,
                    "time_start_min": sim["time_start_s"][i] / 60.0,
                    "time_end_min": (sim["time_start_s"][i] + dt_s) / 60.0,
                    "period": int(sim["period"][i]) + 1,
                    "device": device,
                    "device_on": bool(device_on[i]),
                    "zone": zone,
                    "area_m2": float(Q2B_ZONE_AREA_M2[k]),
                    "occupants": float(people[i, k]),
                    "temperature_c": float(sim["mean_t"][i, k]),
                    "relative_humidity_pct": float(case["rh"][i, k]),
                    "set_baseline_c": float(set_base[i, k]),
                    "set_device_c": float(set_dev[i, k]),
                    "set_device_raw_c": float(case["raw_set"][i, k]),
                    "set_weighted_by_coverage_c": float(experienced_set[i, k]),
                    "set_known_flag": bool(valid[i, k]),
                    "common_comparison_support": supported,
                    "covered_fraction": covered_fraction,
                    "actual_positive_drop_c": float(actual[i, k]),
                    "credited_drop_c": float(credited[i, k]),
                    "active_G_person_C_h": active_g,
                    "afterglow_G_person_C_h": after_g,
                    "residual_deficit_person_C_h": float(residual[i, k] * pch) if supported else 0.0,
                    "device_power_kw": float(Q2B_DEVICES[device]["power_kw"] if device_on[i] and k == 1 else 0.0),
                    "device_nameplate_power_kw": float(Q2B_DEVICES[device]["power_kw"]),
                    # Device electricity is recorded once, at the central
                    # installation zone, so summing this ledger is valid.
                    "device_energy_increment_kWh": float(Q2B_DEVICES[device]["power_kw"] * dt_s / 3600.0 if device_on[i] and k == 1 else 0.0),
                    "device_energy_recording_basis": "full device energy assigned to central installation zone; other zones zero",
                    "unknown_person_h_increment": float(pch * (
                        1.0 if not base_valid[i, k] else
                        (covered_fraction if not case["valid"][i, k] else 0.0)
                    )),
                })
    return pd.DataFrame(rows)


def _q2b_decision_comparison(summary, whole_details, zoned_details, dynamic_bundle):
    """Compare spatial hotspots, 0.5°C diagnostic timing and resources on one 60-minute window."""
    dynamic_summary = _dynamic_summary(dynamic_bundle).set_index("device")
    summary_by_model = {name: group.set_index("device") for name, group in summary.groupby("model")}
    all_summary = pd.concat([
        summary.loc[summary["model"].ne("zoned_dynamic_euler")],
        dynamic_summary.reset_index(),
    ], ignore_index=True)
    total_window_person_h = float(all_summary["total_scheduled_passenger_h"].max())
    matched_values = all_summary["matched_passenger_h"].to_numpy(dtype=float)
    full_shared_window = bool(
        np.allclose(matched_values, total_window_person_h, rtol=0.0, atol=1e-10)
        and np.allclose(all_summary["unknown_person_h"].to_numpy(dtype=float), 0.0, rtol=0.0, atol=1e-10)
        and np.allclose(all_summary["shared_unknown_person_h"].to_numpy(dtype=float), 0.0, rtol=0.0, atol=1e-10)
    )
    support_basis = (
        f"full shared 15/30/15-min window; {total_window_person_h:.6g} passenger-hours; all model/device SET valid"
        if full_shared_window else
        "model-specific valid passenger-hour windows; unknown exposure prevents direct service comparison"
    )
    shared_matched_person_h = float(np.min(matched_values)) if len(matched_values) else math.nan
    records = []
    on_period = 1
    on_start_min = float(Q2B_DURATION_H[:on_period].sum() * 60.0)
    on_end_min = float(Q2B_DURATION_H[:on_period + 1].sum() * 60.0)
    window_min = float(Q2B_DURATION_H.sum() * 60.0)

    def hotspot(values, valid, *, time_min=None, average_only=False):
        values, valid = np.asarray(values, dtype=float), np.asarray(valid, dtype=bool)
        if not valid.any():
            return "unknown", math.nan, math.nan
        if average_only:
            return "Whole station average", float(np.max(values[valid])), math.nan
        if values.ndim == 1:
            idx = int(np.flatnonzero(valid)[np.argmax(values[valid])])
            return Q2B_ZONE_NAMES[idx], float(values[idx]), math.nan
        masked = np.where(valid, values, -np.inf)
        flat = int(np.argmax(masked))
        i, k = np.unravel_index(flat, values.shape)
        return Q2B_ZONE_NAMES[k], float(values[i, k]), float(time_min[i]) if time_min is not None else math.nan

    def first_steady_hit(details, device):
        coverage = np.asarray(details["coverage"][device][on_period], dtype=float)
        credited = np.asarray(details["credited_drop"][device][on_period], dtype=float)
        valid = np.asarray(details["validity"][device][on_period], dtype=bool)
        eligible = (coverage > 0.0) & valid
        hits = np.flatnonzero(eligible & (credited >= Q2B_DIAGNOSTIC_DROP_C))
        unknown = bool(((coverage > 0.0) & ~valid).any())
        if len(hits):
            idx = int(hits[0])
            label = Q2B_ZONE_NAMES[idx]
            return label, math.nan, float(credited[idx]), "attained_steady_snapshot", unknown
        return "unknown" if unknown else "none", math.nan, math.nan, (
            "first_time_unknown" if unknown else "not_reached"
        ), unknown

    def first_dynamic_hit(device):
        case = dynamic_bundle["cases"][device]
        sim = case["simulation"]
        on = np.asarray(sim["device_on"], dtype=bool)
        coverage = np.asarray(case["coverage"], dtype=float)
        valid = np.asarray(case["base_valid"] & case["valid"], dtype=bool)
        credited = np.asarray(case["credited_drop"], dtype=float)
        applicable = on[:, None] & (coverage > 0.0)
        known = applicable & valid
        hits = np.argwhere(known & (credited >= Q2B_DIAGNOSTIC_DROP_C))
        unknown = bool((applicable & ~valid).any())
        if len(hits):
            i, k = map(int, hits[0])
            event_end = float((sim["time_start_s"][i] + sim["dt_s"][i]) / 60.0)
            earlier_unknown = bool((applicable & ~valid)[:i].any())
            status = "attained_but_first_time_unknown" if earlier_unknown else "attained"
            return Q2B_ZONE_NAMES[k], event_end, float(credited[i, k]), status, unknown
        return "unknown" if unknown else "none", math.nan, math.nan, (
            "first_time_unknown" if unknown else "not_reached"
        ), unknown

    for model in ("whole_station_steady", "zoned_steady", "zoned_dynamic_euler"):
        rows = (dynamic_summary if model == "zoned_dynamic_euler" else summary_by_model[model])
        details = whole_details if model == "whole_station_steady" else zoned_details
        for device in Q2B_DEVICES:
            row = rows.loc[device]
            if model == "zoned_dynamic_euler":
                sim = dynamic_bundle["simulations"][device]
                on_idx = (np.flatnonzero(sim["device_on"]) if device != "Off"
                          else np.arange(len(sim["device_on"])))
                times = sim["time_mean_s"][on_idx] / 60.0
                case = dynamic_bundle["cases"][device]
                base_values = dynamic_bundle["base_set"][on_idx]
                base_valid = dynamic_bundle["base_valid"][on_idx]
                coverage = case["coverage"][on_idx]
                device_values = _hottest_set(base_values, case["set"][on_idx], coverage)
                device_valid = base_valid & case["valid"][on_idx]
                baseline_hotspot = hotspot(base_values, base_valid, time_min=times)
                device_hotspot = hotspot(device_values, device_valid, time_min=times)
                first = first_dynamic_hit(device) if device != "Off" else (
                    "none", math.nan, math.nan, "not_applicable", False
                )
            else:
                base = np.asarray(details["base_set"][on_period], dtype=float)
                base_valid = np.asarray(details["base_valid"][on_period], dtype=bool)
                state = np.asarray(details["states"][device][on_period], dtype=float)
                coverage = np.asarray(details["coverage"][device][on_period], dtype=float)
                device_values = _hottest_set(base, state, coverage)
                device_valid = np.asarray(details["validity"][device][on_period], dtype=bool)
                average_only = model == "whole_station_steady"
                baseline_hotspot = hotspot(base, base_valid, average_only=average_only)
                device_hotspot = hotspot(device_values, device_valid, average_only=average_only)
                first = first_steady_hit(details, device) if device != "Off" else (
                    "none", math.nan, math.nan, "not_applicable", False
                )
                if average_only and first[0] not in ("none", "unknown"):
                    first = (
                        "Central waiting fan footprint" if device == "A" else "Whole station average",
                        first[1], first[2], first[3], first[4],
                    )

            first_zone, first_time, first_drop, first_status, on_unknown = first
            water_unknown = device in ("B", "C")
            records.append({
                "model": model,
                "time_step_s": float(dynamic_bundle["step_s"]) if model == "zoned_dynamic_euler" else math.nan,
                "device": device,
                "comparison_window_min": window_min,
                "support_basis": support_basis,
                "shared_matched_passenger_h": shared_matched_person_h,
                "device_on_start_min": on_start_min,
                "device_on_end_min": on_end_min,
                "diagnostic_threshold_C": Q2B_DIAGNOSTIC_DROP_C,
                "baseline_hotspot_zone": baseline_hotspot[0],
                "baseline_hotspot_SET_C": baseline_hotspot[1],
                "baseline_hotspot_time_min": baseline_hotspot[2],
                "device_hotspot_zone": device_hotspot[0],
                "device_hotspot_SET_C": device_hotspot[1],
                "device_hotspot_time_min": device_hotspot[2],
                "first_diagnostic_zone": first_zone,
                "first_diagnostic_time_min": first_time,
                "first_diagnostic_improvement_C": first_drop,
                "first_diagnostic_status": first_status,
                "first_diagnostic_time_basis": (
                    "steady snapshot; transition time unresolved" if model != "zoned_dynamic_euler"
                    else f"first {dynamic_bundle['step_s']:g}-second interval end during 15–45 min on pulse"
                ),
                "scheduled_passenger_h": float(row["total_scheduled_passenger_h"]),
                "matched_passenger_h": float(row["matched_passenger_h"]),
                "unknown_person_h": float(row["unknown_person_h"]),
                "set_unknown_flag": bool(row["set_unknown_flag"]),
                "G_active_person_C_h": float(row["G_active_person_C_h"]),
                "G_afterglow_person_C_h": float(row["G_afterglow_person_C_h"]),
                "G_total_person_C_h": float(row["G_total_person_C_h"]),
                "active_energy_kWh": float(row["active_energy_kWh"]),
                "full_schedule_energy_kWh": float(row["full_schedule_energy_kWh"]),
                "water_use_L": 0.0 if not water_unknown else math.nan,
                "modeled_evaporation_L": float(row["modeled_evaporation_L"]),
                "water_data_status": (
                    "makeup water unknown; modeled evaporation uses assumed dry-air supply and humidity lift; bleed/drift omitted" if water_unknown
                    else "not applicable; no evaporative water use modeled"
                ),
                "field_measurement_status": "unknown; illustrative scenario only",
            })
    return pd.DataFrame(records)


def _sensitivity_rows(base_bundle):
    cases = [
        ("outdoor_exchange", 0.5, {"outdoor_scale": 0.5, "mixing_scale": 1.0}),
        ("interzone_mixing", 0.5, {"outdoor_scale": 1.0, "mixing_scale": 0.5}),
    ]
    base_summary = _dynamic_summary(base_bundle).set_index("device")
    rows = []
    for parameter, factor, kwargs in cases:
        bundle = _evaluate_dynamic_bundle(10.0, **kwargs)
        summary = _dynamic_summary(bundle).set_index("device")
        for device in ("Off", "A", "B", "C"):
            base_row, row = base_summary.loc[device], summary.loc[device]
            rows.append({
                "perturbed_parameter": parameter,
                "factor": factor,
                "device": device,
                "G_active_person_C_h": float(row["G_active_person_C_h"]),
                "G_afterglow_person_C_h": float(row["G_afterglow_person_C_h"]),
                "G_total_person_C_h": float(row["G_total_person_C_h"]),
                "delta_G_total_person_C_h": float(row["G_total_person_C_h"] - base_row["G_total_person_C_h"]),
                "delta_G_total_pct": (100.0 * (row["G_total_person_C_h"] - base_row["G_total_person_C_h"]) /
                                       base_row["G_total_person_C_h"] if base_row["G_total_person_C_h"] > 0 else math.nan),
                "active_energy_kWh": float(row["active_energy_kWh"]),
                "residual_deficit_person_C_h": float(row["residual_deficit_person_C_h"]),
                "unknown_person_h": float(row["unknown_person_h"]),
                "max_temperature_c": float(np.max(bundle["simulations"][device]["mean_t"])),
                "max_RH_pct": float(np.max(bundle["cases"][device]["rh"])),
            })
    return pd.DataFrame(rows)


def _checks(q2a: pd.DataFrame, summaries: pd.DataFrame, bundles,
            q2a_queue: pd.DataFrame | None = None,
            q2b_decisions: pd.DataFrame | None = None):
    for rh in Q2A_RH_LEVELS:
        group = q2a.loc[q2a["relative_humidity_pct"].eq(rh)].set_index("system")
        off = group.loc["Off"]
        if not np.isclose(off["G_person_C_h"], 0.0) or not np.isclose(off["comparison_energy_kWh"], 0.0):
            raise AssertionError("Q2a Off must have zero credited service and device energy.")
        if not group["matched_passenger_h"].nunique() == 1:
            raise AssertionError("Q2a comparisons must use one matched passenger-hour window.")
        if (group.loc[["A", "B", "C"], "coverage_fraction"] > 1.0 + 1e-12).any():
            raise AssertionError("Q2a coverage cannot exceed 100%.")
        if (group["G_actual_person_C_h"] + 1e-10 < group["G_person_C_h"]).any():
            raise AssertionError("Q2a credited G must not exceed the uncapped actual G.")
        evaporative = group.loc[["B", "C"]]
        if not evaporative["wet_bulb_limit_pass"].all():
            raise AssertionError("Q2a evaporative supply must remain at or above the outdoor wet bulb.")
        if (evaporative["max_supply_temperature_drop_C"] >
                evaporative["device_temperature_drop_cap_C"] + 1e-8).any():
            raise AssertionError("Q2a evaporative supply must respect the device temperature-drop cap.")

    if q2a_queue is not None:
        expected_profiles = set(Q2A_QUEUE_PROFILES)
        if set(q2a_queue["position_scenario"].unique()) != expected_profiles or len(q2a_queue) != 36:
            raise AssertionError("Q2a queue table must contain all 3 position scenarios × RH levels × devices.")
        if not np.allclose(
            q2a_queue["full_schedule_covered_passenger_h"] + q2a_queue["full_schedule_uncovered_passenger_h"],
            q2a_queue["full_schedule_passenger_h"], rtol=0.0, atol=1e-10,
        ):
            raise AssertionError("Q2a queue scenarios must conserve full-schedule passenger-hours.")
        if (q2a_queue["effective_beneficiary_person_h"] > q2a_queue["footprint_passenger_h"] + 1e-10).any():
            raise AssertionError("Q2a effective beneficiaries cannot exceed occupants inside the effective footprint.")
        if (q2a_queue["diagnostic_beneficiary_person_h"] > q2a_queue["effective_beneficiary_person_h"] + 1e-10).any():
            raise AssertionError("Q2a threshold-qualified beneficiaries cannot exceed beneficiaries with positive credited improvement.")
        uniform = q2a_queue.loc[q2a_queue["position_scenario"].eq("uniform")].sort_values(
            ["relative_humidity_pct", "system"]
        ).reset_index(drop=True)
        baseline = q2a.sort_values(["relative_humidity_pct", "system"]).reset_index(drop=True)
        for column in (
            "coverage_fraction", "coverage_passenger_h", "G_actual_person_C_h", "G_person_C_h",
            "comparison_energy_kWh", "full_schedule_energy_kWh", "residual_deficit_person_C_h",
            "unknown_person_h",
        ):
            if not np.allclose(uniform[column], baseline[column], rtol=0.0, atol=1e-10, equal_nan=True):
                raise AssertionError(f"Uniform Q2a queue results must reproduce the baseline column {column}.")

    off_rows = summaries.loc[summaries["device"].eq("Off")]
    if not np.allclose(off_rows["G_active_person_C_h"], 0.0) or not np.allclose(off_rows["G_afterglow_person_C_h"], 0.0):
        raise AssertionError("Each Q2b model's independent Off baseline must have zero incremental G.")
    if not np.allclose(off_rows["active_energy_kWh"], 0.0):
        raise AssertionError("Q2b Off baselines must consume no device electricity.")
    for step_s, bundle in bundles.items():
        if bundle["step_s"] != step_s:
            raise AssertionError("Dynamic bundle step label mismatch.")
        off, fan = bundle["simulations"]["Off"], bundle["simulations"]["A"]
        if not np.allclose(off["mean_t"], fan["mean_t"], rtol=0, atol=1e-12):
            raise AssertionError("Q2b A must change local SET through airspeed, not zone air temperature.")
        if not np.allclose(off["mean_w"], fan["mean_w"], rtol=0, atol=1e-12):
            raise AssertionError("Q2b A must not alter zone humidity ratio.")
        for device, sim in bundle["simulations"].items():
            if max(float(sim["stability_heat"].max()), float(sim["stability_moisture"].max())) > 0.2 + 1e-12:
                raise AssertionError(f"Q2b Euler stability indicator exceeds 0.2 for {device} at {step_s:g} s.")
            if float(np.abs(sim["heat_residual"]).max()) > 1e-8:
                raise AssertionError("Q2b explicit heat update does not close its discrete balance.")
            if float(np.abs(sim["moisture_residual"]).max()) > 1e-10:
                raise AssertionError("Q2b explicit moisture update does not close its discrete balance.")
            if float(np.abs(sim["interzone_heat_sum"]).max()) > 1e-8 or float(np.abs(sim["interzone_moisture_sum"]).max()) > 1e-12:
                raise AssertionError("Symmetric interzone exchange must cancel in the station-wide balance.")
    if q2b_decisions is not None:
        expected_models = {"whole_station_steady", "zoned_steady", "zoned_dynamic_euler"}
        if len(q2b_decisions) != 12 or set(q2b_decisions["model"].unique()) != expected_models:
            raise AssertionError("Q2b decision comparison must cover 3 model layers × 4 devices.")
        if set(q2b_decisions["device"].unique()) != set(Q2B_DEVICES):
            raise AssertionError("Q2b decision comparison must preserve Off/A/B/C inputs.")
        if not np.allclose(q2b_decisions["diagnostic_threshold_C"], Q2B_DIAGNOSTIC_DROP_C):
            raise AssertionError("Q2b diagnostic improvement threshold must be explicit and consistent.")
        full_schedule_ph = float(Q2B_PEOPLE @ Q2B_DURATION_H)
        direct = q2b_decisions["support_basis"].str.startswith("full shared 15/30/15-min window")
        if q2b_decisions["unknown_person_h"].max() <= 1e-12:
            if not direct.all() or not np.allclose(q2b_decisions["shared_matched_passenger_h"], full_schedule_ph):
                raise AssertionError("Q2b service comparison must assert the full common passenger-hour window.")
        elif direct.any():
            raise AssertionError("Q2b with unknown exposure must not claim a direct common-window comparison.")
        if not q2b_decisions["field_measurement_status"].str.contains("unknown").all():
            raise AssertionError("Q2b scenario output must keep field measurements explicitly unknown.")
    return {
        "q2a_off_zero_G_and_energy": True,
        "q2a_shared_matched_window": True,
        "q2a_fan_actual_G_ge_credited_G": True,
        "q2a_queue_occupants_conserved": q2a_queue is not None,
        "q2a_uniform_queue_reproduces_baseline": q2a_queue is not None,
        "q2b_off_zero_G_and_energy_for_each_model": True,
        "q2b_decision_rows_use_common_window_or_flag_unknown": q2b_decisions is not None,
        "q2b_fan_air_state_matches_off": True,
        "q2b_euler_balance_residuals_within_tolerance": True,
        "q2b_symmetric_interzone_exchange_cancels": True,
        "q2b_explicit_stability_indicator_max_0p2": True,
        "q2b_dynamic_steps_s": list(map(float, Q2B_STEP_S)),
        "q2b_geometry_area_m2": float(Q2B_ZONE_AREA_M2.sum()),
    }


def _make_q2a_figure(table: pd.DataFrame, queue: pd.DataFrame, path: Path):
    """Compare the same service metric with consistent device encodings."""
    apply_style()
    rh_levels = list(Q2A_RH_LEVELS)
    systems = ("A", "B", "C")
    markers = {"Off": "D", "A": "o", "B": "s", "C": "^"}
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 9.4))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.80, bottom=0.105, wspace=0.30, hspace=0.57)

    def humidity_panel(ax, column, ylabel, letter, title, include_off=False):
        for device in (("Off",) + systems if include_off else systems):
            rows = table.loc[table["system"].eq(device)].set_index("relative_humidity_pct").loc[rh_levels]
            ax.plot(rh_levels, rows[column], color=COLORS[device], marker=markers[device],
                    ms=6.0, lw=2.0, linestyle="--" if device == "Off" else "-",
                    markeredgecolor="white", markeredgewidth=0.7, label=device, zorder=3)
        ax.set_xticks(rh_levels, [f"{rh:.0f}" for rh in rh_levels])
        ax.set_xlabel("Relative humidity (%)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(31, 79)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.13)
        style_axes(ax, grid="y")
        panel_label(ax, letter, title)

    humidity_panel(axes[0, 0], "G_person_C_h", "Credited service, G (person·°C·h)",
                   "a", "Cooling service")
    humidity_panel(axes[0, 1], "efficiency_person_C_h_per_kWh", "G / electricity (person·°C·h/kWh)",
                   "b", "Electrical efficiency")
    humidity_panel(axes[0, 2], "residual_deficit_person_C_h", "Residual SET deficit (person·°C·h)",
                   "c", "Remaining discomfort", include_off=True)

    selected = queue.loc[queue["relative_humidity_pct"].eq(55.0)]
    profiles = list(Q2A_QUEUE_PROFILES)
    x = np.arange(len(profiles))
    for device in systems:
        rows = selected.loc[selected["system"].eq(device)].set_index("position_scenario").loc[profiles]
        axes[1, 0].plot(x, rows["G_person_C_h"], color=COLORS[device], marker=markers[device],
                        lw=2.0, ms=6.0, markeredgecolor="white", markeredgewidth=0.7, zorder=3)
    axes[1, 0].set_xticks(x, ["Dispersed\n0.5×", "Uniform\n1×", "Concentrated\n2×"])
    axes[1, 0].set_xlabel("Inner-ring density weight · RH 55%")
    axes[1, 0].set_ylabel("Credited service, G (person·°C·h)")
    axes[1, 0].set_xlim(-0.18, 2.18)
    axes[1, 0].set_ylim(bottom=0)
    axes[1, 0].margins(y=0.17)
    style_axes(axes[1, 0], grid="y")
    panel_label(axes[1, 0], "d", "Queue position sensitivity")

    x = np.arange(len(rh_levels))
    a_rows = table.loc[table["system"].eq("A")].set_index("relative_humidity_pct").loc[rh_levels]
    actual = axes[1, 1].bar(x - 0.18, a_rows["G_actual_person_C_h"], 0.32,
                             label="Raw SET prediction", color=COLORS["Off"], zorder=3)
    credited = axes[1, 1].bar(x + 0.18, a_rows["G_person_C_h"], 0.32,
                               label="Credited · 3°C cap", color=COLORS["A"], zorder=3)
    for bars in (actual, credited):
        axes[1, 1].bar_label(bars, fmt="%.1f", padding=3, fontsize=8, color=COLORS["ink"])
    axes[1, 1].set_xticks(x, [f"{rh:.0f}" for rh in rh_levels])
    axes[1, 1].set_xlabel("Relative humidity (%)")
    axes[1, 1].set_ylabel("Service, G (person·°C·h)")
    axes[1, 1].set_ylim(0, max(a_rows["G_actual_person_C_h"].max(), a_rows["G_person_C_h"].max()) * 1.36)
    axes[1, 1].legend(loc="upper left", frameon=False, fontsize=8, handlelength=1.4)
    style_axes(axes[1, 1], grid="y")
    panel_label(axes[1, 1], "e", "Fan A: effect of the credit cap")

    # Coverage is a modeled spatial limit, independent of the comfort benefit.
    coverage = table.loc[table["relative_humidity_pct"].eq(55.0)].set_index("system").loc[list(systems)]
    y = np.arange(len(systems))
    axes[1, 2].barh(y, np.full(3, 100.0), height=0.52, color=COLORS["grid"], zorder=2)
    axes[1, 2].barh(y, coverage["coverage_fraction"] * 100.0, height=0.52,
                      color=[COLORS[d] for d in systems], zorder=3)
    for i, device in enumerate(systems):
        fraction = float(coverage.loc[device, "coverage_fraction"]) * 100.0
        area = float(coverage.loc[device, "effective_footprint_m2"])
        axes[1, 2].text(fraction / 2.0, i, f"{fraction:.0f}%", color="white", weight="bold",
                         fontsize=10, ha="center", va="center")
        axes[1, 2].text(103.0, i, f"{area:g} m²", color=COLORS["ink"], fontsize=9,
                         ha="left", va="center")
    axes[1, 2].set_yticks(y, list(systems))
    axes[1, 2].invert_yaxis()
    axes[1, 2].set_ylim(2.75, -0.65)
    axes[1, 2].set_xlim(0, 122)
    axes[1, 2].set_xticks([0, 25, 50, 75, 100])
    axes[1, 2].set_xlabel("Shelter area covered (%)")
    axes[1, 2].text(0, 2.53, "C: 48 m² nominal → 30 m² effective", fontsize=8.3, color=COLORS["muted"])
    style_axes(axes[1, 2], grid="x")
    panel_label(axes[1, 2], "f", "Coverage within the 30 m² shelter")

    unknown = table.groupby("relative_humidity_pct")["shared_unknown_person_h"].first()
    excluded = "; ".join(f"{rh:.0f}% RH: {unknown.loc[rh]:.2f}" for rh in rh_levels)
    finish_figure(fig, "Q2a  |  Device performance in a waiting shelter",
                  "Uniform queue · shared SET-valid comparison window · illustrative scenario")
    handles = [Line2D([0], [0], color=COLORS[d], marker=markers[d], lw=2,
                      ls="--" if d == "Off" else "-", label="Off baseline" if d == "Off" else f"Device {d}")
               for d in ("Off", "A", "B", "C")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.895),
               ncol=4, frameon=False, columnspacing=2.4, handlelength=2.7)
    fig.text(0.065, 0.024, f"Excluded shared exposure (passenger·h): {excluded}.  G = reduction in SET deficit above 26°C.",
             fontsize=8.2, color=COLORS["muted"], ha="left")
    save_figure(fig, path)
    plt.close(fig)


def _make_q2b_figure(zones: pd.DataFrame, summary: pd.DataFrame, decisions: pd.DataFrame,
                    whole_details: dict, path: Path):
    """Show transport, local comfort and delayed service on a common time axis."""
    apply_style()
    zone_styles = {"Entrance": (":", "o"), "Central waiting": ("-", "s"), "Platform edge": ("--", "^")}
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.0))
    fig.subplots_adjust(left=0.073, right=0.975, top=0.775, bottom=0.105,
                        wspace=0.27, hspace=0.52)
    on_start, on_end = 15.0, 45.0
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.axvspan(on_start, on_end, color="#FFE082", alpha=0.28, zorder=0)
        ax.axvline(on_start, color=COLORS["Off"], lw=0.7, ls=(0, (3, 4)), zorder=1)
        ax.axvline(on_end, color=COLORS["Off"], lw=0.7, ls=(0, (3, 4)), zorder=1)
        ax.set_xlim(0, 60)
        ax.set_xticks([0, 15, 30, 45, 60])
        ax.set_xlabel("Elapsed time (min)")
        style_axes(ax, grid="y")
    style_axes(axes[1, 1], grid="y")

    # Zone-by-zone air-temperature propagation for the representative B supply case.
    for device in ("Off", "B"):
        for zone in Q2B_ZONE_NAMES:
            d = zones.loc[zones["device"].eq(device) & zones["zone"].eq(zone)]
            linestyle, marker = zone_styles[zone]
            markevery = max(1, int(round(600.0 / float(d["time_step_s"].iloc[0]))))
            axes[0, 0].plot(d["time_start_min"], d["temperature_c"],
                            color=COLORS[device], lw=1.9 if device == "B" else 1.3,
                            ls=linestyle, marker=marker, markevery=(0, markevery), ms=3.3,
                            markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    axes[0, 0].set_ylabel("Zone air temperature (°C)")
    panel_label(axes[0, 0], "a", "Propagation of B cooling")
    whole_b_by_period = np.asarray(whole_details["air_temperature"]["B"], dtype=float).mean(axis=1)
    edges = np.r_[0.0, np.cumsum(Q2B_DURATION_H) * 60.0]
    reference_x = np.array([edges[0], edges[1], edges[1], edges[2], edges[2], edges[3]])
    reference_y = np.repeat(whole_b_by_period, 2)
    axes[0, 0].plot(reference_x, reference_y, color=COLORS["unknown"], ls=(0, (5, 3)), lw=1.8, zorder=2)

    # Local fan coverage is separated from the remainder of the waiting zone.
    for device in ("Off", "A", "B", "C"):
        d = zones.loc[zones["device"].eq(device) & zones["zone"].eq("Central waiting")]
        axes[0, 1].plot(d["time_start_min"], d["set_device_c"], color=COLORS[device],
                        lw=2.0 if device != "Off" else 1.4,
                        ls="--" if device == "Off" else "-", zorder=3)
    axes[0, 1].axhline(TARGET_SET_C, color=COLORS["warning"], ls=":", lw=1.3)
    axes[0, 1].text(58.8, TARGET_SET_C + 0.18, "26°C target", ha="right", va="bottom",
                    fontsize=8.2, color=COLORS["warning"])
    axes[0, 1].text(0.02, 0.13, "A: local fan footprint (20% of central zone)",
                    transform=axes[0, 1].transAxes, fontsize=8.1, color=COLORS["muted"])
    axes[0, 1].set_ylim(bottom=TARGET_SET_C - 0.45)
    axes[0, 1].set_ylabel("SET (°C)")
    panel_label(axes[0, 1], "b", "Central waiting comfort")

    for device in ("Off", "B"):
        for zone in Q2B_ZONE_NAMES:
            d = zones.loc[zones["device"].eq(device) & zones["zone"].eq(zone)]
            linestyle, marker = zone_styles[zone]
            markevery = max(1, int(round(600.0 / float(d["time_step_s"].iloc[0]))))
            axes[1, 0].plot(d["time_start_min"], d["relative_humidity_pct"],
                            color=COLORS[device], lw=1.9 if device == "B" else 1.3,
                            ls=linestyle, marker=marker, markevery=(0, markevery), ms=3.3,
                            markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    axes[1, 0].set_ylabel("Relative humidity (%)")
    panel_label(axes[1, 0], "c", "Humidity response")

    dynamic = summary.loc[summary["model"].eq("zoned_dynamic_euler")].set_index("device")
    devices = ["A", "B", "C"]
    x = np.arange(len(devices))
    active = dynamic.loc[devices, "G_active_person_C_h"].to_numpy()
    carryover = dynamic.loc[devices, "G_afterglow_person_C_h"].to_numpy()
    bar_colors = [COLORS[d] for d in devices]
    axes[1, 1].bar(x, active, 0.52, color=bar_colors, zorder=3)
    axes[1, 1].bar(x, carryover, 0.52, bottom=active, color=bar_colors,
                   alpha=0.35, edgecolor=bar_colors, hatch="///", linewidth=0.7, zorder=3)
    for position, total in zip(x, active + carryover):
        axes[1, 1].annotate(f"{total:.1f}", (position, total), xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom",
                            color=COLORS["ink"], weight="bold", fontsize=9)
    axes[1, 1].set_xticks(x, devices)
    axes[1, 1].set_xlabel("Device")
    axes[1, 1].set_ylim(0, float(np.max(active + carryover)) * 1.30)
    axes[1, 1].set_ylabel("Credited G (person·°C·h)")
    panel_label(axes[1, 1], "d", "Service during and after operation")
    axes[1, 1].legend(handles=[Patch(facecolor=COLORS["ink"], label="During on-pulse"),
                                Patch(facecolor=COLORS["Off"], alpha=0.4, hatch="///", label="After shutoff")],
                      loc="upper left", ncol=2, frameon=False, fontsize=8, handlelength=1.4,
                      columnspacing=1.3)

    finish_figure(fig, "Q2b  |  Cooling dynamics in a three-zone station",
                  "120 m² station · device on from 15 to 45 min (shaded) · illustrative scenario")
    device_handles = [Line2D([0], [0], color=COLORS[d], lw=2,
                             ls="--" if d == "Off" else "-",
                             label="Off baseline" if d == "Off" else f"Device {d}")
                      for d in ("Off", "A", "B", "C")]
    device_handles.append(Line2D([0], [0], color=COLORS["unknown"], lw=1.8,
                                  ls=(0, (5, 3)), label="Whole-station B · steady"))
    fig.legend(handles=device_handles, loc="upper center", bbox_to_anchor=(0.52, 0.907),
               ncol=5, frameon=False, fontsize=9, handlelength=2.5, columnspacing=1.9)
    zone_handles = [Line2D([0], [0], color=COLORS["ink"], lw=1.5,
                           ls=zone_styles[z][0], marker=zone_styles[z][1], ms=4,
                           label=z) for z in Q2B_ZONE_NAMES]
    fig.legend(handles=zone_handles, loc="upper center", bbox_to_anchor=(0.52, 0.865),
               ncol=3, frameon=False, fontsize=8.7, handlelength=2.7, columnspacing=2.5,
               title="Zone key for panels (a) and (c)", title_fontsize=8)
    dynamic_unknown = decisions.loc[decisions["model"].eq("zoned_dynamic_euler")].set_index("device")["unknown_person_h"]
    unknown_text = ", ".join(f"{d} {dynamic_unknown.loc[d]:.2f}" for d in Q2B_DEVICES)
    fig.text(0.073, 0.025,
             f"SET-unknown exposure (passenger·h): {unknown_text}.  Entrance/platform traces overlap under symmetric assumptions.",
             ha="left", fontsize=8.1, color=COLORS["muted"])
    save_figure(fig, path)
    plt.close(fig)


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def run(out: Path, figures: Path, *, section: str = "all"):
    """Write reproducible Q2 results; section supports the legacy script entrypoints."""
    if section not in ("all", "q2a", "q2b"):
        raise ValueError("section must be all, q2a or q2b.")
    out, figures = Path(out), Path(figures)
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    q2a = _run_q2a()
    q2a_queue = _q2a_queue_sensitivity()
    q2a_artifacts = {}
    if section in ("all", "q2a"):
        q2a.to_csv(out / "q2a_devices.csv", index=False, float_format="%.8g")
        q2a_queue.to_csv(out / "q2a_queue_sensitivity.csv", index=False, float_format="%.10g")
        _make_q2a_figure(q2a, q2a_queue, figures / "q2a_devices.png")
        assumptions = {
            "status": "illustrative assumptions; conditional rankings, not field measurements",
            "electrical_power_unit_interpretation": POWER_UNIT_INTERPRETATION,
            "prompt_inputs": {
                "A": {"rated_power_kw": 0.25, "maximum_perceived_drop_c": 3.0},
                "B": {"rated_power_kw": 1.20, "maximum_air_drop_c": 5.0},
                "C": {"rated_power_kw": 2.50, "maximum_air_drop_c": 8.0},
            },
            "scenario_assumptions": {
                "air_temperature_c": Q2A_T_C.tolist(),
                "relative_humidity_scenarios_pct": list(Q2A_RH_LEVELS),
                "people_present_each_period": Q2A_PEOPLE.tolist(),
                "period_duration_h": Q2A_DURATION_H.tolist(),
                "shelter_area_m2": Q2A_AREA_M2,
                "device_footprints_m2": {name: spec["footprint_m2"] for name, spec in Q2A_SYSTEMS.items()},
                "device_local_speed_m_s": {name: spec["speed_m_s"] for name, spec in Q2A_SYSTEMS.items()},
                "mean_radiant_temperature_c": RADIANT_C,
                "target_set_c": TARGET_SET_C,
                "pressure_pa": PRESSURE_PA, "met": MET, "clo": CLO,
                "evaporative_effectiveness": EVAP_EFFECTIVENESS,
                "ring_areas_m2": Q2A_RING_AREAS_M2.tolist(),
                "inner_ring_density_scenarios": Q2A_QUEUE_PROFILES,
            },
            "service_metric": "positive reduction of same-time SET deficit, capped at the target; person·°C·h divided by electrical kWh",
            "fan_limit": "assessed SET = max(raw SET, baseline SET−3°C); raw prediction remains diagnostic",
            "limits": [
                "Supply conditions assumed throughout each footprint; outdoor dilution not resolved, so local cooling is optimistic.",
                "SET is a comparative comfort proxy; target does not establish heat safety.",
                "B/C water use unknown because shelter-device airflow is not supplied.",
                "Each RH comparison uses the same SET-valid periods; excluded passenger-hours are reported.",
            ],
        }
        with (out / "q2a_assumptions.json").open("w", encoding="utf-8") as handle:
            json.dump(_json_safe(assumptions), handle, indent=2, allow_nan=False)
        q2a_artifacts = {
            "q2a_csv": out / "q2a_devices.csv",
            "q2a_assumptions_json": out / "q2a_assumptions.json",
            "q2a_queue_sensitivity_csv": out / "q2a_queue_sensitivity.csv",
            "q2a_figure": figures / "q2a_devices.png",
            "q2a_rows": int(len(q2a)),
            "q2a_queue_sensitivity_rows": int(len(q2a_queue)),
            "electrical_power_unit_interpretation": POWER_UNIT_INTERPRETATION,
            "status": "illustrative assumptions; scenario-specific ranking only",
        }
        if section == "q2a":
            return q2a_artifacts

    steady_whole, whole_details = _steady_bundle(zoned=False)
    steady_zoned, zoned_details = _steady_bundle(zoned=True)
    dynamic_bundles = {float(step): _evaluate_dynamic_bundle(float(step)) for step in Q2B_STEP_S}
    dynamic_summaries = [_dynamic_summary(dynamic_bundles[10.0])]
    q2b_summary = pd.concat([steady_whole, steady_zoned, *dynamic_summaries], ignore_index=True)
    q2b_summary.to_csv(out / "q2b_summary.csv", index=False, float_format="%.8g")
    q2b_decisions = _q2b_decision_comparison(
        q2b_summary, whole_details, zoned_details, dynamic_bundles[10.0],
    )
    q2b_decisions.to_csv(out / "q2b_decision_comparison.csv", index=False, float_format="%.8g")
    q2b_zones = _dynamic_zone_rows(dynamic_bundles[10.0])
    q2b_zones.to_csv(out / "q2b_zones.csv", index=False, float_format="%.8g")
    convergence = _convergence_rows(dynamic_bundles)
    convergence.to_csv(out / "q2b_convergence.csv", index=False, float_format="%.8g")
    sensitivity = _sensitivity_rows(dynamic_bundles[10.0])
    sensitivity.to_csv(out / "q2b_sensitivity.csv", index=False, float_format="%.8g")

    checks = _checks(q2a, q2b_summary, dynamic_bundles, q2a_queue, q2b_decisions)
    _make_q2b_figure(q2b_zones, q2b_summary, q2b_decisions, whole_details, figures / "q2b_station.png")
    stability_max = max(
        float(max(sim["stability_heat"].max(), sim["stability_moisture"].max()))
        for bundle in dynamic_bundles.values() for sim in bundle["simulations"].values()
    )
    balance_heat_max = max(
        float(np.abs(sim["heat_residual"]).max())
        for bundle in dynamic_bundles.values() for sim in bundle["simulations"].values()
    )
    balance_water_max = max(
        float(np.abs(sim["moisture_residual"]).max())
        for bundle in dynamic_bundles.values() for sim in bundle["simulations"].values()
    )
    mixing_heat_max = max(
        float(np.abs(sim["interzone_heat_sum"]).max())
        for bundle in dynamic_bundles.values() for sim in bundle["simulations"].values()
    )
    mixing_water_max = max(
        float(np.abs(sim["interzone_moisture_sum"]).max())
        for bundle in dynamic_bundles.values() for sim in bundle["simulations"].values()
    )
    q2b_json = {
        "status": "illustrative scenario results; not calibrated or externally validated",
        "assumption_source": "Historical local Q2 examples, consolidated in q2_revision.py; no independent site observations used.",
        "electrical_power_unit_interpretation": POWER_UNIT_INTERPRETATION,
        "prompt_inputs": {
            "A": {"electrical_power_kw": 0.25, "maximum_perceived_drop_c": 3.0},
            "B": {"electrical_power_kw": 1.20, "maximum_air_temperature_drop_c": 5.0},
            "C": {"electrical_power_kw": 2.50, "maximum_air_temperature_drop_c": 8.0},
        },
        "comfort_metric": "SET is a comparative proxy; 26°C target is an assumption and does not certify heat safety.",
        "fan_assessment": "raw SET remains diagnostic; assessed SET is max(raw SET, same-time baseline SET minus 3°C), used consistently for service, residual and hotspots",
        "q2a_to_q2b_revision": {
            "q2a": "local device footprints, shared outdoor baseline and explicit queue-position sensitivity",
            "q2b": "three-zone heat/moisture transport, outdoor leakage, internal heat, supply displacement, continuous state and finite-duration device schedule",
            "reason": "a semi-open station cannot be represented solely by a shelter footprint: thermal storage, transport and uncovered waiting zones change exposure",
            "assessment": "whole-station steady, zoned steady and zoned dynamic results compared on the same one-hour attendance/weather schedule; Euler balance and refinement checks are internal numerical validation",
        },
        "q2a": {
            "weather_temperature_c": Q2A_T_C.tolist(),
            "relative_humidity_levels_pct": list(Q2A_RH_LEVELS),
            "occupants": Q2A_PEOPLE.tolist(),
            "period_duration_h": Q2A_DURATION_H.tolist(),
            "area_m2": Q2A_AREA_M2,
            "queue_position_scenarios": {
                "concentric_ring_areas_m2": Q2A_RING_AREAS_M2.tolist(),
                "inner_density_weights": Q2A_QUEUE_PROFILES,
                "total_occupants_conserved": True,
            },
            "evaporative_supply_rule": "75% effectiveness toward outdoor wet bulb, capped at 5°C for B and 8°C for C.",
            "radiant_temperature_c": RADIANT_C,
            "target_set_c": TARGET_SET_C,
            "fan_speed_m_s": 1.2,
            "device_footprints_m2": {name: spec["footprint_m2"] for name, spec in Q2A_SYSTEMS.items()},
            "outdoor_dilution": "not resolved; cooled supply conditions assumed throughout each device footprint; optimistic local-exposure bound",
            "matched_window_rule": "Per RH, retain the same periods only if Off and every device SET is within the model domain and RH is physical.",
            "unknown_hours_note": "Unknown passenger-hours are excluded from matched G/residual calculations and reported per strategy plus as the shared exclusion.",
            "water_use_note": "B/C evaporation-water rates are not supplied; water consumption is unknown.",
        },
        "q2b": {
            "zone_names": list(Q2B_ZONE_NAMES),
            "zone_area_m2": Q2B_ZONE_AREA_M2.tolist(),
            "total_area_m2": float(Q2B_ZONE_AREA_M2.sum()),
            "zone_volume_m3": Q2B_ZONE_VOLUME_M3.tolist(),
            "period_duration_h": Q2B_DURATION_H.tolist(),
            "device_schedule": "Off for 0–15 min, on for 15–45 min, off for 45–60 min; Off baseline remains off throughout.",
            "steady_layers": ["whole_station_steady", "zoned_steady"],
            "dynamic_layer": "three-zone explicit Euler; 10 s base output; 5 s and 2.5 s refinement checks",
            "device_off_carryover": "Active-on G and post-shutoff carryover G are separated; B/C retain environmental state after supply stops.",
            "comparison_support_basis": q2b_decisions[["support_basis"]].iloc[0, 0],
            "diagnostic_improvement_threshold_c": Q2B_DIAGNOSTIC_DROP_C,
            "field_measurements": "unknown; all outputs are illustrative scenarios, not station observations",
            "occupant_moisture": "omitted, matching the original local Q2b example",
            "effective_heat_capacity": "air-only; building thermal mass omitted, so transients are illustrative",
            "fan_motor_heat": "omitted from station sensible balance; fan changes local airspeed only",
            "modeled_evaporation": "estimated dry-air supply times positive humidity-ratio lift times operating seconds; kg approximated as L; assumes water density 1 kg/L",
            "water_use_note": "purchased makeup water unknown; evaporation estimate excludes bleed, drift, leaks and treatment losses",
            "energy_ledger": "device_energy_increment_kWh recorded only in central installation-zone row; sum across zones counts electricity once",
            "condensation": "not modeled; supersaturated RH is flagged as physically invalid and becomes unknown for SET evaluation",
            "unknown_hours_note": "SET-invalid passenger-hours are excluded from matched model comparisons and reported by device and as shared exclusions.",
            "explicit_stability_indicator_max": stability_max,
            "explicit_stability_indicator_limit": 0.2,
            "max_discrete_heat_balance_residual_w": balance_heat_max,
            "max_discrete_moisture_balance_residual_kg_s": balance_water_max,
            "max_symmetric_interzone_heat_sum_w": mixing_heat_max,
            "max_symmetric_interzone_moisture_sum_kg_s": mixing_water_max,
            "all_convergence_tolerance_pairs_pass": bool(convergence["pass_all_tolerances"].all()),
        },
        "checks": checks,
        "convergence": convergence.to_dict(orient="records"),
        "independent_halving_sensitivity": sensitivity.to_dict(orient="records"),
    }
    with (out / "q2b_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(q2b_json), handle, indent=2, allow_nan=False)

    return {
        **q2a_artifacts,
        "q2b_summary_csv": out / "q2b_summary.csv",
        "q2b_summary_json": out / "q2b_summary.json",
        "q2b_decision_comparison_csv": out / "q2b_decision_comparison.csv",
        "q2b_zones_csv": out / "q2b_zones.csv",
        "q2b_convergence_csv": out / "q2b_convergence.csv",
        "q2b_sensitivity_csv": out / "q2b_sensitivity.csv",
        "q2b_figure": figures / "q2b_station.png",
        "q2b_decision_comparison_rows": int(len(q2b_decisions)),
        "q2b_zone_rows": int(len(q2b_zones)),
        "all_convergence_tolerance_pairs_pass": bool(convergence["pass_all_tolerances"].all()),
        "checks": checks,
    }


def main(*, section="all"):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--out", type=Path, default=root / "results" / "revision")
    parser.add_argument("--figures", type=Path, default=root / "figures" / "revision")
    args = parser.parse_args()
    print(json.dumps(_json_safe(run(args.out, args.figures, section=section)), indent=2))


if __name__ == "__main__":
    main()
