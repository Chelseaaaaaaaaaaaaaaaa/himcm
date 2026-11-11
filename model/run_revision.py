"""Generate the approved local revision tables and figures from the repository inputs."""
from __future__ import annotations

import argparse
import os

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".venv/numba-cache"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import q3


OUT = ROOT / "results/revision"
FIGURES = ROOT / "figures/revision"
VENUE_NAMES = ["Abu Dhabi amphitheatre", "Miami station"]
DEVICE_COLORS = {"A": "#116681", "B": "#a8521b", "C": "#5c5095"}


def save(table, out, name):
    table.to_csv(out / name, index=False, float_format="%.10g", lineterminator="\n")


def freezer_table(out):
    source = pd.read_csv(ROOT / "data/open_freezers_cleaned.csv")
    selected = source.loc[source.basic_model.isin(["FW-E", "QWSTE-3.5UN(L)"])].copy()
    matched = ["case_family", "condensing_unit", "rating_temperature_f", "display_area_ft2"]
    assert len(selected) == 2 and len(selected[matched].drop_duplicates()) == 1
    selected["matched_service_proxy"] = "Same case class, nominal rating, display area, and condenser class"
    selected["unknown_test_details"] = "Ambient test condition, load, product temperature trajectory, and metering scope"
    for field in (
        "food_type", "food_load_kg", "initial_product_temperature_c",
        "target_product_temperature_c", "target_maintained_hours",
        "ambient_temperature_c", "ambient_relative_humidity_pct", "metering_scope",
    ):
        selected[field] = pd.NA
    selected["service_comparison_status"] = "unverified_product_temperature_load_and_meter_scope"
    save(selected, out, "q1_freezers.csv")


def ledger_for(frames, support, scenario):
    return pd.concat([
        frame.assign(system=name, scenario_id=scenario, common_domain_valid=support).loc[frame.active]
        for name, frame in frames.items()
    ], ignore_index=True)


def baseline(weather, out):
    old = pd.read_csv(ROOT / "model/all_candidates.csv")
    rows, current, ledgers = [], [], []
    contexts = {}
    for venue in q3.venues:
        ctx = q3.build_context(venue, weather)
        assert len(ctx["weather"]) == 2208
        frames = q3.original_cases(ctx)
        support = q3.common_support(frames.values())
        legacy = np.repeat(support.reshape(ctx["n"].shape).all(axis=1), len(ctx["area"]))
        ledgers.append(ledger_for(frames, support, "original_weather"))
        contexts[venue["id"]] = (ctx, frames)
        for name, frame in frames.items():
            info = q3.summarize(frame, support)
            diag = frame.attrs["diagnostics"]
            assert diag["maximum_heat_balance_residual_w"] <= 1e-4
            assert diag["maximum_moisture_balance_residual_kg_s"] <= 1e-9
            assert diag["maximum_interzone_heat_sum_w"] <= 1e-7
            assert diag["maximum_interzone_moisture_sum_kg_s"] <= 1e-10
            current.append(dict(venue_id=venue["id"], system=name, **info, **diag))
            if name == "Off":
                assert info["service_person_c_h"] == 0 and info["energy_kwh"] == 0
                assert np.isnan(info["efficiency_person_c_h_per_kwh"])
                continue
            old_id = f"P{'ABC'.index(name) + 1:03}"
            previous = old.loc[old.venue_id.eq(venue["id"]) & old.policy_id.eq(old_id)].iloc[0]
            recheck = q3.summarize(frame, legacy)
            rows.append(dict(venue_id=venue["id"], system=name,
                legacy_policy_id=old_id, old_comparison_hours=previous.comparison_hours,
                new_full_valid_hours=recheck["comparison_hours"],
                old_person_hours=previous.person_hours, new_legacy_window_person_hours=recheck["person_hours"],
                old_service_person_c_h=previous.service_person_c_h,
                new_legacy_window_service_person_c_h=recheck["service_person_c_h"],
                old_comparison_energy_kwh=previous.comparison_energy_kwh,
                new_legacy_window_energy_kwh=recheck["comparison_energy_kwh"],
                new_zone_window_person_hours=info["person_hours"],
                new_zone_window_service_person_c_h=info["service_person_c_h"],
                new_zone_window_energy_kwh=info["comparison_energy_kwh"],
                new_full_schedule_energy_kwh=info["energy_kwh"]))
            assert np.isclose(info["energy_kwh"], previous.energy_kwh)
        zero_venue = dict(venue, arrivals_per_hour=[0.] * 24)
        zero_weather = weather.loc[weather.site_id.eq(venue["weather_site"])].head(24)
        zero_ctx = q3.build_context(zero_venue, zero_weather)
        zero_cases = q3.original_cases(zero_ctx)
        zero_a = zero_cases["A"]
        assert zero_a.person_hours.sum() == 0
        assert (zero_a.loc[zero_a.set_domain_valid, "service_person_c_h"] == 0).all()

    checks = pd.DataFrame(rows)
    checks["historical_window_matches"] = (
        checks.old_comparison_hours.eq(checks.new_full_valid_hours)
        & np.isclose(checks.old_person_hours, checks.new_legacy_window_person_hours, rtol=1e-6)
        & np.isclose(checks.old_service_person_c_h, checks.new_legacy_window_service_person_c_h, rtol=1e-6)
        & np.isclose(checks.old_comparison_energy_kwh, checks.new_legacy_window_energy_kwh, rtol=1e-6)
    )
    save(checks, out, "baseline_reconciliation.csv")
    if not checks.historical_window_matches.all():
        raise ValueError("An original deployment differs from the archived whole-hour result. "
                         "See baseline_reconciliation.csv before proceeding.")
    save(pd.DataFrame(current), out, "q3_venues.csv")
    save(pd.concat(ledgers, ignore_index=True), out, "q3_zone_ledger.csv")
    print(f"Baseline: {len(checks)} paired original cases; {checks.historical_window_matches.sum()} match archived whole-hour values.")
    return contexts


def weather_swap(weather, contexts):
    rows = []
    for venue in q3.venues:
        ctx, native = contexts[venue["id"]]
        donor = next(v["weather_site"] for v in q3.venues if v["id"] != venue["id"])
        other_ctx = q3.build_context(venue, weather, weather_site=donor)
        assert ctx["weather"].local_time.equals(other_ctx["weather"].local_time)
        assert np.array_equal(ctx["n"], other_ctx["n"])
        swapped = q3.original_cases(other_ctx)
        support = q3.common_support([*native.values(), *swapped.values()])
        for label, scenario, cases in [("native", ctx, native), ("swapped", other_ctx, swapped)]:
            for name, frame in cases.items():
                weather_stats = frame.loc[support, ["outdoor_air_c", "outdoor_rh_pct",
                                                  "outdoor_wind_m_s", "wet_bulb_depression_c"]].mean()
                rows.append(dict(venue_id=venue["id"], weather_case=label, weather_site=scenario["weather_site"],
                                 system=name, **q3.summarize(frame, support),
                                 **{f"mean_{key}": val for key, val in weather_stats.items()}))
    return pd.DataFrame(rows)


def venue_inputs():
    rows = []
    for venue in q3.venues:
        for index, zone in enumerate(venue["zones"]):
            rows.append(dict(
                venue_id=venue["id"], venue_name=venue["name"], zone_id=zone,
                time_zone=venue["timezone"], opens_local_hour=venue["hours"][0],
                closes_local_hour=venue["hours"][1], area_m2=venue["area_m2"][index],
                height_m=venue["height_m"][index], opening_m2=venue["opening_m2"][index],
                shade_fraction=venue["roof_fraction"][index], dwell_minutes=venue["dwell_minutes"],
                usual_occupancy_fraction=venue["usual_people_share"][index],
                original_a_units=venue["units"][0][index],
                original_b_units=venue["units"][1][index],
                original_c_units=venue["units"][2][index],
                weather_input="data/nasa_power_clean_hourly.csv",
                weather_evidence="regional proxy; request coordinates and query metadata unavailable",
                geometry_occupancy_deployment_evidence="model scenario assumptions; venue calibration pending",
            ))
    return pd.DataFrame(rows)


def scale_experiment(weather, contexts):
    miami = q3.venues[1]
    base_ctx, base_cases = contexts[miami["id"]]
    cases = []
    for factor in (1, 2, 4):
        arrivals = (np.asarray(miami["arrivals_per_hour"]) * factor).tolist()
        if factor == 1:
            cases.append((factor, "demand_only", "unchanged", base_ctx, base_cases))
        else:
            demand = q3.build_context(dict(miami, arrivals_per_hour=arrivals), weather)
            cases.append((factor, "demand_only", "unchanged", demand, q3.original_cases(demand)))
        for opening_rule, opening_factor in (("linear", factor), ("perimeter", np.sqrt(factor))):
            if factor == 1:
                for design in ("fixed_units", "scaled_units"):
                    cases.append((factor, design, opening_rule, base_ctx, base_cases))
                continue
            enlarged = dict(miami, arrivals_per_hour=arrivals)
            for key in ("area_m2", "mixing_m3_s", "wall_UA"):
                enlarged[key] = (np.asarray(miami[key]) * factor).tolist()
            enlarged["opening_m2"] = (np.asarray(miami["opening_m2"]) * opening_factor).tolist()
            context = q3.build_context(enlarged, weather)
            cases.append((factor, "fixed_units", opening_rule, context, q3.original_cases(context)))
            more_units = dict(context, venue=dict(enlarged, units=(np.asarray(miami["units"]) * factor).tolist()))
            cases.append((factor, "scaled_units", opening_rule, more_units, q3.original_cases(more_units)))

    primary = [case for case in cases if case[2] != "perimeter"]
    return scale_table(primary, base_cases), scale_table(cases, base_cases)


def scale_table(cases, base_cases):
    support = q3.common_support([frame for _, _, _, _, frames in cases for frame in frames.values()])
    rows = []
    for factor, design, opening_rule, ctx, frames in cases:
        area = ctx["area"].sum()
        volume = sum(ctx["inputs"]["volume_m3"])
        opening = sum(ctx["venue"]["opening_m2"])
        for name, frame in frames.items():
            units = frame.groupby("zone_id").units.first().sum()
            info = q3.summarize(frame, support)
            valid = frame.loc[support]
            uncovered = valid.eligible_hot_person_hours - valid.effective_person_hours > 1e-9
            rows.append(dict(venue_id=ctx["venue"]["id"], multiplier=factor, design=design,
                             opening_rule=opening_rule, system=name,
                             area_m2=area, volume_m3=volume, units_total=units,
                             mean_occupied_density_people_m2=ctx["n"][ctx["active"]].sum(axis=1).mean() / area,
                             opening_area_m2=opening, opening_area_ratio=opening / area,
                             mean_outdoor_air_changes_per_h=ctx["q_out"][ctx["active"]].sum(axis=1).mean() * 3600 / volume,
                             uncovered_hot_zone_hours=valid.loc[uncovered, "duration_h"].sum(),
                             capacity_status="not field rated", **info))
    result = pd.DataFrame(rows)
    for name, original in base_cases.items():
        same_window = q3.summarize(original, support)
        one = result.loc[result.multiplier.eq(1) & result.system.eq(name)]
        for metric in ("service_person_c_h", "energy_kwh", "effective_coverage"):
            np.testing.assert_allclose(one[metric], same_window[metric], equal_nan=True)
    linear = result.loc[result.opening_rule.eq("linear")]
    perimeter = result.loc[result.opening_rule.eq("perimeter")]
    if not perimeter.empty:
        keys = ["multiplier", "design", "system"]
        matched = linear.merge(perimeter, on=keys, suffixes=("_linear", "_perimeter"), validate="one_to_one")
        assert len(matched) == len(linear) == len(perimeter)
        for field in ("area_m2", "volume_m3", "units_total", "mean_occupied_density_people_m2", "total_person_hours"):
            np.testing.assert_allclose(matched[f"{field}_linear"], matched[f"{field}_perimeter"])
        np.testing.assert_allclose(
            matched.opening_area_m2_linear / np.sqrt(matched.multiplier), matched.opening_area_m2_perimeter
        )
    return result


def q3_plots(swap, scale, figures):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, layout="constrained")
    for ax, venue, title in zip(axes, q3.venues, VENUE_NAMES):
        site = swap.loc[swap.venue_id.eq(venue["id"])]
        for y, name in enumerate("ABC"):
            pairs = site.loc[site.system.eq(name)].set_index("weather_case")
            own, swap_in = (pairs.loc[k, "efficiency_person_c_h_per_kwh"] for k in ("native", "swapped"))
            ax.plot([own, swap_in], [y, y], color=DEVICE_COLORS[name], alpha=.45, lw=2)
            ax.scatter(own, y, s=67, color=DEVICE_COLORS[name], label="Local weather" if y == 0 else None)
            ax.scatter(swap_in, y, s=67, marker="D", facecolors="white", edgecolors=DEVICE_COLORS[name],
                       label="Weather from other city" if y == 0 else None)
        ax.set(yticks=range(3), yticklabels=["A · Fan", "B · Evaporative", "C · Larger evaporative"],
               title=title, xlabel="Effective service (person °C h / kWh)")
        ax.set_ylim(2.45, -.45)
        unknown = site.unknown_person_hours.iloc[0]
        ax.text(.02, .02, f"Outside common support: {unknown:,.0f} person h",
                transform=ax.transAxes, fontsize=8, color="#555555")
        ax.grid(axis="x", alpha=.22)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Same venue and deployment, different weather")
    fig.savefig(figures / "q3_compare.png", dpi=190)
    plt.close(fig)

    panels = [
        ("service_person_c_h", "Effective service (1,000 person °C h)", 1e3),
        ("mean_useful_drop_c", "Mean credited improvement (°C SET)", 1),
        ("efficiency_person_c_h_per_kwh", "Effective service (person °C h / kWh)", 1),
        ("effective_coverage", "Effective coverage (%)", .01),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    styles = {"fixed_units": ("o", "-", "Fixed units"), "scaled_units": ("s", "--", "Units scale with area"),
              "demand_only": ("^", ":", "Demand grows alone")}
    for ax, (column, label, factor) in zip(axes.flat, panels):
        for device, color in DEVICE_COLORS.items():
            for design, (marker, dash, _) in styles.items():
                group = scale.loc[scale.system.eq(device) & scale.design.eq(design)]
                primary = group.loc[group.opening_rule.ne("perimeter")].sort_values("multiplier")
                ax.plot(primary.multiplier, primary[column] / factor, marker=marker, ls=dash, color=color, lw=1.4)
                alternate = group.loc[group.opening_rule.eq("perimeter")].sort_values("multiplier")
                if not alternate.empty:
                    ax.plot(alternate.multiplier, alternate[column] / factor, marker=marker, ls=dash,
                            mfc="white", color=color, alpha=.55, lw=.8, ms=7)
        ax.set(xlabel="Area multiplier (demand-only: arrivals)", ylabel=label, xticks=[1, 2, 4])
        ax.grid(alpha=.2)
    from matplotlib.lines import Line2D

    keys = [Line2D([0], [0], color=c, label=d) for d, c in DEVICE_COLORS.items()]
    keys += [Line2D([0], [0], color="#444444", marker=m, ls=l, label=n) for m, l, n in styles.values()]
    keys.append(Line2D([0], [0], marker="o", mfc="white", color="#666666",
                       label="Open markers: slower opening growth"))
    fig.legend(handles=keys, loc="outside lower center", ncol=4, fontsize=8)
    excluded = scale.groupby("multiplier").unknown_person_hours.max()
    labels = " · ".join(f"{multiplier:g}×: {hours:,.0f}" for multiplier, hours in excluded.items())
    fig.suptitle(f"Miami scale scenarios · shared evaluable zone-hours\nExcluded person-hours per case: {labels}")
    fig.savefig(figures / "q3_scale.png", dpi=190)
    plt.close(fig)


def reconcile_q4(out):
    native = pd.read_csv(out / "q3_venues.csv")
    policies = pd.read_csv(out / "q4_policies.csv")
    native = native.loc[native.system.isin(list("ABC"))].copy()
    policy_ids = {"A": "P001", "B": "P002", "C": "P003"}
    native["policy_id"] = native.system.map(policy_ids)
    joined = native.merge(policies, on=["venue_id", "policy_id"], suffixes=("_q3", "_q4"), validate="one_to_one")
    assert len(joined) == 6
    pairs = [("person_hours_q3", "q3_support_person_hours"),
             ("service_person_c_h_q3", "q3_support_service_person_c_h"),
             ("comparison_energy_kwh_q3", "q3_support_energy_kwh"), ("energy_kwh_q3", "energy_kwh_q4")]
    for a, b in pairs:
        np.testing.assert_allclose(joined[a], joined[b], rtol=1e-8, atol=1e-8)
    left = pd.read_csv(out / "q3_zone_ledger.csv")
    right = pd.read_csv(out / "q4_zone_ledger.csv")
    left["policy_id"] = left.system.map(policy_ids)
    original = right.loc[right.policy_id.isin(policy_ids.values())]
    inactive = original.loc[~original.active]
    assert not inactive.on.any() and inactive[["energy_kwh", "water_l"]].eq(0).all().all()
    keys = ["venue_id", "policy_id", "timestamp_local", "zone_id"]
    flags = ["active", "on", "baseline_set_valid", "set_domain_valid", "common_domain_valid"]
    values = ["duration_h", "units", "person_hours", "service_person_c_h", "energy_kwh", "water_l"]
    fields = keys + flags + values
    zones = left.loc[left.policy_id.notna(), fields].merge(
        original.loc[original.active].rename(
            columns={"q3_original_support": "common_domain_valid"})[fields],
        on=keys, how="outer", suffixes=("_q3", "_q4"), validate="one_to_one", indicator=True,
    )
    assert zones._merge.eq("both").all(), "Q3 and Q4 use different original deployment zone-hour keys."
    for name in flags:
        assert zones[f"{name}_q3"].equals(zones[f"{name}_q4"]), f"Q3/Q4 zone flag differs: {name}"
    for name in values:
        np.testing.assert_allclose(zones[f"{name}_q3"], zones[f"{name}_q4"],
                                   rtol=1e-8, atol=1e-8, equal_nan=True, err_msg=name)
    zone_counts = zones.groupby(["venue_id", "policy_id"], as_index=False).agg(
        zone_rows_checked=("common_domain_valid_q3", "size"),
        shared_zone_hours=("common_domain_valid_q3", "sum"),
    )
    columns = ["venue_id", "policy_id", "system"] + [k for pair in pairs for k in pair]
    save(joined[columns].merge(zone_counts, on=["venue_id", "policy_id"], validate="one_to_one"),
         out, "q3_q4_reconciliation.csv")
    print(f"Q3/Q4 reconciliation passed: six original deployments and {len(zones):,} zone-hour rows.")


def q5_evidence(out):
    matched = pd.read_csv(out / "q4_matched_requirements.csv")
    replay = pd.read_csv(out / "q4_hot_replay.csv")
    season = matched.loc[
        matched.window_type.eq("season") & matched.service_floor_pct.eq(50)
        & matched.attainment_floor.eq(0)
    ]
    keys = ["venue_id", "scenario_id", "policy_id"]
    metrics = [
        "service_person_c_h", "energy_kwh", "comparison_energy_kwh", "water_l",
        "efficiency_person_c_h_per_kwh", "unknown_person_hours",
        "target_met_person_hours", "unmet_target_person_hours", "target_attainment_fraction",
    ]
    rows = []
    abu, miami = (venue["id"] for venue in q3.venues)

    for venue_id, pressure_case, signal, zone_scope in (
        (abu, "peak_17", "arrival peak shifts away from the frozen schedule", "audience, queue and perimeter"),
        (miami, "dwell_12min", "mean waiting time rises above the modeled 8-minute baseline",
         "central waiting and boarding edge"),
    ):
        for decision, status, trigger, action, exit_condition in (
            ("normal", "conditional", "observed occupancy resembles the frozen profile",
             "compare partial-relief rules under confirmed gates",
             "reassess when occupancy or zone relief deviates"),
            ("pressure", "conditional", signal,
             "check the affected zone and review staffing and operating schedule",
             "reassess when the local queue or wait returns to baseline"),
            ("protection_pending", "threshold_unconfirmed", "a required protection reading or threshold is absent",
             "ask the venue duty lead to apply the approved procedure and verify readings",
             "reassess after the procedure and evidence are confirmed"),
        ):
            if decision == "normal":
                source = season.loc[season.venue_id.eq(venue_id) & season.policy_id.eq("P011")]
                assert len(source) == 1
                row = source.iloc[0]
                source_table = "q4_matched_requirements.csv"
                values = {name: row.get(name, np.nan) for name in metrics}
                window_start, window_end = row.window_start, row.window_end
            else:
                source = replay.loc[replay.venue_id.eq(venue_id) & replay.policy_id.eq("P011")
                                    & replay.scenario_id.eq(pressure_case)]
                assert len(source) == 1
                row = source.iloc[0]
                source_table = "q4_hot_replay.csv"
                values = {name: row[f"window_{name}"] for name in metrics}
                window_start, window_end = row.hot_window_start, row.hot_window_end
            rows.append(dict(
                deliverable="operations_guide", decision=decision, status=status,
                **{key: row[key] for key in keys}, source_table=source_table,
                service_floor_pct=50 if decision == "normal" else np.nan,
                attainment_floor=0 if decision == "normal" else np.nan,
                window_start=window_start, window_end=window_end, zone_scope=zone_scope,
                proposed_owner="venue duty lead; confirm with operator", trigger=trigger,
                action=action, exit_condition=exit_condition,
                protection_status="threshold_unconfirmed", **values,
            ))

    coo = season.loc[season.venue_id.eq(abu) & season.matched_role.isin(("full", "occupied", "busy50"))]
    assert len(coo) == 3
    for _, row in coo.iterrows():
        rows.append(dict(
            deliverable="coo_memo", decision="same_deployment_season",
            **{key: row[key] for key in keys}, source_table="q4_matched_requirements.csv",
            service_floor_pct=50, attainment_floor=0,
            window_start=row.window_start, window_end=row.window_end,
            season_cost_usd=row.season_cost_usd, protection_status=row.protection_status,
            **{name: row.get(name, np.nan) for name in metrics},
        ))
    blog = replay.loc[replay.venue_id.eq(abu) & replay.scenario_id.eq("base")
                      & replay.policy_id.isin(("P000", "P010", "P011"))]
    assert len(blog) == 3
    for _, row in blog.iterrows():
        rows.append(dict(
            deliverable="public_blog", decision="same_hot_window",
            **{key: row[key] for key in keys}, source_table="q4_hot_replay.csv",
            window_start=row.hot_window_start, window_end=row.hot_window_end,
            protection_status="threshold_unconfirmed",
            **{name: row[f"window_{name}"] for name in metrics},
        ))
    evidence = pd.DataFrame(rows)
    assert len(evidence) == 12
    assert not evidence.duplicated(["deliverable", "decision", *keys]).any()
    save(evidence, out, "q5_evidence.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline", "q2", "q3", "q4", "all"), default="all")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    stage, out, figures = args.stage, args.out, args.figures
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    if stage in ("baseline", "q3", "q4", "all"):
        freezer_table(out)
        weather = q3.load_weather()
        contexts = baseline(weather, out)

    if stage in ("q4", "all"):
        import q4_revision

        q4_revision.run(out, figures)
        reconcile_q4(out)
        q5_evidence(out)

    if stage in ("q3", "all"):
        swap = weather_swap(weather, contexts)
        scale, exchange = scale_experiment(weather, contexts)
        save(venue_inputs(), out, "q3_venue_inputs.csv")
        save(swap, out, "q3_weather_swap.csv")
        save(scale, out, "q3_scale.csv")
        save(exchange, out, "q3_scale_exchange.csv")
        q3_plots(swap, exchange, figures)

    if stage in ("q2", "all"):
        import q2_revision

        q2_revision.run(out, figures)


if __name__ == "__main__":
    main()
