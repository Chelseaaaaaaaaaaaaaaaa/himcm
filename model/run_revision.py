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


def save(table, name):
    table.to_csv(OUT / name, index=False, float_format="%.10g", lineterminator="\n")


def freezer_table():
    source = pd.read_csv(ROOT / "data/open_freezers_cleaned.csv")
    selected = source.loc[source.basic_model.isin(["FW-E", "QWSTE-3.5UN(L)"])].copy()
    matched = ["case_family", "condensing_unit", "rating_temperature_f", "display_area_ft2"]
    assert len(selected) == 2 and len(selected[matched].drop_duplicates()) == 1
    selected["matched_service_proxy"] = "Same case class, nominal rating, display area, and condenser class"
    selected["unknown_test_details"] = "Ambient test condition, load, product temperature trajectory, and metering scope"
    save(selected, "q1_freezers.csv")


def ledger_for(frames, support, scenario):
    return pd.concat([
        frame.assign(system=name, scenario_id=scenario, common_domain_valid=support).loc[frame.active]
        for name, frame in frames.items()
    ], ignore_index=True)


def baseline(weather):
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
    save(checks, "baseline_reconciliation.csv")
    if not checks.historical_window_matches.all():
        raise ValueError("An original deployment differs from the archived whole-hour result. "
                         "See baseline_reconciliation.csv before proceeding.")
    save(pd.DataFrame(current), "q3_venues.csv")
    save(pd.concat(ledgers, ignore_index=True), "q3_zone_ledger.csv")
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


def scale_experiment(weather, contexts):
    miami = q3.venues[1]
    base_ctx, base_cases = contexts[miami["id"]]
    cases = [(1, design, base_ctx, base_cases) for design in ("fixed_units", "scaled_units", "demand_only")]
    for factor in (2, 4):
        arrivals = (np.asarray(miami["arrivals_per_hour"]) * factor).tolist()
        enlarged = dict(miami, arrivals_per_hour=arrivals)
        for key in ("area_m2", "opening_m2", "mixing_m3_s", "wall_UA"):
            enlarged[key] = (np.asarray(miami[key]) * factor).tolist()
        context = q3.build_context(enlarged, weather)
        cases.append((factor, "fixed_units", context, q3.original_cases(context)))
        more_units = dict(context, venue=dict(enlarged, units=(np.asarray(miami["units"]) * factor).tolist()))
        cases.append((factor, "scaled_units", more_units, q3.original_cases(more_units)))
        demand = q3.build_context(dict(miami, arrivals_per_hour=arrivals), weather)
        cases.append((factor, "demand_only", demand, q3.original_cases(demand)))
    support = q3.common_support([frame for _, _, _, frames in cases for frame in frames.values()])
    rows = []
    for factor, design, ctx, frames in cases:
        area = ctx["area"].sum()
        volume = sum(ctx["inputs"]["volume_m3"])
        for name, frame in frames.items():
            units = frame.groupby("zone_id").units.first().sum()
            info = q3.summarize(frame, support)
            rows.append(dict(venue_id=miami["id"], multiplier=factor, design=design, system=name,
                             area_m2=area, volume_m3=volume, units_total=units,
                             mean_occupied_density_people_m2=ctx["n"][ctx["active"]].sum(axis=1).mean() / area,
                             opening_area_ratio=sum(ctx["venue"]["opening_m2"]) / area,
                             mean_outdoor_air_changes_per_h=ctx["q_out"][ctx["active"]].sum(axis=1).mean() * 3600 / volume,
                             **info))
    result = pd.DataFrame(rows)
    for name, original in base_cases.items():
        same_window = q3.summarize(original, support)
        one = result.loc[result.multiplier.eq(1) & result.system.eq(name)]
        assert len(one) == 3
        for metric in ["service_person_c_h", "energy_kwh", "effective_coverage"]:
            assert np.allclose(one[metric], same_window[metric], equal_nan=True)
    return result


def q3_plots(swap, scale):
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
        ax.grid(axis="x", alpha=.22)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Same venue and deployment, different weather")
    fig.savefig(FIGURES / "q3_compare.png", dpi=190)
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
                part = scale.loc[scale.system.eq(device) & scale.design.eq(design)].sort_values("multiplier")
                ax.plot(part.multiplier, part[column] / factor, marker=marker, ls=dash, color=color, lw=1.4)
        ax.set(xlabel="Scenario multiplier", ylabel=label, xticks=[1, 2, 4])
        ax.grid(alpha=.2)
    from matplotlib.lines import Line2D

    keys = [Line2D([0], [0], color=c, label=d) for d, c in DEVICE_COLORS.items()]
    keys += [Line2D([0], [0], color="#444444", marker=m, ls=l, label=n) for m, l, n in styles.values()]
    fig.legend(handles=keys, loc="outside lower center", ncol=6, fontsize=8)
    fig.suptitle("Miami scale scenarios · shared evaluable zone-hours")
    fig.savefig(FIGURES / "q3_scale.png", dpi=190)
    plt.close(fig)


def reconcile_q4():
    native = pd.read_csv(OUT / "q3_venues.csv")
    policies = pd.read_csv(OUT / "q4_policies.csv")
    native = native.loc[native.system.isin(list("ABC"))].copy()
    native["policy_id"] = native.system.map({"A": "P001", "B": "P002", "C": "P003"})
    joined = native.merge(policies, on=["venue_id", "policy_id"], suffixes=("_q3", "_q4"), validate="one_to_one")
    assert len(joined) == 6
    pairs = [("person_hours_q3", "q3_support_person_hours"),
             ("service_person_c_h_q3", "q3_support_service_person_c_h"),
             ("comparison_energy_kwh_q3", "q3_support_energy_kwh"), ("energy_kwh_q3", "energy_kwh_q4")]
    for a, b in pairs:
        np.testing.assert_allclose(joined[a], joined[b], rtol=1e-8, atol=1e-8)
    save(joined[["venue_id", "policy_id", "system"] + [k for pair in pairs for k in pair]],
         "q3_q4_reconciliation.csv")
    print("Q3/Q4 shared-window reconciliation passed for all six original deployments.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline", "q2", "q3", "q4", "all"), default="all")
    stage = parser.parse_args(argv).stage
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    if stage in ("baseline", "q3", "all"):
        freezer_table()
        weather = q3.load_weather()
        contexts = baseline(weather)
        if stage in ("q3", "all"):
            swap, scale = weather_swap(weather, contexts), scale_experiment(weather, contexts)
            save(swap, "q3_weather_swap.csv")
            save(scale, "q3_scale.csv")
            q3_plots(swap, scale)
    if stage in ("q2", "all"):
        import q2_revision

        q2_revision.run(OUT, FIGURES)
    if stage in ("q4", "all"):
        import q4_revision

        if stage == "q4":
            baseline(q3.load_weather())
        q4_revision.run(OUT, FIGURES)
        reconcile_q4()


if __name__ == "__main__":
    main()
