"""Refresh competition figures from saved model results without changing data.

Examples::

    python model/refresh_figures.py
    python -m model.refresh_figures --figures /tmp/himcm-figures \
        --legacy /tmp/himcm-figure-aliases

All plotted results come from existing CSVs. The inexpensive whole-station
steady calculation supplies only the reference line in the Q2b figure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".venv/numba-cache"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from PIL import Image

if __package__:
    from . import q2_revision as q2
    from . import q3, q4_revision as q4, run_revision
    from .figure_style import apply_style
else:
    import q2_revision as q2
    import q3
    import q4_revision as q4
    import run_revision
    from figure_style import apply_style


FIGURE_SOURCES = {
    "q2a_devices": ["q2a_devices.csv", "q2a_queue_sensitivity.csv"],
    "q2b_station": ["q2b_zones.csv", "q2b_summary.csv", "q2b_decision_comparison.csv"],
    "q3_compare": ["q3_weather_swap.csv"],
    "q3_scale": ["q3_scale_exchange.csv"],
    "q4_tradeoff": ["q4_policies.csv", "q4_matched_requirements.csv"],
    "q4_pareto_curve": ["q4_epsilon_sweep.csv"],
    "q4_schedule": ["q4_hot_replay_zones.csv", "q4_hot_replay.csv", "q4_policies.csv"],
    "q5_per_kwh": ["q4_hot_replay.csv"],
    "q2b_sensitivity": ["q2b_sensitivity.csv"],
    "q4_cost_sensitivity": ["q4_cost_sensitivity.csv"],
    "q4_preference_sensitivity": ["q4_preference_sensitivity.csv"],
    "q4_heat_sensitivity": ["q4_hot_replay.csv", "q4_heat_sensitivity.csv"],
}
LEGACY_SOURCES = {
    "comparison": "q3_compare",
    "pareto_frontier": "q4_tradeoff",
    "epsilon_tradeoff": "q4_pareto_curve",
    "sensitivity": "q2b_sensitivity",
    "cost_sensitivity": "q4_cost_sensitivity",
    "sensitivity1": "q4_preference_sensitivity",
    "sensitivity2": "q4_heat_sensitivity",
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv_hashes(out: Path) -> dict[str, str]:
    """Include legacy compatibility outputs in the unchanged-data guarantee."""
    paths = set(out.glob("*.csv")) | set((ROOT / "model").glob("*.csv"))
    return {str(path.resolve()): _digest(path) for path in sorted(paths)}


def _bool_values(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    values = series.astype(str).str.lower().map({"true": True, "false": False})
    if values.isna().any():
        raise ValueError(f"Invalid boolean values in {series.name!r}.")
    return values.to_numpy(dtype=bool)


def _hot_data_from_results(zones: pd.DataFrame, hot_table: pd.DataFrame,
                           policies: pd.DataFrame) -> dict:
    """Rebuild the plotting view of the replay ledger; do not run simulations.

    Saved ledgers contain active hot-window rows rather than the entire
    season. That is exactly the subset the schedule plot displays. Every
    policy frame is explicitly aligned before applying the shared support.
    """
    venue_by_id = {venue["id"]: venue for venue in q3.venues}
    hot_data = {}
    for (venue_id, scenario_id), rows in zones.groupby(
            ["venue_id", "scenario_id"], sort=False):
        if venue_id not in venue_by_id:
            raise ValueError(f"Unknown replay venue: {venue_id}.")
        venue = venue_by_id[venue_id]
        zone_order = {zone: index for index, zone in enumerate(venue["zones"])}
        rows = rows.copy()
        # Each group has one local timezone; parsing groups avoids turning
        # local operating hours into UTC or mixing Dubai and Miami offsets.
        rows["timestamp_local"] = pd.to_datetime(rows["timestamp_local"])
        rows["_zone_order"] = rows["zone_id"].map(zone_order)
        if rows["_zone_order"].isna().any():
            raise ValueError(f"Unexpected zone in {venue_id}/{scenario_id}.")
        frames = {}
        reference_keys = None
        common_support = None
        for policy_id, frame in rows.groupby("policy_id", sort=False):
            frame = frame.sort_values(["timestamp_local", "_zone_order"],
                                      kind="stable").drop(columns="_zone_order")
            frame = frame.reset_index(drop=True)
            keys = pd.MultiIndex.from_frame(frame[["timestamp_local", "zone_id"]])
            if keys.has_duplicates:
                raise ValueError(f"Duplicate replay rows for {venue_id}/{scenario_id}/{policy_id}.")
            support = _bool_values(frame["hot_common_support"])
            if reference_keys is None:
                reference_keys, common_support = keys, support
            elif not reference_keys.equals(keys) or not np.array_equal(common_support, support):
                raise ValueError(f"Replay policies are not aligned for {venue_id}/{scenario_id}.")
            for column in ("active", "on"):
                frame[column] = _bool_values(frame[column])
            frames[policy_id] = frame

        venue_policies = policies.loc[policies.venue_id.eq(venue_id)]

        def matching_policy(schedule: str) -> dict:
            match = venue_policies.loc[venue_policies.deployment_key.eq("A:65%")
                                       & venue_policies.schedule.eq(schedule)]
            if len(match) != 1 or match.iloc[0].policy_id not in frames:
                raise ValueError(f"Missing unique A:65% {schedule} replay policy for {venue_id}.")
            return match.iloc[0].to_dict()

        summary = hot_table.loc[hot_table.venue_id.eq(venue_id)
                                & hot_table.scenario_id.eq(scenario_id)]
        if summary.empty:
            raise ValueError(f"Missing replay summary for {venue_id}/{scenario_id}.")
        start = pd.Timestamp(summary.hot_window_start.iloc[0]).date()
        end = pd.Timestamp(summary.hot_window_end.iloc[0]).date()
        hot_dates = list(pd.date_range(start, end, freq="D").date)
        hot_data.setdefault(venue_id, {})[scenario_id] = {
            "ctx": {"venue": {"zones": venue["zones"]}},
            "frames": frames,
            "hot_dates": hot_dates,
            "scenario_label": str(summary.scenario.iloc[0]),
            "support": common_support,
            "schedule_policy": matching_policy("busy50"),
            "full_policy": matching_policy("full"),
        }
    return hot_data


def _figure_record(path: Path, source_out: Path, *, legacy: bool) -> dict:
    stem = LEGACY_SOURCES.get(path.stem, path.stem) if legacy else path.stem
    record = {
        "file": str(path.resolve()),
        "format": path.suffix.lstrip("."),
        "sha256": _digest(path),
        "bytes": path.stat().st_size,
        "source_outputs": [str((source_out / name).resolve())
                           for name in FIGURE_SOURCES.get(stem, [])],
    }
    if path.suffix == ".png":
        with Image.open(path) as image:
            record.update(width_px=image.width, height_px=image.height)
    else:
        svg = ET.parse(path).getroot()
        record.update(width=svg.get("width"), height=svg.get("height"),
                      view_box=svg.get("viewBox"))
    if legacy:
        record["canonical_figure"] = stem
    return record


def write_figure_manifest(out: Path, figures: Path, legacy: Path, *, source_hashes=None,
                          numerical_outputs_unchanged=None) -> dict:
    """Record source evidence and export geometry after either run mode."""
    out, figures, legacy = Path(out), Path(figures), Path(legacy)
    records = [_figure_record(path, out, legacy=False)
               for path in sorted(figures.iterdir()) if path.suffix in (".png", ".svg")]
    if legacy.resolve() != figures.resolve():
        records.extend(_figure_record(path, out, legacy=True)
                       for path in sorted(legacy.iterdir())
                       if path.suffix in (".png", ".svg") and path.stem in LEGACY_SOURCES)
    manifest = {
        "schema_version": 1,
        "renderer": "shared competition figure design",
        "numerical_csv_outputs_unchanged": numerical_outputs_unchanged,
        "source_csv_sha256": source_hashes if source_hashes is not None else _csv_hashes(out),
        "reference_calculation": "Q2b whole-station steady B reference only; no result files written by figure refresh",
        "figures": records,
    }
    (figures / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def refresh_figures(out: Path, figures: Path, legacy: Path) -> dict:
    out, figures, legacy = Path(out), Path(figures), Path(legacy)
    before = _csv_hashes(out)
    if not before:
        raise FileNotFoundError(f"No existing model CSV outputs in {out}.")
    figures.mkdir(parents=True, exist_ok=True)
    apply_style()

    def read(name: str) -> pd.DataFrame:
        path = out / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved result: {path}. Run run_revision.py first.")
        return pd.read_csv(path)

    try:
        q2._make_q2a_figure(read("q2a_devices.csv"), read("q2a_queue_sensitivity.csv"),
                            figures / "q2a_devices.png")
        whole_details = q2._steady_bundle(zoned=False)[1]
        q2._make_q2b_figure(read("q2b_zones.csv"), read("q2b_summary.csv"),
                            read("q2b_decision_comparison.csv"), whole_details,
                            figures / "q2b_station.png")
        run_revision.q3_plots(read("q3_weather_swap.csv"), read("q3_scale_exchange.csv"), figures)
        policies = read("q4_policies.csv")
        hot_table = read("q4_hot_replay.csv")
        hot_data = _hot_data_from_results(read("q4_hot_replay_zones.csv"), hot_table, policies)
        q4._make_figures(policies, hot_data, figures,
                         read("q4_matched_requirements.csv"), hot_table)
        q4.plot_energy_service_frontier(read("q4_epsilon_sweep.csv"), figures)
        if __package__:
            from .sensitivity_figures import make_sensitivity_figures, copy_legacy_figures
        else:
            from sensitivity_figures import make_sensitivity_figures, copy_legacy_figures
        make_sensitivity_figures(out, figures)
        copy_legacy_figures(figures, legacy)
    finally:
        after = _csv_hashes(out)
        changed = sorted(path for path in set(before) | set(after)
                         if before.get(path) != after.get(path))
        if changed:
            raise AssertionError("Figure refresh changed numerical CSV outputs: " + ", ".join(changed))

    return write_figure_manifest(out, figures, legacy, source_hashes=before,
                                 numerical_outputs_unchanged=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/revision",
                        help="Existing model CSV directory; read only.")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures/revision",
                        help="Canonical PNG/SVG output directory.")
    parser.add_argument("--legacy", type=Path, default=ROOT / "figures",
                        help="Compatibility figure output directory.")
    args = parser.parse_args(argv)
    manifest = refresh_figures(args.out, args.figures, args.legacy)
    print(f"Refreshed {len(manifest['figures'])} PNG/SVG files; "
          f"{len(manifest['source_csv_sha256'])} numerical CSV files unchanged.")
    print(args.figures / "figure_manifest.json")
    return manifest


if __name__ == "__main__":
    main()
